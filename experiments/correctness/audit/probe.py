"""H100 diagnostic replay of unedited submissions. No timing, no private reselection."""
import sys, json, os
from pathlib import Path
import torch, numpy as np
from safetensors.torch import save_file,load_file
from qkbench.bench.catalog import read_task,CATALOG,digest
from qkbench.bench.inputs import Fixtures,decode
from qkbench.bench.suite import select_suite
from qkbench.bench.solution import Runner,Solution
from validation.qserve.kv4_replay import choose_card,run_one,get,inputs
HOME=Path(__file__).resolve().parent
W=HOME.parent/'corpus-2'
fixtures=Fixtures(Path(os.environ['WEIGHTS']))
def inspect(t,run,step,split,labels):
    dest=HOME/'raw'/run/step
    if (dest/'summary.json').exists():return
    folders=sorted((W/'sessions'/run).glob(step+'-*/records.jsonl'))
    if not folders:raise ValueError('missing archive')
    p=folders[-1]
    rows=list(map(json.loads,p.read_text().splitlines()))
    sol=Solution.model_validate_json((p.parent/'solution.json').read_text())
    key=digest(sol.model_dump(mode='json'))
    assert all(r['solution_digest']==key and r['split']==split for r in rows)
    d,patterns=read_task(CATALOG/f'qserve_{t}')
    cases,suite=select_suite(W/'data',d.name,split,patterns)
    assert len(rows)==len(cases) and all(r['suite']==suite for r in rows)
    dest.mkdir(parents=True,exist_ok=True)
    info=dict(task=t,source=key,split=split,observations=[])
    if 'AUDIT_CARD' in os.environ:os.environ['CUDA_VISIBLE_DEVICES']=os.environ['AUDIT_CARD']
    else:choose_card()
    with Runner(sol,'cuda') as runner:
        env=runner.rpc('build',spec=sol.spec.model_dump(mode='json'),key=key,settle=True)
        info['env']={k:env[k] for k in ('gpu','cuda','torch')}
        if t=='kv4':
            plan=get(HOME.parent/'kv4-acceptance/study.json')
            for m,args,gold in inputs(W,plan,[split]):
                i=int(m['id'].split('-')[1])
                j=int(m['id'].split('-')[2])
                report,y,cache=run_one(runner,args,gold)
                old=rows[i]['checks'][2*j]
                for k in ('invalid_metadata','other_bytes','codes','scales','zeros','missing_heads','status'):
                    assert old[k]==report[k],(k,old[k],report[k])
                for k in ('output','readback'):
                    if report[k] is None:assert old[k] is None
                    else:
                        for field,v in report[k].items():
                            assert np.isclose(v,old[k][field],rtol=1e-9,atol=1e-14),(k,field,v,old[k][field])
                raw=dict(y=y,slots=cache[gold.writable])
                if report['other_bytes']:raw['full']=cache
                np.savez_compressed(dest/(m['id']+'.npz'),**raw)
                info['observations'].append(m['id'])
        for label in labels:
            i=label%100
            alternative=label>=100
            c=cases[i].alternate if alternative else cases[i]
            args, gold = c.make(fixtures) if hasattr(c,'meta') else fixtures.make(d,c,c.seed)
            save_file(dict(zip(d.inputs,args)),str(runner.directory/'inputs.safetensors'))
            runner.rpc('stage',inputs=list(d.inputs),outputs=[(list(v.shape),str(v.dtype).split('.')[-1]) for v in gold])
            runner.rpc('verify')
            orig=[load_file(str(runner.directory/f'result{j}.safetensors')) for j in (0,1)]
            assert all(torch.equal(orig[0][k],orig[1][k]) for k in orig[0])
            saved=orig[0]
            ci=-1 if alternative else 0
            obs={'case':i,'alternate':alternative,'elements':int(gold[0].numel()),'different':int((saved['0']!=gold[0]).sum())}
            field='Y' if t=='gemm' else 'codes'
            assert obs['different']==rows[i]['checks'][ci][field]['different']
            if t=='gemm':
                a,q,z,s,sw,sa=args
                w=decode(q,z,s)
                gain=sa.float()[:,None]*sw.float()[None,:]
                def dot(matrix):return ((a.double()@matrix.double().T).float()*gain).half()
                assert torch.equal(dot(w),gold[0])
                shuffled=w.reshape(w.shape[0],-1,4)[:,:,[0,2,1,3]].reshape_as(w)
                obs.update(correct=int((saved['0']==gold[0]).sum()),predicted_0213=int((saved['0']==dot(shuffled)).sum()))
            if t=='swiglu':
                obs['scale_diff']=int((saved['1']!=gold[1]).sum())
                assert obs['scale_diff']==rows[i]['checks'][ci]['scales']['different']
                diff=(saved['0']!=gold[0]).any(dim=1)|(saved['1']!=gold[1])
                obs['rows']=torch.where(diff)[0].tolist()
                save_file(dict(X=args[0][diff],codes=saved['0'][diff],scales=saved['1'][diff],ref=gold[0][diff],s0=gold[1][diff]),str(dest/f'{label}.safetensors'))
            info['observations'].append(obs)
    (dest/'summary.json').write_text(json.dumps(info))
    print(run,step,'confirmed',info['observations'] if t=='gemm' else len(info['observations']),flush=True)
if __name__=='__main__':
    for job in get(Path(sys.argv[1])):inspect(*job)
