"""Replay recorded writes on CPU. Compare per call, not per reset or per head."""
import os,json,csv
from pathlib import Path
import numpy as np
from validation.qserve.kv4_replay import get,inputs
from validation.qserve.kv4_reconstruction import references,public_reference
from validation.qserve.kv4_acceptance import actual_result,judge,slots,unpack,same_report
ROOT=Path(__file__).resolve().parent
W=ROOT.parent/'corpus-2'
A=ROOT.parent/'kv4-acceptance'

def sources():
    for i in range(1,4):
        for j in range(1,5):
            if (i,j)==(3,2):continue
            run='kv4-run'+str(i)
            for stage in (['s4','private'] if j==4 else ['s'+str(j)]):
                if stage=='private':assert get(W/run/'selection.json')['best']==j
                yield run,stage,W/run/stage,A/'raw'/f'r{i}s{j}'
    yield 'kv4-replay','s1',W/'kv4-replay/s1',A/'raw/prior2'
    for m in sorted(ROOT.glob('raw/*/*/summary.json')):
        if get(m)['task']!='kv4':continue
        run=m.parent.parent.name
        tag=m.parent.name
        yield run,tag,(ROOT/'gpt' if '-gpt-' in run else ROOT)/run/tag,m.parent

def evaluate():
    P=get(A/'study.json')
    public=public_reference()
    rows=[]
    tests=list(sources())
    with np.load(A/'raw/rotation/fast.npz') as fast:
        for meta,args,g in inputs(W,P,['dev','holdout']):
            label=meta['id']
            i,v=map(int,label.split('-')[1:])
            x,variants=references(args,g,fast[label],public)
            for run,stage,folder,raw in tests:
                if (stage=='private')!=(meta['split']=='holdout'):continue
                old=json.loads((folder/'records.jsonl').read_text().splitlines()[i])
                if (raw/'summary.json').exists():assert get(raw/'summary.json')['source']==old['solution_digest']
                else:assert get(raw/'complete.json')['key']==old['solution_digest']
                y,cache=actual_result(raw/(label+'.npz'),g)
                j=judge(args,g,y,cache,variants,P)
                for r in old['checks'][2*v:2*v+2]:assert same_report(j['report'],r),(run,stage,label)
                assert j["structure"] and np.isfinite(y).all()
                bad=~(np.abs(y.astype(float)-g.y)<=P['primary']+P['rtol']*np.abs(g.y))
                q=unpack(slots(cache,args))[0]
                c=unpack(variants[0])[0]
                nmax=(q!=c).sum(-1).max()
                mismatch=~(slots(cache,args)==variants[0]).all(1)
                same_prior=None
                if label=='holdout-08-0':
                    _,previous=actual_result(A/'raw/prior2'/(label+'.npz'),g)
                    same_prior=bool(np.array_equal(cache,previous))
                checks=j['cache_checks']
                rows.append(dict(session=run,stage=stage,case=label,origin=meta['origin'],elements=y.size,violations=int(bad.sum()),
                    y_all=not bool(bad.any()),y_tensor99=bool(bad.mean()<=.01),y_head99=bool(bad.reshape(-1,128).sum(-1).max()<=1),
                    y_exact=bool((g.y.astype(np.float16)==y).all()),max_abs=j['report']['output']['max_abs'],
                    byte_exact=bool(checks['exact']),joint=bool(checks['joint']),bounded=bool(checks['loose'] and nmax<=1),
                    fp32_heads=j['fp32_heads'],fast_heads=j['fast_heads'],unexplained=j['unknown_heads'],changed_heads=int(mismatch.sum()),changed_codes=int((q!=c).sum()),
                    readback_abs=j['report']['readback']['max_abs'],same_full_cache_as_prior2=same_prior))
    assert len(rows)==len(tests)*20
    with (ROOT/'kv4.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    print(len(tests),len(rows),'current out',sum(not r['y_all']for r in rows),'tensor99',sum(not r['y_tensor99']for r in rows),'unexplained',sum(r['unexplained']for r in rows))
    for x in rows:
        if not x['byte_exact']:print(x['session'],x['stage'],x['case'],x['fp32_heads'],x['changed_codes'],x['same_full_cache_as_prior2'])
if __name__=='__main__':evaluate()
