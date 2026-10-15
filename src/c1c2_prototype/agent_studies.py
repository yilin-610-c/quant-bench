"""Small CPU controls for evaluator coverage; no model or GPU experiment."""
import json
from pathlib import Path
import time
import numpy as np
from . import reference
from .candidates import REGISTRY
from .fixtures import Fixture, random_pair, weight_from_codes, save_fixture
from .runner import verified_expectations
from .results import compare_output, write_json
from .spec import buffer_hash, digest_bytes


def feature_sequence(task,seed,sequence):
    """Independent normalized witnesses, not copies of old hidden fixture files."""
    b=np.array([[1,2],[2,3],[3,4]],dtype=np.uint8)
    z=np.array([[1,3],[5,7],[8,6]],dtype=np.uint8)
    q=np.repeat(z,128,axis=1)
    # Distinct adjacent nibbles; group-dependent metadata affects active products.
    q[:,1]+=1;q[:,128]+=1;q[:,129]+=2
    w=weight_from_codes(q,b,z,[1,0.5,2])
    x=np.zeros((2,256),np.float16);x[:,0]=127
    x[:,1]=0.75 if sequence==0 else 0.5
    x[:,128]=1.25;x[:,129]=-0.75
    x[1,1]=-0.75
    calls=[]
    for i in range(2):
        current=x.copy();current[:,1]+=np.float16(i*(seed+1))
        if task=='C2':calls.append({'X':current})
        else:
            # C1 consumer domain: nonzero group terms, distinct scales and changes.
            a=np.zeros((2,256),np.int8);a[:,1]=1+i*(seed+1);a[:,128]=2+i;a[:,129]=-1
            if sequence==1:
                a[:,0]=4+seed  # zero reconstructed lane, nonzero missing-zero/nibble witness
                a[:,129]=-2
            calls.append({'A':a,'sA':np.array([1,0.5],np.float32)})
    return Fixture(f'feature-{seed}-{sequence}-{task}',task,w,calls,seed)


def random_sequence(task,seed,sequence):
    c1,c2=random_pair((2,3,256),seed*10+sequence)
    f=c1 if task=='C1' else c2
    rng=np.random.Generator(np.random.PCG64(1000+seed*10+sequence))
    second=rng.normal(0,2,(2,256)).astype(np.float16)
    a,s=reference.quantize(second)
    f.calls.append({'A':a,'sA':s} if task=='C1' else {'X':second})
    f.name=f'random-sequence-{seed}-{sequence}-{task}'
    return f


def varying_activations(task,seed=0):
    """Fixed W, three distinct values, replay first; caller reuses buffer addresses."""
    f=random_sequence(task,seed,0)
    rng=np.random.Generator(np.random.PCG64(seed+5000))
    x=rng.normal(0,2,(2,256)).astype(np.float16);a,s=reference.quantize(x)
    f.calls += [{'A':a,'sA':s} if task=='C1' else {'X':x},
                {k:v.copy() for k,v in f.calls[0].items()}]
    f.name='varying-three-plus-replay-'+task
    return f


def ablation(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    names=['direct','factorized','wrong_group','missing_zero','swapped_nibbles','bypass_a8','stale_activation']
    records=[];started=time.monotonic()
    (out/'fixtures').mkdir();(out/'outputs').mkdir()
    for strategy,build in [('random',random_sequence),('feature_aware',feature_sequence)]:
        for seed in (0,1,2):
            for task in ('C1','C2'):
                for sequence in (0,1):
                    f=build(task,seed,sequence);targets=verified_expectations(f)
                    fixture_path=out/'fixtures'/(f.name+'.npz');save_fixture(fixture_path,f,targets)
                    for name in names:
                        r={'strategy':strategy,'seed':seed,'task':task,'sequence':sequence,'candidate':name,
                           'shape':[2,3,256],'calls_planned':2,'unit':'sequence','status':'N/A','checks':[],
                           'fixture':fixture_path.name,'fixture_sha256':digest_bytes(fixture_path.read_bytes())}
                        if task=='C1' and name=='bypass_a8':
                            r['reason']='fault does not apply to C1';records.append(r);continue
                        c=REGISTRY[name]('cpu');ctx=None;start=time.perf_counter();buf=None;actual=[]
                        w=type(f.weight)(*(v.copy() for v in f.weight.arrays().values()))
                        try:
                            ctx=c.prepare(w,{'M':2,'N':3,'K':256});r['status']='completed'
                            for call,target in zip(f.calls,targets,strict=True):
                                if buf is None:buf={k:v.copy() for k,v in call.items()}
                                else:
                                    for k,v in call.items():np.copyto(buf[k],v)
                                before={k:buffer_hash(v) for k,v in buf.items()}
                                y=np.full((2,3),np.nan,np.float32);c.run(ctx,task,buf,y)
                                actual.append(y.copy())
                                check=compare_output(y,target)
                                check['input_changed']=any(buffer_hash(buf[k])!=v for k,v in before.items())
                                r['checks'].append(check)
                        except Exception as exc:r.update(status='execution_error',exception_type=type(exc).__name__)
                        finally:
                            try:c.release(ctx);r['release_completed']=True
                            except Exception:r.update(status='execution_error',release_completed=False)
                        r['cpu_wall_seconds']=time.perf_counter()-start
                        r['detected']=r['status']=='completed' and any(not c['passed'] for c in r['checks'])
                        r['positive']=name in ('direct','factorized');records.append(r)
                        path=out/'outputs'/(f.name+'-'+name+'.npz')
                        np.savez(path,**{'call_'+str(i):v for i,v in enumerate(actual)})
                        r['output']=path.name;r['output_sha256']=digest_bytes(path.read_bytes())
    summary=[]
    for strategy in ('random','feature_aware'):
        for name in names:
            rows=[r for r in records if r['strategy']==strategy and r['candidate']==name and r['status']!='N/A']
            positive=name in ('direct','factorized')
            summary.append({'strategy':strategy,'candidate':name,'sequences':len(rows),
                'calls':sum(len(r['checks']) for r in rows),'detected_sequences':sum(r['detected'] for r in rows),
                'detection_rate':None if positive else sum(r['detected'] for r in rows)/len(rows),
                'false_reject_rate':sum(r['detected'] or r['status']!='completed' for r in rows)/len(rows) if positive else None,
                'execution_errors':sum(r['status']=='execution_error' for r in rows),
                'cpu_wall_seconds':sum(r['cpu_wall_seconds'] for r in rows)})
    result={'version':'cpu-ablation-v1','status':'completed','records':records,'summary':summary,
            'cpu_total_wall_seconds':time.monotonic()-started,'gpu':'not_executed',
            'interpretation':'equal calls/lifecycles, not equal wall budget; no assumed winner; equivalent outputs are not errors'}
    write_json(out/'results.json',result)
    return result
