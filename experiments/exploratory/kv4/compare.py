"""Diff on identical input states. Aggregate only. No guessed acceptance thresholds."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reference import step,fields,append_mask,SIZE

def compare(src):
    docs=[json.loads(l) for l in (src/'projected/manifest.jsonl').read_text().splitlines()]
    data=np.load(src/'native/steps.npz',allow_pickle=False)
    seqs=[np.load(src/'projected'/d['file'],allow_pickle=False) for d in docs if d['split']=='dev']
    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in seqs]==list(data['sha256'])
    states=data['states'].reshape(67,4,4,-1)
    outputs=data['outputs']
    ids=np.arange(4).reshape(2,2)
    base=np.zeros_like(states[0,0])
    base[:,SIZE:]=91
    diffs=[]; affected=[]; errors=[]; norm=[]; mixed=[]; altered=0
    for b,seq in enumerate(seqs):
        for n,x in enumerate(seq):
            old=base if n==0 else states[n-1,b]
            y,expected=step(x,old,ids,n)
            actual=states[n,b]
            m=append_mask(actual.shape,ids,n)
            assert m.sum()==1088
            altered+=int(np.count_nonzero((actual!=old)&~m))
            delta=abs(outputs[n,b].astype(np.float64)-y)
            assert np.isfinite(delta).all()
            errors.append(delta.max())
            norm.append(np.linalg.norm(delta)/np.linalg.norm(y))
            row=[]
            for ki in ids[:,n//64]:
                got=fields(actual[ki]); ref=fields(expected[ki])
                ga,ra=got[0][:,n%64],ref[0][:,n%64]
                counts=[int(np.count_nonzero((ga&15)!=(ra&15))+np.count_nonzero((ga>>4)!=(ra>>4)))]
                counts.extend(int(np.count_nonzero(a[:,n%64]!=c[:,n%64])) for a,c in zip(got[1:],ref[1:]))
                row.extend(counts)
            if any(row): affected.append(dict(sequence=b,position=n,differences=row))
            diffs.append(row)
        n=data['positions'][b]
        mixed.append(dict(history=int(n),same_output=bool(np.array_equal(data['mixed'][b],outputs[n,b])),
                   same_pages=bool(np.array_equal(data['mixed_states'][b].reshape(4,-1),states[n,b]))))
    return dict(revision="02b2925aa6fa3b92b06316a1524b7f38922cd9c8",device="H100 80GB HBM3",
        fixture="Llama-3-8B FP32 layer 0 pre-RoPE projections cast to FP16; dev only; 67 decode steps",
        requests=len(seqs),native_calls=len(outputs),request_steps=len(errors),non_target_byte_changes=altered,
        output_max_abs=float(max(errors)),max_relative_l2=float(max(norm)),median_relative_l2=float(np.median(norm)),
        field_order=["K_code","K_scale","K_zero","V_code","V_scale","V_zero"],
        differences=np.sum(diffs,0).tolist(),affected_steps=len(affected),details=affected,mixed_batch=mixed)
if __name__=="__main__":
    result=compare(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k!="details"})
