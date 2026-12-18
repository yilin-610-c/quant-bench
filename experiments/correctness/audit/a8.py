"""Look for a shared peak for each changed row, using the existing SwiGLU error model."""
import os,json,csv,collections
from pathlib import Path
import numpy as np,torch
from safetensors.numpy import load_file
from qkbench.bench.swiglu import output_bounds
from qkbench.bench.inputs import Fixtures
root=Path(__file__).resolve().parent

def codes(v):
    v=v.astype(np.float32)
    a=abs(v).max(axis=-1,keepdims=True)
    q=np.rint(v*(np.float32(127)/a)).astype('i1')
    return q,(a[:,0]/np.float32(127)).astype('f2'),a

def audit(x):
    g,up=np.split(x['X'],2,axis=1)
    a,b=x['codes'],x['scales']
    gate=g.astype(np.float64)
    silu=gate/(1+np.exp(-gate))
    reference=Fixtures.swiglu(torch.from_numpy(x['X'].copy()))[1]
    assert np.array_equal(reference[0].numpy(),x['ref']) and np.array_equal(reference[1].numpy(),x['s0'])
    err=abs(silu)*(8+2*abs(gate))*np.finfo(np.float32).eps
    with np.errstate(over='ignore'):
        mid=(g.astype('f4')/(1+np.exp(-g.astype('f4')))).astype('f2')*up
    q,s,peak=codes(mid)
    assert np.array_equal(q,x['ref']) and np.array_equal(s,x['s0'])
    precise=silu.astype('f2')*up
    q64,s64,p64=codes(precise)
    # Each candidate intermediary comes from the same stated pre-rounding interval.
    # The row peak, scale, and reciprocal are fixed for every channel in a row.
    valid=np.zeros_like(q,dtype=bool)
    realized=valid.copy()
    for sample in (silu-err,silu,silu+err):
        v=(sample.astype('f2')*up).astype('f4')
        legal=(abs(v)<=peak)&(np.rint(v*(np.float32(127)/peak))==a)
        valid |= legal
        realized |= legal&(abs(v)==peak)
    joint=(b==s)&valid.all(1)&realized.any(1)
    single=output_bounds(torch.from_numpy(x['X'].copy()))
    def inside(name,y):
        lo,hi=(v.numpy() for v in single[name])
        return ((lo<=y)&(y<=hi)).reshape(len(y),-1).all(1)
    envelope=inside('codes',a)&inside('scales',b)
    # Re-evaluate only public arithmetic; an independent CPU torch expression.
    gt,ut=torch.from_numpy(x['X'].copy()).chunk(2,dim=1)
    qt,st,_=codes(((gt.float()/(1+torch.exp(-gt.float()))).half()*ut).half().numpy())
    def eq(qt,st):return (qt==a).all(1)&(st==b)
    return dict(common_peak=joint,interval_ok=envelope,fp64_silu=eq(q64,s64),torch_expr=eq(qt,st)),(q64,mid,precise,peak,p64)

def run():
    out=[]; diff=[]
    for m in sorted(root.glob("raw/*/*/summary.json")):
        obs=json.loads(m.read_text())
        if obs['task']!='swiglu':continue
        for item in obs['observations']:
            alt=item.get('alternate',False)
            x=load_file(m.parent/(str(item['case']+100*alt)+'.safetensors'))
            stats,(q64,v,v64,peak,p64)=audit(x)
            assert len(x['codes'])==len(item['rows'])
            for ri,idx in enumerate(item['rows']):
                row=dict(session=m.parent.parent.name,stage=m.parent.name,case=item['case'],alternate=alt,row=idx)
                changed=np.flatnonzero(x['ref'][ri]!=x['codes'][ri])
                out.append(dict(**row,width=x['codes'].shape[1],changed=len(changed),scale_identical=bool(x['scales'][ri]==x['s0'][ri]),**{k:bool(v[ri]) for k,v in stats.items()}))
                for k in changed:
                    diff.append(dict(**row,column=k,cpu_numpy=int(x['ref'][ri,k]),gpu_candidate=int(x['codes'][ri,k]),fp64_silu=int(q64[ri,k]),coordinate_numpy=float(v[ri,k])*float(np.float32(127)/peak[ri,0]),coordinate_fp64_silu=float(v64[ri,k])*float(np.float32(127)/p64[ri,0])))
    for name,items in [('swi_rows',out),('swi_diffs',diff)]:
        with (root/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,items[0]);w.writeheader();w.writerows(items)
    print(len(out),len(diff),collections.Counter((r['stage']=='private',r['common_peak'],r['interval_ok'],r['fp64_silu'],r['torch_expr']) for r in out))
    unique={(r['stage']=='private',r['case'],r['alternate'],r['row'],r['column'],r['cpu_numpy'],r['gpu_candidate'],r['fp64_silu']) for r in diff}
    print(len(unique),sorted(unique)[:14])
if __name__=='__main__':run()
