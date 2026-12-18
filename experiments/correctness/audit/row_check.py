"""Independent row replay. Read affected inputs only, never patch an agent result."""
import json, csv, torch, triton, triton.language as tl, numpy as np
from safetensors.numpy import load_file
from pathlib import Path
from validation.qserve.kv4_replay import choose_card

@triton.jit
def intermediates(X, V, M, I:tl.constexpr, N:tl.constexpr, EXACT:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,N)
    base=X+row*2*I
    g=tl.load(base+col,col<I,0).to(tl.float32)
    b=tl.load(base+I+col,col<I,0).to(tl.float32)
    den=tl.exp(-g)+1.
    if EXACT:
        value=tl.div_rn(g,den)
    else:
        value=g/den
    h=value.to(tl.float16).to(tl.float32)
    v=(h*b).to(tl.float16).to(tl.float32)
    a=tl.max(tl.abs(v),0)
    tl.store(M+3*row,a)
    tl.store(M+3*row+1,127./a)
    tl.store(M+3*row+2,a/127.)
    tl.store(V+row*I+col,v,col<I)

def replay(data,exact):
    x=torch.from_numpy(data['X'].copy()).cuda()
    n,I=x.shape[0],x.shape[1]//2
    v=torch.empty((n,I),device='cuda',dtype=torch.float32)
    m=torch.empty((n,3),device='cuda',dtype=torch.float32)
    intermediates[(n,)](x,v,m,I,triton.next_power_of_2(I),exact)
    p,mul,scale=m.cpu().numpy().T
    v=v.cpu().numpy()
    assert np.array_equal(abs(v).max(1),p)
    q=data['codes']
    correct=np.float32(127.)/p
    normal=np.rint(v*correct[:,None]).astype('i1')
    fast=np.rint(v*mul[:,None]).astype('i1')
    scale_ok=((p/np.float32(127.)).astype('f2')==data['scales'])
    scale_gpu=(scale.astype('f2')==data['scales'])
    return [dict(ordinary=bool((fast[i]==q[i]).all() and scale_gpu[i]),correct_div=bool((normal[i]==q[i]).all() and scale_ok[i]),peak=float(p[i]),
            mul=float(mul[i]),rn=float(correct[i]),positions=[dict(column=int(j),v=float(v[i,j]),fast=float(np.float32(v[i,j]*mul[i])),rn=float(np.float32(v[i,j]*correct[i])),output=int(q[i,j]))for j in np.flatnonzero(data['ref'][i]!=q[i])[:16]]) for i in range(n)]

choose_card()
out=[]
for f in sorted(Path('raw').glob('*/*/summary.json')):
    s=json.loads(f.read_text())
    if s['task']!='swiglu':continue
    for o in s['observations']:
        alt=o.get('alternate',False)
        d=load_file(f.parent/(str(o['case']+100*alt)+'.safetensors'))
        mat=[replay(d,b) for b in [False,True]]
        for i,j in enumerate(o['rows']):
            out.append(dict(session=f.parent.parent.name,stage=f.parent.name,case=o['case'],alternate=alt,row=j,normal=mat[0][i],divide_rn=mat[1][i]))
Path('row_check.json').write_text(json.dumps(out,indent=2))
print(len(out),'rows: H100 expression reproduces',sum(any(r[k][m] for k in ('normal','divide_rn') for m in ('ordinary','correct_div')) for r in out))
