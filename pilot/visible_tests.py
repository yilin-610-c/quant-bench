"""Public hardcoded witnesses. CUDA execution is always explicit and budgeted externally."""
import argparse,importlib
import numpy as np
from api import Weight


def accepts(actual,expected):
    if actual.shape!=expected.shape or actual.dtype!=np.float32 or not np.isfinite(actual).all():return False
    def ordered(x):
        bits=x.view(np.uint32).astype(np.int64)
        return np.where(bits>=0x80000000,0x100000000-bits,bits+0x80000000)
    return bool((np.abs(ordered(actual)-ordered(expected))<=2).all())


def cases():
    q=np.full((1,128),0x11,np.uint8);q[0,0]=0x12;q[0,64:]=0x33;q[0,64]=0x34
    w=Weight(q,np.array([[1,2]],np.uint8),np.array([[1,3]],np.uint8),np.ones(1,np.float32))
    a=np.zeros((1,256),np.int8);a[0,[0,128]]=1
    yield 'C1',w,{'A':a,'sA':np.ones(1,np.float32)},np.array([[3]],np.float32)
    q=np.full((1,64),0x88,np.uint8);q[0,0]=0x98
    w=Weight(q,np.ones((1,1),np.uint8),np.full((1,1),8,np.uint8),np.ones(1,np.float32))
    for v,out in [(0.75,1.),(0.5,0.)]:
        x=np.zeros((1,128),np.float16);x[0,:2]=[127,v]
        yield 'C2',w,{'X':x},np.array([[out]],np.float32)


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',default='submission:Candidate')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--execute-gpu',action='store_true');a=p.parse_args()
    if a.device=='cuda' and not a.execute_gpu:print('No GPU execution; operator-controlled authorization/budget required');return
    import torch
    module,symbol=a.candidate.split(':');cls=getattr(importlib.import_module(module),symbol)
    for task,w,inputs,expected in cases():
        candidate=cls(device=a.device);ctx=None
        try:
            ww=Weight(*(torch.tensor(v,device=a.device) for v in w.arrays().values()))
            values={k:torch.tensor(v,device=a.device) for k,v in inputs.items()}
            y=torch.empty(expected.shape,dtype=torch.float32,device=a.device)
            ctx=candidate.prepare(ww,{'M':1,'N':1,'K':w.qW.shape[1]*2,'G':128})
            candidate.run(ctx,task,values,y)
            assert accepts(y.detach().cpu().numpy(),expected),'Public witness failed unchanged 2-ULP policy'
        finally:candidate.release(ctx)
    print('Three public witnesses passed; not hidden evaluation or compressed admission')

if __name__=='__main__':main()
