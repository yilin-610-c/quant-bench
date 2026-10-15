"""Public hand-worked witness; no oracle, hidden inputs or research imports."""
import numpy as np


def check(candidate_class):
    from api import Weight
    q=np.full((1,64),0x88,np.uint8);q[0,0]=0x98
    w=Weight(qW=q,b=np.ones((1,1),np.uint8),z=np.full((1,1),8,np.uint8),sW=np.ones(1,np.float32))
    x=np.zeros((1,128),np.float16);x[0,0]=127;x[0,1]=.75
    y=np.full((1,1),np.nan,np.float32)
    c=candidate_class(device='cpu');ctx=c.prepare(w,{'M':1,'N':1,'K':128,'G':128})
    try:
        c.run(ctx,'C2',{'X':x},y)
        # amax=127, scale=1, RNE(.75)=1: target=1; FP16 bypass=0.75.
        assert y.dtype==np.float32 and y.shape==(1,1) and y[0,0]==np.float32(1)
    finally:c.release(ctx)
