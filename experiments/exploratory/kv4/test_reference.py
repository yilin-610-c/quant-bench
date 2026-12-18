import numpy as np
import pytest
from reference import SIZE,fields,encode,decode,step,append_mask,history

def test_unsigned_packing_and_fractional_zero():
    # Range [-1, 9] gives scale 2/3 and zero point 1.5.
    x=np.tile(np.array([-1.,9.,1.,5.],np.float16),32)[None]
    q,s,z=encode(x)
    assert q[0,0]==240 and s[0]==np.float16(2/3) and z[0]==1.5
    reconstructed=decode(q,s,z)
    assert reconstructed[0,0]==-1 and reconstructed[0,1]==9
    with pytest.raises(ValueError):
        encode(np.ones_like(x))

def test_first_token_and_crossing():
    rng=np.random.default_rng(66)
    state=np.zeros((6,SIZE+64),np.uint8)
    state[:,SIZE:]=43
    ids=np.array([[4,0],[3,5]])
    for n in range(66):
        x=rng.normal(size=6144).astype(np.float16)
        y,new=step(x,state,ids,n)
        if n==0:
            v=x[-1024:].reshape(8,128).astype(np.float64)
            np.testing.assert_allclose(y,np.repeat(v,4,axis=0)/(1+1e-6),atol=1e-12)
        mask=append_mask(state.shape,ids,n)
        assert mask.sum()==1088
        np.testing.assert_array_equal(new[~mask],state[~mask])
        # A separate read includes the appended V in logical position order.
        old=history(new,ids[1],n+1)
        q,s,z=encode(x[-1024:].reshape(8,128))
        np.testing.assert_array_equal(old[:,-1],decode(q,s,z))
        state=new
    assert not state[[1,2],:SIZE].any()
    with pytest.raises(ValueError):
        step(x,state,np.array([[4,0],[3,4]]),64)
    with pytest.raises(ValueError):
        step(x,state,ids,128)
