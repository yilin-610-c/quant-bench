"""One fixed tile-local W4 consumer. Imported only by an explicit CUDA candidate."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize_on_alignment=['qW','b','z','sW','A','sA','Y','D'])
def packed_w4_dot(qW,b,z,sW,A,sA,Y,D,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
                  WRITE_D:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    cols=tl.program_id(1)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.int32)
    for h in range(K//BK):
        ks=h*BK+kk
        a=tl.load(A+rows[:,None]*K+ks[None,:],rows[:,None]<M,other=0)
        packed=tl.load(qW+cols[:,None]*(K//2)+ks[None,:]//2,cols[:,None]<N,other=0).to(tl.int32)
        q=(packed >> ((ks[None,:]%2)*4)) & 15
        scale=tl.load(b+cols*(K//128)+h,cols<N,other=0).to(tl.int32)
        zero=tl.load(z+cols*(K//128)+h,cols<N,other=0).to(tl.int32)
        r=(scale[:,None]*(q-zero[:,None])).to(tl.int8)
        acc=tl.dot(a,tl.trans(r),acc,out_dtype=tl.int32)
    if WRITE_D:
        tl.store(D+rows[:,None]*N+cols[None,:],acc,(rows[:,None]<M)&(cols[None,:]<N))
    sa=tl.load(sA+rows,rows<M,other=1).to(tl.float64)
    sw=tl.load(sW+cols,cols<N,other=1).to(tl.float64)
    value=(acc.to(tl.float64)*sa[:,None])*sw[None,:]
    tl.store(Y+rows[:,None]*N+cols[None,:],value.to(tl.float32),(rows[:,None]<M)&(cols[None,:]<N))
