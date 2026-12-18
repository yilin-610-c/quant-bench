"""Example single-entry Python/Triton submission. Compile shapes, read this call's tensors."""
import triton
import triton.language as tl


@triton.jit
def _gemm(A,P,Z,S,C,T,Y, M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    high=n%32//16
    quarter=n%16//8
    lane=n%8
    meta=n//32*32+lane*4+high*2+quarter
    acc=tl.full((BM,BN),0,tl.int32)
    for g in range(K//BK):
        k=g*BK+tl.arange(0,BK)
        a=tl.load(A+m[:,None]*K+k[None,:],mask=m[:,None]<M,other=0)
        addr=((n//32)[None,:]*(K//32)+(k//32)[:,None])*512+64*lane[None,:]
        addr+=16*((k%16//4)[:,None])+8*((k%32//16)[:,None])+4*quarter[None,:]+(k%4)[:,None]
        b=tl.load(P+addr).to(tl.uint8)
        q=(b>>(4*high[None,:]))&15
        s=tl.load(S+(g*BK//128)*N+meta).to(tl.uint8)
        z=tl.load(Z+(g*BK//128)*N+meta).to(tl.int32)
        w=(q*s[None,:]+z[None,:]).to(tl.int8)
        acc=tl.dot(a,w,acc)
    gain=tl.load(T+m,mask=m<M,other=0).to(tl.float32)[:,None]*tl.load(C+n).to(tl.float32)[None,:]
    tl.store(Y+m[:,None]*N+n[None,:],acc.to(tl.float32)*gain,mask=m[:,None]<M)


def run(A,qweight,s2_zeros,s2_scales,s1_scales,ascales,Y):
    m,k=A.shape
    n=Y.shape[1]
    _gemm[(triton.cdiv(m,32),n//64)](A,qweight,s2_zeros,s2_scales,s1_scales,ascales,Y,m,n,k,32,64,64)
