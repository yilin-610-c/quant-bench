"""Shared staged INT8 computation. No float GEMM or implicit backend fallback."""
import torch
from qkbench.tasks.c1c2.spec import UnsupportedBackend


def check_accumulation_bound(k):
    if k*16256 > 2**31-1:
        raise UnsupportedBackend('Conservative INT32 bound exceeded; legal task input is unsupported by this backend')


def reconstruct_weight(qW,b,z):
    """Canonical bytes -> padded contiguous [K,Npad] INT8 B; widened pre-zero math."""
    n,packed=qW.shape
    k=packed*2
    check_accumulation_bound(k)
    q=torch.empty((n,k),dtype=torch.int16,device=qW.device)
    q[:,0::2]=qW & 15
    q[:,1::2]=qW >> 4
    groups=torch.arange(k,device=qW.device)//128
    r=b[:,groups].to(torch.int16)*(q-z[:,groups].to(torch.int16))
    # Legal-input validation guarantees actual r in [-128,127]; no saturation.
    result=torch.zeros((k,((n+7)//8)*8),dtype=torch.int8,device=qW.device)
    result[:,:n].copy_(r.T.to(torch.int8))
    return result


def quantize_activation(x):
    """FP32 tensor/tensor division avoids CUDA's CPU-scalar reciprocal rewrite."""
    x32=x.to(torch.float32)
    maximum=x32.abs().amax(1)
    raw=maximum/torch.full_like(maximum,127)
    scale=torch.where(maximum==0,torch.ones_like(maximum),raw)
    quotient=x32/scale[:,None]
    return torch.round(quotient).clamp(-127,127).to(torch.int8),scale


def pad_activation(a):
    m,k=a.shape
    padded=torch.zeros((max(32,((m+7)//8)*8),k),dtype=torch.int8,device=a.device)
    padded[:m].copy_(a)
    return padded


def integer_gemm(a,b):
    check_accumulation_bound(a.shape[1])
    if a.dtype!=torch.int8 or b.dtype!=torch.int8 or a.device!=b.device:
        raise UnsupportedBackend('Expected same-device INT8 operands')
    if not a.is_contiguous() or not b.is_contiguous():
        raise UnsupportedBackend('This candidate uses the validated contiguous layout')
    if a.shape[0]<=16 or a.shape[1]%8 or b.shape[1]%8 or a.shape[1]!=b.shape[0]:
        raise UnsupportedBackend('Physical INT8 GEMM shape unsupported')
    result=torch._int_mm(a,b)
    if result.dtype!=torch.int32 or result.device!=a.device:
        raise RuntimeError('aten::_int_mm did not return same-device INT32')
    trace={'operator':'aten::_int_mm','A_dtype':str(a.dtype),'B_dtype':str(b.dtype),
           'D_dtype':str(result.dtype),'device':str(result.device),
           'A_shape':list(a.shape),'B_shape':list(b.shape),'D_shape':list(result.shape),
           'A_stride':list(a.stride()),'B_stride':list(b.stride()),'fallback':False}
    return result,trace


def epilogue(d,sA,sW,y):
    m,n=y.shape
    # Arithmetic choice, not S5's exact oracle. Output is checked by the same gate.
    y.copy_((d[:m,:n].to(torch.float64)*sA.to(torch.float64)[:,None]*sW[None,:]).to(torch.float32))
