"""Compressed candidate: no full decoded weight tensor, no CPU arithmetic fallback."""
from pathlib import Path
import time
import torch
from .int8_ops import check_accumulation_bound,quantize_activation
from .spec import UnsupportedBackend

CONFIG={'BM':16,'BN':32,'BK':128,'num_warps':4,'num_stages':2,'enable_fp_fusion':False}


def check_shape(spec,n,k):
    check_accumulation_bound(k)
    if k<=0 or k%128 or n<=0 or spec['M']<=0 or spec['N']!=n or spec['K']!=k:
        raise UnsupportedBackend('Inconsistent canonical/static dimensions')


class TritonW4:
    backend='torch'
    event_stream_joined=True

    def __init__(self,device='cuda'):
        if device!='cuda':raise UnsupportedBackend('triton_w4 requires CUDA; no expanded/CPU fallback')
        self.device=device;self.launch_calls=0;self.compiled=[];self.compile_observations=[]
        self.last_gemm=None

    def _args(self,ctx,a,sa,y,d):
        m,n,k=self.shape
        return (ctx['qW'],ctx['b'],ctx['z'],ctx['sW'],a,sa,y,d,m,n,k)

    def prepare(self,w,static_spec):
        n,p=w.qW.shape;k=2*p;check_shape(static_spec,n,k)
        import triton
        from triton.runtime.jit import MockTensor
        from .triton_w4_kernel import packed_w4_dot
        if not triton.__version__.startswith('3.6.'):
            raise UnsupportedBackend('H100 study pins Triton 3.6; do not silently change compiler')
        self.kernel=packed_w4_dot;self.shape=(static_spec['M'],n,k)
        self.grid=((static_spec['M']+15)//16,(n+31)//32)
        ctx=w.arrays().copy()  # borrow canonical tensors only, including FP32 outer scale
        args=self._args(ctx,MockTensor(torch.int8),MockTensor(torch.float32),
                        MockTensor(torch.float32),MockTensor(torch.float32))
        start=time.perf_counter_ns()
        compiled=self.kernel.warmup(*args,WRITE_D=False,grid=self.grid,**CONFIG)
        self.compiled.append(compiled)
        self.compile_observations.append({'wall_ms':(time.perf_counter_ns()-start)/1e6,
            'scope':'prepare warmup compile/cache lookup; no activation values or kernel execution',
            'kernel_hash':str(compiled.hash)})
        return ctx

    def run(self,ctx,task,inputs,y):
        if task=='C1':a,sa=inputs['A'],inputs['sA']
        elif task=='C2':a,sa=quantize_activation(inputs['X'])
        else:raise UnsupportedBackend('Unknown task')
        compiled=self.kernel[self.grid](*self._args(ctx,a,sa,y,y),WRITE_D=False,**CONFIG)
        if not any(k.hash==compiled.hash for k in self.compiled):self.compiled.append(compiled)
        self.launch_calls+=1
        self.last_gemm={'operator':'triton::packed_w4_dot','weight_source_dtype':'torch.uint8',
            'dot_A_dtype':'int8','dot_weight_dtype':'int8','accumulator_dtype':'int32',
            'Y_dtype':str(y.dtype),'device':str(y.device),'logical_shape':list(self.shape),
            'global_weight_expansion':False,'global_D':False,'fallback':False,
            'kernel_hash':str(compiled.hash),'prepare_kernel_match':any(o['kernel_hash']==str(compiled.hash) for o in self.compile_observations)}

    def diagnostic_integer_dot(self,ctx,a,sa,y):
        """Controlled debugging only. Never used by the submission or timing flow."""
        m,n,_=self.shape;d=torch.empty((m,n),dtype=torch.int32,device=self.device)
        compiled=self.kernel[self.grid](*self._args(ctx,a,sa,y,d),WRITE_D=True,**CONFIG)
        self.compiled.append(compiled)
        return d

    def save_artifacts(self,directory):
        paths=[]
        for i,kernel in enumerate(self.compiled):
            for kind,value in kernel.asm.items():
                path=Path(directory)/f'compiled_{i}.{kind}'
                path.write_bytes(value if isinstance(value,bytes) else str(value).encode())
                paths.append(path)
        return paths

    def diagnostics(self):
        return {'strategy':'tile_local_compressed_w4','launch_calls':self.launch_calls,'last_gemm':self.last_gemm,
                'tile':CONFIG,'compile_observations':self.compile_observations,
                'weight_global_intermediates':[],
                'compiled_resources':[{'kernel_hash':str(k.hash),
                    'shared_bytes':getattr(k.metadata,'shared',None),
                    'registers':getattr(k,'n_regs',None),'spills':getattr(k,'n_spills',None)} for k in self.compiled],
                'memory_coverage':'context tensor storage only; compiled modules/library/spill backing not fully accounted'}

    def release(self,ctx):
        if ctx is not None:ctx.clear()
        self.compiled.clear()
        self.kernel=None
