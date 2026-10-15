"""Same computation, different placement of fixed-W integer reconstruction."""
import torch
from . import int8_ops
from .spec import UnsupportedBackend


class OnlineInt8:
    backend='torch'
    event_stream_joined=True
    strategy='online_staged'

    def __init__(self,device='cpu'):
        self.device=device
        torch.set_num_threads(1)
        self.reconstruction_calls=0
        self.gemm_calls=0
        self.last_gemm=None
        if device=='cuda':
            if not torch.__version__.split('+')[0].startswith('2.11.'):
                raise UnsupportedBackend('CUDA path validated against PyTorch 2.11 only')
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')

    def reconstruct(self,qW,b,z):
        result=int8_ops.reconstruct_weight(qW,b,z)
        self.reconstruction_calls+=1
        return result

    def prepare(self,w,static_spec):
        int8_ops.check_accumulation_bound(w.qW.shape[1]*2)
        # Borrow canonical input storage read-only; only the outer FP64 copy is owned.
        return {'qW':w.qW,'b':w.b,'z':w.z,'sW':w.sW.to(torch.float64)}

    def weight_for_run(self,ctx):
        return self.reconstruct(ctx['qW'],ctx['b'],ctx['z'])

    def run(self,ctx,task,inputs,y):
        a,sA=(int8_ops.quantize_activation(inputs['X']) if task=='C2' else (inputs['A'],inputs['sA']))
        b=self.weight_for_run(ctx)
        d,self.last_gemm=int8_ops.integer_gemm(int8_ops.pad_activation(a),b)
        self.gemm_calls+=1
        int8_ops.epilogue(d,sA,ctx['sW'],y)

    def diagnostics(self):
        # Optional telemetry for this controlled candidate, not an interface requirement.
        return {'strategy':self.strategy,'reconstruction_calls':self.reconstruction_calls,
                'reconstruction_stage':'run' if self.strategy=='online_staged' else 'prepare',
                'gemm_calls':self.gemm_calls,'last_gemm':self.last_gemm}

    def release(self,ctx):
        if ctx is not None:ctx.clear()


class ExpandedInt8(OnlineInt8):
    strategy='prepare_expanded'

    def prepare(self,w,static_spec):
        int8_ops.check_accumulation_bound(w.qW.shape[1]*2)
        return {'B':self.reconstruct(w.qW,w.b,w.z),'sW':w.sW.to(torch.float64)}

    def weight_for_run(self,ctx):
        return ctx['B']
