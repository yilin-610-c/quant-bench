"""Known-allocation and multi-operation instrumentation probes, not candidates."""
from types import SimpleNamespace
import numpy as np
from .measurement import FlowTimer, allocation_phase, inventory_metric, synchronize
from .results import write_json
from .study_worker import initialize_backend

MIB=1024**2


class AllocationProbe:
    backend='torch'
    event_stream_joined=True

    def __init__(self,device='cuda',stream='current'):
        import torch
        self.device=device;self.stream_mode=stream;self.calls=0;self.prepares=0
        self.stream=torch.cuda.Stream() if device=='cuda' and stream!='current' else None
        self.event_stream_joined=stream!='unjoined'

    def prepare(self,canonical):
        import torch
        self.prepares+=1
        persistent=torch.empty(MIB,dtype=torch.float32,device=self.device).fill_(3)
        return {'canonical':canonical,'canonical_view':canonical[:16],
                'persistent':persistent,'persistent_view':persistent[:16]}

    def run(self,ctx,y):
        import torch
        def work():
            scratch=torch.empty(2*MIB,dtype=torch.float32,device=self.device).fill_(3)
            for _ in range(32):scratch.add_(1)
            y.copy_(scratch[:1])
        if self.stream is None:work()
        else:
            # Declare dependencies in both directions for the joined variant.
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):work()
            if self.event_stream_joined:torch.cuda.current_stream().wait_stream(self.stream)
        self.calls+=1

    def release(self,ctx):
        if ctx is not None:ctx.clear()


def validate_instruments(output,uuid):
    import torch
    output.mkdir(parents=True,exist_ok=False)
    result={'status':'running','probes':[],'observed_gpu':initialize_backend('cuda',uuid)}
    try:
        for stream in ['current','joined','unjoined']:
            candidate=AllocationProbe(stream=stream);ctx=None
            canonical=torch.zeros(MIB//2,dtype=torch.float32,device='cuda')  # 2 MiB
            # Maintained diagnostic code, not an unknown submission declaration.
            y=torch.zeros(1,device='cuda');timer=FlowTimer(candidate,trusted_stream_boundary=True)
            probe={'stream':stream,'timing_samples':[]};result['probes'].append(probe)
            try:
                ctx,probe['prepare_timing']=timer.call(lambda:candidate.prepare(canonical))
                for _ in range(6):
                    _,sample=timer.call(lambda:candidate.run(ctx,y))
                    probe['timing_samples'].append(sample)
                    assert y.item()==35,'Incomplete GPU operation flow'
                assert candidate.prepares==1 and candidate.calls==6
                if stream=='unjoined':
                    assert all(s['gpu_ms'] is None and s['gpu_status']=='not_measured' for s in probe['timing_samples'])
                else:
                    assert all(s['gpu_ms']>0 for s in probe['timing_samples'])
                    assert np.median([s['wall_ms'] for s in probe['timing_samples']])>=np.median([s['gpu_ms'] for s in probe['timing_samples']])
                candidate.release(ctx);ctx=None
                # Distinct fresh context; timing has already warmed the known allocation operations.
                ctx,mem=allocation_phase(candidate,lambda:candidate.prepare(canonical))
                probe['memory_prepare']=mem
                metric=inventory_metric(ctx,'cuda',canonical={'canonical':canonical})
                probe['owned_storage']=metric
                assert metric['value']==4*MIB and metric['evidence']['canonical_alias_bytes_excluded']==2*MIB
                assert mem['status']=='measured' and mem['after']['allocated']-mem['before']['allocated']==4*MIB
                _,mem=allocation_phase(candidate,lambda:candidate.run(ctx,y));probe['memory_run']=mem
                assert y.item()==35
                assert mem['status']=='measured' and mem['transient_peak']['value']==8*MIB
            finally:
                candidate.release(ctx);synchronize(candidate)
                probe['release_completed']=ctx is None or ctx=={}
                write_json(output/'probe.json',result)
        result['status']='passed'
    except BaseException as exc:
        result.update(status='failed',reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:write_json(output/'probe.json',result)
    return result


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-gpu',action='store_true')
    parser.add_argument('--device-uuid');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.execute_gpu:print('Prepared only; no GPU operations.')
    elif not args.device_uuid or not args.output:parser.error('Explicit UUID and output required')
    else:validate_instruments(args.output,args.device_uuid)
