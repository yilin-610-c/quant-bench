"""Standalone inputs-only CUDA adapter; prepared in M7, NOT GPU VALIDATED.

No targets, research package or API credentials are mounted. Device-side input
checks and stage telemetry are worker reports, not independent parent evidence.
"""
import importlib
import json
import os
from pathlib import Path
import struct
import sys
import time

protocol=os.fdopen(os.dup(1),'wb',buffering=0)
sys.stdout=sys.stderr
sys.path[:0]=['/public','/submission']


def receive():
    header=sys.stdin.buffer.read(4)
    if len(header)!=4:raise EOFError('missing command')
    n=struct.unpack('!I',header)[0]
    if n>2**20:raise ValueError('oversized command')
    raw=sys.stdin.buffer.read(n)
    if len(raw)!=n:raise EOFError('truncated command')
    return json.loads(raw)


def send(value):
    raw=json.dumps(value,allow_nan=False).encode()
    if len(raw)>16384:raise ValueError('oversized status')
    protocol.write(struct.pack('!I',len(raw))+raw)


def main():
    init=receive();token=init['token'];candidate=ctx=None;stage='build_error'
    def reply(status,**kwargs):send(dict(token=token,status=status,**kwargs))
    try:
        start=time.monotonic()
        import numpy as np
        import torch
        from api import Weight
        torch.cuda.init()
        if torch.cuda.device_count()!=1:raise ValueError('exactly one visible device required')
        device=torch.cuda.get_device_properties(0)
        actual=str(device.uuid).lower().removeprefix('gpu-')
        if actual!=init['gpu_uuid'].lower().removeprefix('gpu-'):raise ValueError('device identity mismatch')
        torch.cuda.synchronize()
        reply('initialized',worker_report={'gpu_uuid':str(device.uuid),
            'framework_initialization_wall_seconds':time.monotonic()-start,'trust':'untrusted_worker'})
        def arrays(desc):
            return {name:np.memmap('/data/'+d['file'],dtype=d['dtype'],mode='r+',shape=tuple(d['shape']))
                    for name,d in desc.items()}
        module,symbol=init['entrypoint'].split(':');start=time.monotonic()
        loaded=importlib.import_module(module)
        if not Path(loaded.__file__).resolve().is_relative_to('/submission'):raise ValueError('external entrypoint')
        candidate=getattr(loaded,symbol)(device='cuda')
        if candidate.backend!='torch':raise ValueError('CUDA adapter requires torch tensors')
        load_wall=time.monotonic()-start
        host_w=arrays(init['weight']);start=time.monotonic()
        weights={k:torch.from_numpy(v).to('cuda') for k,v in host_w.items()}
        torch.cuda.synchronize();staging=time.monotonic()-start
        original_w={k:v.clone() for k,v in weights.items()}
        stage='prepare_error';start=time.monotonic()
        ctx=candidate.prepare(Weight(**weights),init['static_spec']);torch.cuda.synchronize()
        reply('prepared',worker_report={'load_wall_seconds':load_wall,'fixed_w_h2d_wall_seconds':staging,
            'prepare_including_candidate_jit_wall_seconds':time.monotonic()-start,
            'jit_separation':'not_measured; arbitrary candidate build boundary unavailable',
            'activation_received':False,'trust':'untrusted_worker'})
        current=None;first=True
        while True:
            command=receive()
            if command['token']!=token:raise ValueError('identity mismatch')
            if command['kind']=='release':break
            if command['kind']!='run':raise ValueError('bad command')
            stage='run_error';host=arrays(command['inputs']);host_y=arrays({'Y':command['output']})['Y']
            start=time.monotonic()
            if current is None:
                current={k:torch.empty(v.shape,dtype=torch.from_numpy(v).dtype,device='cuda') for k,v in host.items()}
                y=torch.empty(host_y.shape,dtype=torch.float32,device='cuda')
            for k,v in host.items():current[k].copy_(torch.from_numpy(v))
            y.fill_(float('nan'));torch.cuda.synchronize();h2d=time.monotonic()-start
            originals={k:v.clone() for k,v in current.items()};torch.cuda.synchronize()
            start=time.monotonic();candidate.run(ctx,init['task'],current,y);torch.cuda.synchronize()
            wall=time.monotonic()-start
            changes=[k for k,v in current.items() if not torch.equal(v,originals[k])]
            changes+=['W_'+k for k,v in weights.items() if not torch.equal(v,original_w[k])]
            np.copyto(host_y,y.cpu().numpy())
            # Parent independently validates bytes/shape/finite/2-ULP; it does
            # not trust these claimed stream, mutation or timing observations.
            reply('output',call_index=command['call_index'],worker_report={
                'run_kind':'first_run' if first else 'subsequent_run','synchronized_wall_seconds':wall,
                'caller_staging_wall_seconds':h2d,'device_mutations':changes,
                'buffer_identities':{k:int(v.data_ptr()) for k,v in current.items()},
                'gpu_event':{'status':'not_measured','value':None},'trust':'untrusted_worker'})
            first=False
    except Exception:
        import traceback
        traceback.print_exc();reply(stage)
    finally:
        if candidate is not None:
            try:candidate.release(ctx);torch.cuda.synchronize();reply('released',trust='worker_report_only')
            except Exception:reply('release_error')


if __name__=='__main__':main()
