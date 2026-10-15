"""Standalone CPU worker. Mounted without the research package or expected values.

This code mediates ordinary candidates; arbitrary native code can spoof its status.
Only the parent owns correctness and execution validity.
"""
import importlib
import json
import os
from pathlib import Path
import struct
import sys

protocol = os.fdopen(os.dup(1), 'wb', buffering=0)
sys.stdout = sys.stderr  # candidate logs are bounded by parent, never feedback
sys.path[:0] = ['/public','/submission']
import numpy as np
from api import Weight

MAX_FRAME = 2**20


def receive():
    header=sys.stdin.buffer.read(4)
    if len(header)!=4:raise EOFError('missing command')
    size=struct.unpack('!I',header)[0]
    if size>MAX_FRAME:raise ValueError('oversized command')
    raw=sys.stdin.buffer.read(size)
    if len(raw)!=size:raise EOFError('truncated command')
    return json.loads(raw)


def send(message):
    raw=json.dumps(message,allow_nan=False).encode()
    if len(raw)>MAX_FRAME:raise ValueError('oversized response')
    protocol.write(struct.pack('!I',len(raw))+raw)


def arrays(description):
    return {name:np.memmap('/data/'+d['file'],dtype=d['dtype'],mode='r+',shape=tuple(d['shape']))
            for name,d in description.items()}


def main():
    init=receive();token=init['token'];ctx=candidate=None
    def reply(status,**kwargs):send(dict(token=token,status=status,**kwargs))
    stage='build_error'
    try:
        module,symbol=init['entrypoint'].split(':')
        loaded=importlib.import_module(module)
        if not Path(getattr(loaded,'__file__','')).resolve().is_relative_to('/submission'):
            raise ValueError('entrypoint resolved outside submission')
        candidate=getattr(loaded,symbol)(device='cpu')
        backend=getattr(candidate,'backend','numpy')
        if backend not in ('numpy','torch'):raise ValueError('unsupported CPU backend')
        weights=arrays(init['weight'])
        if backend=='torch':
            import torch
            torch.set_num_threads(1)
            weights={k:torch.from_numpy(v) for k,v in weights.items()}
        stage='prepare_error';ctx=candidate.prepare(Weight(**weights),init['static_spec'])
        reply('prepared',activation_received=False)
        buffers=None;identities=None
        while True:
            command=receive()
            if command['token']!=token:raise ValueError('identity mismatch')
            if command['kind']=='release':break
            if command['kind']!='run':raise ValueError('bad command')
            stage='run_error'
            if buffers is None:
                buffers=arrays(command['inputs'])
                y=arrays({'Y':command['output']})['Y']
                if backend=='torch':
                    buffers={k:torch.from_numpy(v) for k,v in buffers.items()};y=torch.from_numpy(y)
                identities={k:int(v.data_ptr()) if backend=='torch' else int(v.ctypes.data) for k,v in buffers.items()}
            candidate.run(ctx,init['task'],buffers,y)
            reply('output',call_index=command['call_index'],buffer_identities=identities)
    except Exception:
        # Fixed category only. Traceback remains private bounded stderr if desired.
        import traceback
        traceback.print_exc()
        reply(stage)
    finally:
        if candidate is not None:
            try:
                candidate.release(ctx)
                reply('released',trust='worker_report_only')
            except Exception:
                reply('release_error')


if __name__=='__main__':main()
