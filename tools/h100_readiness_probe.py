"""Prepared diagnostic only: GPU execution needs separate scope/allocation authorization."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-gpu',action='store_true')
    parser.add_argument('--device-uuid',help='Explicit allocated GPU UUID; no idle-device discovery')
    parser.add_argument('--allocation-note',help='Description of the independently authorized allocation')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.execute_gpu:
        print('Prepared only. No GPU operation. See reports/baseline_readiness.md for the proposed run scope.')
        return
    if not all([args.device_uuid,args.allocation_note,args.output]):
        parser.error('--execute-gpu requires --device-uuid, --allocation-note and --output')
    os.environ['CUDA_VISIBLE_DEVICES']=args.device_uuid
    import numpy as np
    import torch
    from c1c2_prototype.environment import inspect_environment
    from c1c2_prototype.numerics import load_case
    from c1c2_prototype.spec import ROOT
    assert torch.__version__.split('+')[0].startswith('2.11.'),'probe reviewed against PyTorch 2.11 only; no fallback'
    assert torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).replace('GPU-','').lower()==args.device_uuid.replace('GPU-','').lower()
    assert 'H100' in props.name
    started=time.monotonic()
    _,_,x,_,_=load_case(ROOT/'tests/fixtures/h100_c2_row2.json')
    maximum=torch.tensor(np.abs(x.astype(np.float32)).max(1),device='cuda')
    scalar_scale=maximum/127
    tensor_scale=maximum/torch.full_like(maximum,127)
    # Diagnostic intermediates are deliberately outside the candidate interface.
    scales={'scalar_bits':scalar_scale.cpu().numpy().view(np.uint32).tolist(),
            'tensor_bits':tensor_scale.cpu().numpy().view(np.uint32).tolist()}
    probes=[]
    for m,n,k in [(1,8,128),(16,8,256),(32,16,256)]:
        assert time.monotonic()-started<300
        assert 16256*k<=np.iinfo(np.int32).max
        aa=((np.arange(m*k,dtype=np.int64)%31)-15).astype(np.int8).reshape(m,k)
        bb=((np.arange(k*n,dtype=np.int64)%17)-8).astype(np.int8).reshape(k,n)
        padded_m=max(32,((m+7)//8)*8)
        a=torch.zeros((padded_m,k),dtype=torch.int8,device='cuda')
        a[:m].copy_(torch.tensor(aa,device='cuda'))
        b=torch.tensor(bb,device='cuda')
        result=torch._int_mm(a,b)[:m].cpu().numpy()
        np.testing.assert_array_equal(result,aa.astype(np.int64)@bb.astype(np.int64))
        probes.append({'M':m,'N':n,'K':k,'internal_M':padded_m,'status':'passed'})
    torch.cuda.synchronize()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'scope':'correctness diagnostics only; not performance',
        'allocation_note':args.allocation_note,'device_uuid':args.device_uuid,'environment':inspect_environment(),
        'scales':scales,'int_mm_probes':probes,'elapsed_diagnostic_wall_seconds':time.monotonic()-started},indent=2))


if __name__=='__main__':main()
