"""Bounded INT8/quantization diagnostics; no GPU without explicit execution args."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-gpu',action='store_true')
    parser.add_argument('--device-uuid')
    parser.add_argument('--allocation-note')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.execute_gpu:
        print('Prepared only; no GPU operation. Explicit allocation and execution args required.')
        return
    if not all([args.device_uuid,args.allocation_note,args.output]):
        parser.error('--execute-gpu requires --device-uuid, --allocation-note and --output')
    os.environ['CUDA_VISIBLE_DEVICES']=args.device_uuid
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report={'status':'running','scope':'correctness diagnostics only; no performance','allocation_note':args.allocation_note,
            'device_uuid':args.device_uuid,'int_mm':[],'quantization':[]}
    arrays={}
    started=time.monotonic()
    try:
        import numpy as np
        import torch
        from c1c2_prototype.environment import inspect_environment
        from c1c2_prototype.numerics import load_case
        from c1c2_prototype.fixtures import boundary_witness, weight_from_codes
        from c1c2_prototype import oracle
        from c1c2_prototype.spec import ROOT
        report['environment']=inspect_environment()
        report['torch_version']=torch.__version__
        report['torch_git_version']=torch.version.git_version
        report['torch_cuda_build']=torch.version.cuda
        if not torch.__version__.split('+')[0].startswith('2.11.'):
            raise RuntimeError('Probe reviewed against PyTorch 2.11; no automatic environment replacement')
        if torch.cuda.device_count()!=1:raise RuntimeError('Expected one visible GPU')
        props=torch.cuda.get_device_properties(0)
        if str(props.uuid).replace('GPU-','').lower()!=args.device_uuid.replace('GPU-','').lower():
            raise RuntimeError('GPU UUID mismatch')
        if 'H100' not in props.name:raise RuntimeError('Expected H100')
        report['gpu_name']=props.name
        # Compare BOTH physical layouts; unsupported configurations are retained.
        shapes=[(1,1,128),(2,3,256),(3,5,512),(16,8,512),(32,16,256)]
        successes={'contiguous':0,'transposed_view':0}
        for m,n,k in shapes:
            aa=((np.arange(m*k,dtype=np.int64)%255)-127).astype(np.int8).reshape(m,k)
            bb=((np.arange(k*n,dtype=np.int64)%256)-128).astype(np.int8).reshape(k,n)
            aa[0,0]=127;bb[0,0]=-128
            mp=max(32,((m+7)//8)*8);npad=((n+7)//8)*8
            ah=np.zeros((mp,k),np.int8);bh=np.zeros((k,npad),np.int8)
            ah[:m]=aa;bh[:,:n]=bb
            expected=ah.astype(np.int64)@bh.astype(np.int64)
            a=torch.tensor(ah,device='cuda')
            base=torch.tensor(bh.T.copy(),device='cuda')
            for layout in successes:
                if time.monotonic()-started>300:raise TimeoutError('Probe 300s budget exhausted')
                b=base.T.contiguous() if layout=='contiguous' else base.T
                key=f'm{m}_n{n}_k{k}_{layout}'
                item={'M':m,'N':n,'K':k,'internal_M':mp,'internal_N':npad,'layout':layout,
                      'A_stride':list(a.stride()),'B_stride':list(b.stride()),
                      'A_dtype':str(a.dtype),'B_dtype':str(b.dtype),'device':str(a.device),'operator':'aten::_int_mm'}
                report['int_mm'].append(item)
                try:
                    d=torch._int_mm(a,b)
                except RuntimeError as exc:
                    item.update(status='unsupported_configuration',reason=str(exc))
                    continue
                item.update(D_dtype=str(d.dtype),D_device=str(d.device))
                if d.dtype!=torch.int32 or d.device!=a.device:raise AssertionError('INT8 GEMM did not return CUDA INT32')
                actual=d.cpu().numpy()
                arrays[key+'_A']=ah;arrays[key+'_B']=bh;arrays[key+'_D']=actual;arrays[key+'_expected_D']=expected
                np.testing.assert_array_equal(actual,expected)
                successes[layout]+=1;item['status']='passed'
        report['validated_layouts']=[l for l,c in successes.items() if c==len(shapes)]
        if not report['validated_layouts']:raise RuntimeError('No native INT8 layout validated')
        report['selected_layout']='contiguous' if 'contiguous' in report['validated_layouts'] else 'transposed_view'
        _,saved_w,saved_x,_,_=load_case(ROOT/'tests/fixtures/h100_c2_row2.json')
        basic=boundary_witness(1,0,1,1).weight
        tie=np.zeros((1,128),np.float16);tie[0,:5]=[127,.5,1.5,-.5,-1.5]
        sub=np.zeros_like(tie);tiny=np.nextafter(np.float16(0),np.float16(1));sub[0,:3]=[tiny,-tiny,tiny*2]
        cases=[('saved_row2',saved_w,saved_x),('ties',basic,tie),('zero',basic,np.zeros_like(tie)),('subnormal',basic,sub)]
        for name,w,xh in cases:
            a_ref,s_ref=oracle.quantize_scalar(xh)
            target=oracle.evaluate('C2',w,{'X':xh})
            x=torch.tensor(xh,device='cuda').float();amax=x.abs().amax(1)
            paths={}
            for mode in ['scalar','tensor']:
                raw=amax/127 if mode=='scalar' else amax/torch.full_like(amax,127)
                scale=torch.where(amax==0,torch.ones_like(amax),raw)
                a=torch.round(x/scale[:,None]).clamp(-127,127).to(torch.int8)
                r=torch.tensor(oracle.reconstruction_scalar(w),device='cuda',dtype=torch.float64)
                y=((a.double()@r.T)*scale.double()[:,None]*torch.tensor(w.sW,device='cuda').double()[None,:]).float()
                av,sv,yv=a.cpu().numpy(),scale.cpu().numpy(),y.cpu().numpy()
                arrays[name+'_'+mode+'_A']=av;arrays[name+'_'+mode+'_sA']=sv;arrays[name+'_'+mode+'_Y']=yv
                paths[mode]={'scale_bits':sv.view(np.uint32).tolist(),'codes_match_oracle':bool(np.array_equal(av,a_ref)),
                             'scales_match_oracle':bool(np.array_equal(sv.view(np.uint32),s_ref.view(np.uint32)))}
                if mode=='tensor':
                    np.testing.assert_array_equal(av,a_ref)
                    np.testing.assert_array_equal(sv.view(np.uint32),s_ref.view(np.uint32))
            arrays[name+'_X']=xh;arrays[name+'_oracle_A']=a_ref;arrays[name+'_oracle_sA']=s_ref;arrays[name+'_oracle_Y']=target
            report['quantization'].append({'case':name,'paths':paths,'output_path':'FP64 diagnostic only, separate from INT8 GEMM probes'})
        torch.cuda.synchronize()
        report['status']='passed'
    except BaseException as exc:
        report.update(status='failed',reason=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        raise
    finally:
        report['elapsed_diagnostic_wall_seconds']=time.monotonic()-started
        if arrays:
            import numpy as np
            np.savez(args.output.with_suffix('.npz'),**arrays)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
