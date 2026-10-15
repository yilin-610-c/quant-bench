"""Controlled integer/alignment evidence, not the general submission ABI or timing path."""
import argparse,json
from pathlib import Path
import numpy as np
from .fixtures import random_pair,boundary_witness,save_fixture
from . import oracle
from .results import write_json,compare_output,add_artifact
from .study_worker import initialize_backend
from .triton_w4_candidate import TritonW4
from .spec import Weight
from .worker import snapshot,cpu_array


def main():
    p=argparse.ArgumentParser();p.add_argument('--execute-gpu',action='store_true');p.add_argument('--device-uuid');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.execute_gpu:print('Prepared only; no GPU operation');return
    if not a.device_uuid or not a.output:p.error('Explicit allocated UUID/output required; use budget supervisor')
    import torch
    a.output.mkdir(parents=True,exist_ok=True)
    observed=initialize_backend('cuda',a.device_uuid);results=[]
    cases=[random_pair((2,3,256),0)[0],random_pair((17,33,384),0)[0],boundary_witness(),boundary_witness(16,8,15,112)]
    def offset(value):
        source=torch.as_tensor(value,device='cuda');base=torch.empty(source.numel()+1,dtype=source.dtype,device='cuda')
        result=base[1:].reshape(source.shape);result.copy_(source)
        assert result.is_contiguous() and result.data_ptr()%16!=0
        return result
    for i,f in enumerate(cases):
        directory=a.output/str(i);directory.mkdir();target=oracle.evaluate(f.task,f.weight,f.calls[0]);save_fixture(directory/'fixture.npz',f,[target])
        w=Weight(*(offset(v) for v in f.weight.arrays().values()));inputs={k:offset(v) for k,v in f.calls[0].items()}
        y=offset(np.zeros(target.shape,np.float32));before=snapshot(w,inputs);c=TritonW4();ctx=None
        try:
            ctx=c.prepare(w,{'M':target.shape[0],'N':target.shape[1],'K':f.weight.k,'G':128})
            c.run(ctx,'C1',inputs,y)
            d=c.diagnostic_integer_dot(ctx,inputs['A'],inputs['sA'],y);torch.cuda.synchronize()
            independent=f.calls[0]['A'].astype(object)@oracle.reconstruction_scalar(f.weight).astype(object).T
            actual=cpu_array(d);np.testing.assert_array_equal(actual,independent)
            assert compare_output(cpu_array(y),target)['passed'] and snapshot(w,inputs)==before
            np.savez(directory/'actual.npz',D=actual,Y=cpu_array(y),expected_D=np.asarray(independent,np.int64))
            paths=c.save_artifacts(directory)
            results.append({'case':f.name,'D_elements':actual.size,'D_dtype':str(d.dtype),
                'all_external_pointers_non16_aligned':True,'telemetry':c.diagnostics(),
                'compiled_files':[p.name for p in paths]})
        finally:c.release(ctx);torch.cuda.synchronize()
    write_json(a.output/'diagnostics.json',{'status':'passed','observed_gpu':observed,'cases':results,
              'scope':'optional debug D, full oracle small cases, no performance instrumentation'})

if __name__=='__main__':main()
