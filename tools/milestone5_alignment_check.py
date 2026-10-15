"""Controlled diagnostic only: observe main Y BEFORE the optional D variant overwrites Y."""
import json,sys
from pathlib import Path
import numpy as np
from c1c2_prototype.triton_w4_candidate import TritonW4
from c1c2_prototype import milestone5_diagnostics,oracle
from c1c2_prototype.worker import cpu_array
from c1c2_prototype.spec import Weight
from c1c2_prototype.results import compare_output,source_hash,write_json


def observe_main(candidate,ctx,a,sa,y,output,checks,original):
    arrays={k:cpu_array(v) for k,v in ctx.items()}
    w=Weight(*(arrays[k] for k in ['qW','b','z','sW']))
    target=oracle.evaluate('C1',w,{'A':cpu_array(a),'sA':cpu_array(sa)})
    actual=cpu_array(y);check=compare_output(actual,target)
    assert check['passed'],'Main path BEFORE diagnostic D rejected'
    assert all(v.data_ptr()%16!=0 for v in list(ctx.values())+[a,sa,y])
    np.savez(output/f'normal_Y_before_D_{len(checks)}.npz',actual=actual,expected=target)
    checks.append(dict(check,observed_before_diagnostic_D=True))
    return original(candidate,ctx,a,sa,y)


def main():
    if '--execute-gpu' not in sys.argv:print('Prepared only; no GPU execution');return
    assert source_hash()=='0431ed1c2687a0a72ec82bc9f99e6a03de83b2b67c15a739dc998ff66dffafbe'
    output=Path(sys.argv[sys.argv.index('--output')+1]);output.mkdir(parents=True,exist_ok=True)
    checks=[];original=TritonW4.diagnostic_integer_dot
    TritonW4.diagnostic_integer_dot=lambda self,ctx,a,sa,y:observe_main(self,ctx,a,sa,y,output,checks,original)
    try:milestone5_diagnostics.main()
    finally:TritonW4.diagnostic_integer_dot=original
    assert len(checks)==4
    write_json(output/'normal_path_checks.json',{'status':'passed','checks':checks,'scope':'independent normal main Y before optional D overwrites Y; no timing samples','candidate_source_sha256':source_hash()})

if __name__=='__main__':main()
