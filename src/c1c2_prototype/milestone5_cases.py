"""Additional exploratory witnesses, never changes to existing fixtures."""
import numpy as np
from .fixtures import Fixture,diagnostic_fixtures,random_pair,weight_from_codes,a8_witness
from .milestone3_cases import lifecycle_cases
from .triton_w4_candidate import TritonW4


def correctness_cases():
    cases=diagnostic_fixtures()+list(random_pair((32,16,256),0))+list(random_pair((17,33,384),0))
    q=np.full((1,128),8,np.uint8);q[0,0]=9
    for a in [1,3]:
        w=weight_from_codes(q,np.ones((1,1),np.uint8),np.full((1,1),8,np.uint8),np.array([2.**-30],np.float32))
        codes=np.zeros((1,128),np.int8);codes[0,0]=a
        cases.append(Fixture(f'm5-output-subnormal-tie-{a}','C1',w,[{'A':codes,'sA':np.array([2.**-120],np.float32)}]))
    f=a8_witness();f.name='m5-fp16-subnormal';f.calls[0]['X'][:]=0;f.calls[0]['X'][0,1]=np.float16(2.**-24);f.hardcoded=None;cases.append(f)
    f=a8_witness();f.name='m5-large-outer-scale';f.weight.sW[:]=np.float32(2.**120);f.hardcoded=None;cases.append(f)
    return sorted(cases+lifecycle_cases(),key=lambda f:f.task)


class FailingTriton(TritonW4):
    def run(self,ctx,task,inputs,y):
        super().run(ctx,task,inputs,y)
        raise RuntimeError('controlled exception after compressed GPU run')
