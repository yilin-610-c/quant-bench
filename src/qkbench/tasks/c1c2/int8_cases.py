"""INT8 correctness and lifecycle cases, separate from diagnostic workloads."""
import numpy as np
from .fixtures import Fixture,group_witness,a8_witness,diagnostic_fixtures,random_pair,weight_from_codes


def positive_cases():
    return diagnostic_fixtures()+list(random_pair((32,16,256),0))


def extra_witness_cases():
    """Boundary witnesses kept separate from the diagnostic workloads."""
    cases = list(random_pair((17, 33, 384), 0))
    q = np.full((1, 128), 8, np.uint8)
    q[0, 0] = 9
    for a in [1, 3]:
        w = weight_from_codes(q, np.ones((1, 1), np.uint8),
                              np.full((1, 1), 8, np.uint8), np.array([2.**-30], np.float32))
        codes = np.zeros((1, 128), np.int8)
        codes[0, 0] = a
        cases.append(Fixture(f'output-subnormal-tie-{a}', 'C1', w,
                             [{'A': codes, 'sA': np.array([2.**-120], np.float32)}]))
    f = a8_witness()
    f.name = 'fp16-subnormal'
    f.calls[0]['X'][:] = 0
    f.calls[0]['X'][0, 1] = np.float16(2.**-24)
    f.hardcoded = None
    cases.append(f)
    f = a8_witness()
    f.name = 'large-outer-scale'
    f.weight.sW[:] = np.float32(2.**120)
    f.hardcoded = None
    cases.append(f)
    return sorted(cases, key=lambda f: f.task)


def lifecycle_cases():
    first=group_witness(True);first.name='m3-C1-same-buffer'
    f=a8_witness();x=f.calls[0]['X'].copy();x[0,1]=1.75
    second=Fixture('m3-C2-same-buffer','C2',f.weight,[f.calls[0],{'X':x},f.calls[0]],
                   hardcoded=[np.array([[1]],np.float32),np.array([[2]],np.float32),np.array([[1]],np.float32)])
    changed=group_witness(True);changed.name='m3-changed-W-fresh-prepare'
    changed.weight.sW*=np.float32(2)
    changed.hardcoded=[v*np.float32(2) for v in changed.hardcoded]
    return [first,second,changed]
