"""A8 boundary coverage without changing existing fixtures or the oracle."""
import json
import re
import numpy as np
import pytest
import torch
from qkbench.harness.evaluate import evaluate
from qkbench.tasks.c1c2 import oracle, reference
from qkbench.tasks.c1c2.expectations import verified_expectations
from qkbench.tasks.c1c2.fixtures import a8_tie_stress
from qkbench.tasks.c1c2.spec import ROOT
from qkbench.tasks.c1c2.task import C1C2Task


@pytest.mark.parametrize('split', ['dev','hidden'])
def test_stress_case_shape_boundary_density_and_reproducibility(split):
    fixture = a8_tie_stress(split, 123)
    x = fixture.calls[0]['X']
    a, scale = reference.quantize(x)
    quotient = np.abs(x.astype(np.float32)/scale[:,None])
    near = np.abs(quotient-63.5) <= np.spacing(np.float32(63.5))
    assert x.shape == (64,4096) and fixture.weight.n == 64
    assert np.all(near.sum(axis=1) == 4095)
    assert set(np.abs(a[near]).tolist()) == {63,64}
    again = a8_tie_stress(split,123)
    np.testing.assert_array_equal(x, again.calls[0]['X'])
    np.testing.assert_array_equal(fixture.weight.qW, again.weight.qW)
    assert not np.array_equal(x, a8_tie_stress(split,124).calls[0]['X'])
    cases = C1C2Task('c2').cases(split,123)
    stress = [c for c in cases if c.name.startswith('a8-tie-stress')]
    assert len(stress) == 1 and {'dynamic_a8','a8_tie'} <= set(stress[0].tags)
    assert stress[0].static_spec['output_shape'] == [64,64]
    assert len(cases) == (25 if split=='dev' else 8)


def test_stress_reference_uses_independent_full_k_samples(monkeypatch):
    original = oracle.evaluate
    seen=[]
    def check(task, weights, inputs):
        seen.append((inputs['X'].shape,weights.n,weights.k))
        return original(task,weights,inputs)
    monkeypatch.setattr(oracle,'evaluate',check)
    fixture=a8_tie_stress('dev',0)
    expected=verified_expectations(fixture,sample_oracle=True)
    assert seen==[((2,4096),4,4096)]
    np.testing.assert_array_equal(expected[0],reference.evaluate('C2',fixture.weight,fixture.calls[0]))
    monkeypatch.setattr(oracle,'evaluate',lambda *args:np.zeros((2,4),np.float32))
    with pytest.raises(AssertionError): verified_expectations(fixture,sample_oracle=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('mutation', ['quotient','all_divisions'])
def test_ordinary_division_mutant_rejected_by_new_dev_case(tmp_path, mutation):
    baselines=ROOT/'src/qkbench/baselines/c1c2'
    kernels=(baselines/'triton_w4_tuned_kernel.py').read_text()
    if mutation=='quotient':
        assert 'tl.div_rn(x, scale)' in kernels
        kernels=kernels.replace('tl.div_rn(x, scale)','(x / scale)')
    else:
        kernels,count=re.subn(r'tl\.div_rn\((\w+), ([\w.]+)\)',r'(\1 / \2)',kernels)
        assert count==5
    wrapper=(baselines/'triton_w4_tuned.py').read_text()
    wrapper=re.sub(r'^from qkbench.baselines.c1c2.triton_w4_tuned_kernel import .*\n','',wrapper,flags=re.MULTILINE)
    candidate=tmp_path/'mutant.py'
    candidate.write_text(kernels+'\n'+wrapper)
    result=evaluate('c2',candidate,'dev','cuda',seed=0,measure=False,include_baselines=True,output_dir=tmp_path/'results')
    stress=next(c for c in result['cases'] if c['name']=='a8-tie-stress-dev')
    assert stress['failure_category']=='numerical_mismatch', stress
    assert not result['summary']['passed']
    assert all(c['failure_category'] in (None,'numerical_mismatch') for c in result['cases'])
    print(json.dumps({'mutation':mutation,'stress':stress['failure_category'],
                      'max_ulps':stress['checks'][0]['max_ulps'],'result':result['result_path']}))
