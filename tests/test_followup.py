import json
import numpy as np
from qkbench.tasks.c1c2.summary import paired_outputs
from qkbench.tasks.c1c2.numerics import characterize
from qkbench.tasks.c1c2.spec import ROOT, CONTRACT, POLICY, MEASUREMENT_PROFILE


def test_paired_outputs_can_each_pass_without_bitwise_equality():
    target=np.array([[1]], np.float32)
    left=np.array([[0x3f7ffffe]],np.uint32).view(np.float32)
    right=np.array([[0x3f800002]],np.uint32).view(np.float32)
    pair=paired_outputs(left,right,target)
    assert pair['both_pass'] and not pair['bitwise_equal']
    assert pair['pair_max_ulps']==4  # two separate 2-ULP budgets; no new pair gate
    assert not pair['pair_difference_is_acceptance_gate']
    right=np.array([[0x3f800003]],np.uint32).view(np.float32)
    assert not paired_outputs(left,right,target)['both_pass']


def test_saved_gpu_case_and_reciprocal_signature():
    report=characterize(ROOT/'tests/fixtures/h100_c2_row2.json')
    assert report['gate']['passed'] and report['gate']['max_ulps']==2
    assert len(report['differences'])==6
    assert report['scale_reference_bits']=='0x3d50e1c4'
    assert report['scale_reciprocal_bits']=='0x3d50e1c3'
    assert report['codes_unchanged']
    assert report['reciprocal_prediction_matches_all_8_observed_outputs']

def test_contract_and_configs():
    assert CONTRACT.is_file()
    expected=json.loads((ROOT/'configs/exploratory_policy.json').read_text())
    assert POLICY==expected and POLICY['max_output_ulps']==2
    assert MEASUREMENT_PROFILE==json.loads((ROOT/'configs/measurement_profile.json').read_text())
