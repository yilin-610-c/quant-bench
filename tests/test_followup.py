import copy
import json
from pathlib import Path
import numpy as np
import pytest
from c1c2_prototype.summary import paired_outputs, gpu_validation
from c1c2_prototype.numerics import characterize
from c1c2_prototype.results import new_record
from c1c2_prototype.runner import fixture_job, verified_expectations
from c1c2_prototype.fixtures import zero_witness
from c1c2_prototype.spec import ROOT, CONTRACT, POLICY, MEASUREMENT_PROFILE, digest_json
from c1c2_prototype.environment import inspect_environment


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


def fake_record(tmp_path):
    f=zero_witness()
    r=new_record(fixture_job(f,verified_expectations(f),'torch',tmp_path,device='cuda'))
    r['execution']['status']='completed'
    r['correctness'].update(status='pass',cases_completed=1,cases_passed=1)
    r['diagnostics']['release_completed']=True
    r['environment']['observed_gpu']={'name':'NVIDIA H100','uuid':'test-device-identity'}
    return r


@pytest.mark.parametrize('fault',['release','execution','device','incomplete','missing_uuid','case_count'])
def test_gpu_summary_requires_complete_execution_and_observed_device(tmp_path,fault):
    r=fake_record(tmp_path)
    assert gpu_validation([r],device='cuda',complete=True)['H100_validated']
    complete=True
    if fault=='release':r['diagnostics']['release_completed']=False
    elif fault=='execution':r['execution']['status']='failed'
    elif fault=='device':r['environment']['observed_gpu']=None
    elif fault=='missing_uuid':r['environment']['observed_gpu']['uuid']='unknown'
    elif fault=='case_count':r['correctness']['cases_completed']=0
    else:complete=False
    assert not gpu_validation([r],device='cuda',complete=complete)['GPU_validated']
    assert not gpu_validation([r],device='cpu',complete=True)['GPU_validated']


def test_unmeasured_metrics_do_not_claim_gpu_was_not_executed(tmp_path):
    record=fake_record(tmp_path)
    assert all(m['status']=='not_measured' and m['value'] is None for m in record['metrics'].values())
    assert all('GPU not executed' not in m['reason'] for m in record['metrics'].values())


def test_contract_and_config_migration():
    migration=json.loads((ROOT/'provenance/migration.json').read_text())
    assert CONTRACT.is_file()
    assert migration['policy_hashes']['POLICY']==digest_json(POLICY)
    assert migration['policy_hashes']['MEASUREMENT_PROFILE']==digest_json(MEASUREMENT_PROFILE)
    expected=json.loads((ROOT/'configs/exploratory_policy.json').read_text())
    assert POLICY==expected and POLICY['max_output_ulps']==2


def test_readonly_import_provenance():
    info=inspect_environment()
    assert info['packages']['numpy']['origin']
    assert isinstance(info['inherits_system_site_packages'],bool)
    assert 'no CUDA operations' in info['scope']
