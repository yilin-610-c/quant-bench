import numpy as np
import pytest
import torch
from c1c2_prototype import int8_ops,oracle
from c1c2_prototype.int8_candidate import OnlineInt8,ExpandedInt8
from c1c2_prototype.int8_cases import positive_cases,lifecycle_cases,extra_witness_cases
from c1c2_prototype.worker import execute_job,stage_weight,update_inputs,output_buffer,snapshot
from c1c2_prototype.runner import fixture_job,verified_expectations
from c1c2_prototype.fixtures import boundary_witness,weight_from_codes,Fixture,group_witness
from c1c2_prototype.measurement import inventory_metric
from c1c2_prototype.spec import UnsupportedBackend


def test_new_cases_all_match_independent_oracle_without_modifying_old_fixtures():
    cases = extra_witness_cases()
    assert len(cases) == 6
    assert {'output-subnormal-tie-1', 'output-subnormal-tie-3',
            'fp16-subnormal', 'large-outer-scale'} <= {f.name for f in cases}
    assert {f.task for f in cases if f.weight.k == 384} == {'C1', 'C2'}
    for f in cases:
        verified_expectations(f)


@pytest.mark.parametrize('candidate',['int8_online','int8_expanded'])
@pytest.mark.parametrize('fixture',positive_cases(),ids=lambda f:f.name)
def test_both_strategies_against_independent_oracle(tmp_path,candidate,fixture):
    result=execute_job(fixture_job(fixture,verified_expectations(fixture),candidate,tmp_path))
    assert result['correctness']['status']=='pass'
    assert result['execution']['status']=='completed'
    assert result['diagnostics']['release_completed']
    t=result['diagnostics']['candidate_telemetry']
    assert t['last_gemm']['operator']=='aten::_int_mm'
    assert t['last_gemm']['A_dtype']==t['last_gemm']['B_dtype']=='torch.int8'
    assert t['last_gemm']['D_dtype']=='torch.int32'
    assert t['gemm_calls']==1 and t['reconstruction_calls']==1


@pytest.mark.parametrize('cls',[OnlineInt8,ExpandedInt8])
def test_reconstruction_placement_reuse_release_and_alias_accounting(cls):
    f=group_witness(True);expected=verified_expectations(f)
    candidate=cls('cpu');w=stage_weight(candidate,f.weight)
    before=snapshot(w)
    ctx=candidate.prepare(w,{})
    assert candidate.reconstruction_calls==(0 if cls is OnlineInt8 else 1)
    metric=inventory_metric(ctx,'cpu',canonical=w.arrays())
    if cls is OnlineInt8:
        assert metric['value']==8*f.weight.n
        assert metric['evidence']['canonical_alias_bytes_excluded']==sum(a.nbytes for a in [f.weight.qW,f.weight.b,f.weight.z])
    else:
        assert metric['value']==f.weight.k*8+8*f.weight.n
    buffers=None;y=output_buffer(candidate,expected[0].shape)
    for i,(inputs,target) in enumerate(zip(f.calls,expected)):
        buffers=update_inputs(candidate,buffers,inputs)
        candidate.run(ctx,f.task,buffers,y)
        np.testing.assert_array_equal(y.numpy(),target)
        assert candidate.reconstruction_calls==(i+1 if cls is OnlineInt8 else 1)
    assert snapshot(w)==before
    candidate.release(ctx);assert ctx=={}


@pytest.mark.parametrize('fixture',[boundary_witness(),boundary_witness(16,8,15,112)])
def test_widened_reconstruction_and_exact_int32_D(fixture):
    c=OnlineInt8('cpu');w=stage_weight(c,fixture.weight)
    b=int8_ops.reconstruct_weight(w.qW,w.b,w.z)
    r=oracle.reconstruction_scalar(fixture.weight)
    np.testing.assert_array_equal(b.numpy()[:,:fixture.weight.n],r.T)
    assert not b[:,fixture.weight.n:].any()
    a=int8_ops.pad_activation(torch.tensor(fixture.calls[0]['A']))
    d,trace=int8_ops.integer_gemm(a,b)
    expected=fixture.calls[0]['A'].astype(np.int64)@r.astype(np.int64).T
    np.testing.assert_array_equal(d.numpy()[:1,:1],expected)
    assert trace['D_dtype']=='torch.int32'
    assert not d[1:].any()


@pytest.mark.parametrize('candidate',['int8_online','int8_expanded'])
@pytest.mark.parametrize('fixture',lifecycle_cases(),ids=lambda f:f.name)
def test_lifecycle_sequences(tmp_path,candidate,fixture):
    result=execute_job(fixture_job(fixture,verified_expectations(fixture),candidate,tmp_path))
    assert result['execution']['status']=='completed'
    cases=result['correctness']['cases']
    assert all(c['passed'] and not c['input_mutations'] for c in cases)
    assert all(c['input_buffer_identities']==cases[0]['input_buffer_identities'] for c in cases)
    t=result['diagnostics']['candidate_telemetry']
    assert t['gemm_calls']==len(fixture.calls)
    assert t['reconstruction_calls']==(len(fixture.calls) if candidate=='int8_online' else 1)


@pytest.mark.parametrize('name',['FailingOnline','FailingExpanded'])
def test_failure_release_and_no_numerical_pass(tmp_path,name):
    f=group_witness()
    result=execute_job(fixture_job(f,verified_expectations(f),'tests.test_int8:'+name,tmp_path))
    assert result['execution']['failure_category']=='run_error'
    assert result['correctness']['status']!='pass'
    assert result['diagnostics']['release_completed']


@pytest.mark.parametrize('name',['int8_online','int8_expanded'])
def test_unsupported_bound_is_not_invalid_input(tmp_path,name):
    k=132224
    w=weight_from_codes(np.zeros((1,k),np.uint8),np.ones((1,k//128),np.uint8),np.zeros((1,k//128),np.uint8),[1])
    f=Fixture('legal-over-backend-bound','C1',w,[{'A':np.zeros((1,k),np.int8),'sA':np.ones(1,np.float32)}])
    result=execute_job(fixture_job(f,verified_expectations(f),name,tmp_path))
    assert result['execution']['failure_category']=='unsupported_backend'
    assert result['correctness']['status']=='not_measured'
    assert result['diagnostics']['release_completed']


def test_no_float_gemm_fallback_and_int32_guard(monkeypatch):
    original=torch._int_mm;calls=[]
    def observe(a,b):
        calls.append((a.dtype,b.dtype))
        return original(a,b)
    monkeypatch.setattr(torch,'_int_mm',observe)
    a=torch.zeros((32,128),dtype=torch.int8);b=torch.zeros((128,8),dtype=torch.int8)
    d,trace=int8_ops.integer_gemm(a,b)
    assert calls==[(torch.int8,torch.int8)] and d.dtype==torch.int32 and not trace['fallback']
    int8_ops.check_accumulation_bound(132096)
    with pytest.raises(UnsupportedBackend):int8_ops.check_accumulation_bound(132224)
    with pytest.raises(UnsupportedBackend):int8_ops.integer_gemm(a.float(),b)


def test_gpu_uuid_format_preserves_identity():
    from c1c2_prototype.environment import same_gpu_uuid
    bare='00000000-0000-0000-0000-000000000001'
    assert same_gpu_uuid(bare,'GPU-'+bare)
    assert same_gpu_uuid('GPU-'+bare,bare)
    assert not same_gpu_uuid(bare,'00000000-0000-0000-0000-000000000002')
    assert not same_gpu_uuid('unknown','unknown')
    assert not same_gpu_uuid(None,bare)


class FailingOnline(OnlineInt8):
    def run(self,ctx,task,inputs,y):
        super().run(ctx,task,inputs,y)
        raise RuntimeError('controlled exception after INT8 GEMM for release validation')


class FailingExpanded(ExpandedInt8):
    def run(self,ctx,task,inputs,y):
        super().run(ctx,task,inputs,y)
        raise RuntimeError('controlled exception after INT8 GEMM for release validation')
