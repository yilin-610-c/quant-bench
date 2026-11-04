"""T03: canonical bounds, measurement eligibility, and exact GPU arithmetic."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from qkbench.tasks.base import Workload
from qkbench.tasks.c1c2.task import C1C2Task
from qkbench.tasks.c1c2.fixtures import random_pair, diagnostic_fixtures
from qkbench.tasks.c1c2 import reference
from qkbench.harness.evaluate import evaluate
from qkbench.harness.memory import allocated, extra_allocated, run_peak
from qkbench.harness.feedback import feedback
from tests.test_harness import BASELINES, solution

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('task_id', ['c1', 'c2'])
@pytest.mark.parametrize('shape', [(1,4096,4096), (16,33,384), (256,4096,4096)])
def test_sol_canonical_bytes_and_bottlenecks(task_id, shape):
    m,n,k = shape
    case = random_pair((m, min(n,33), k), 7)[0 if task_id == 'c1' else 1]
    if n <= 33:
        expected = sum(a.nbytes for a in case.weight.arrays().values())
        expected += sum(a.nbytes for a in case.calls[0].values()) + 4*m*n
    else:
        expected = n*k//2 + 2*n*(k//128) + 4*n + 4*m*n + (m*k+4*m if task_id == 'c1' else 2*m*k)
    task = C1C2Task(task_id)
    for bandwidth, ops in [(3.35e12,1.979e15), (1e15,1e9)]:
        result = task.sol(Workload(*shape), dict(bandwidth_bytes_s=bandwidth,dense_int8_ops_s=ops))
        assert result['bytes'] == expected
        assert result['flops'] == 2*m*n*k
        assert result['lower_bound_us'] == pytest.approx(max(expected/bandwidth, 2*m*n*k/ops)*1e6)
    assert task.sol(Workload(*shape), None)['lower_bound_us'] is None


def test_sol_rejects_invalid_dimensions_and_ceiling():
    with pytest.raises(ValueError): C1C2Task('c1').sol(Workload(1,1,129), None)
    with pytest.raises(ValueError): C1C2Task('c2').sol(Workload(1,1,128), dict(bandwidth_bytes_s=0,dense_int8_ops_s=1))


@GPU
def test_fused_quantizer_exact_codes_and_scales():
    import triton
    from qkbench.baselines.c1c2.triton_w4_tuned_kernel import quantize
    cases = [f for f in diagnostic_fixtures() if f.task == 'C2'] + [random_pair((17,33,768),123)[1]]
    for case in cases:
        for values in case.calls:
            x = torch.tensor(values['X'], device='cuda')
            a = torch.empty_like(x, dtype=torch.int8)
            s = torch.empty(x.shape[0], device='cuda')
            quantize[(x.shape[0],)](x,a,s,x.shape[1],triton.next_power_of_2(x.shape[1]),enable_fp_fusion=False)
            ae,se = reference.quantize(values['X'])
            np.testing.assert_array_equal(a.cpu().numpy(),ae)
            np.testing.assert_array_equal(s.cpu().numpy(),se)


@GPU
@pytest.mark.parametrize('split', [1,4,8])
def test_split_k_integer_dot_and_tail(split):
    import triton
    from qkbench.baselines.c1c2.triton_w4_tuned_kernel import dot
    f = random_pair((17,33,768),132)[0]
    w = {k:torch.tensor(v,device='cuda') for k,v in f.weight.arrays().items()}
    a = torch.tensor(f.calls[0]['A'],device='cuda')
    p = torch.empty((split,17,33),device='cuda',dtype=torch.int32)
    dot[(2,3,split)](w['qW'],w['b'],w['z'],a,p,17,33,768,16,16,split,num_warps=2,enable_fp_fusion=False)
    expected = f.calls[0]['A'].astype(np.int64) @ reference.reconstruct(f.weight).astype(np.int64).T
    np.testing.assert_array_equal(p.sum(0).cpu().numpy(),expected)


@GPU
def test_memory_excludes_borrowed_storage_and_records_peak():
    w = torch.empty(1024,device='cuda')
    baseline = allocated('cuda')
    alias = w.view(-1)
    assert extra_allocated('cuda',baseline) == 0
    own = torch.empty(2048,device='cuda')
    assert extra_allocated('cuda',baseline) == own.numel()*own.element_size()
    start = allocated('cuda')
    assert run_peak(lambda: torch.empty(4096,device='cuda'), 'cuda', start) == 4096*4
    assert alias.data_ptr() == w.data_ptr()
    assert allocated('cpu') is None and run_peak(lambda: None,'cpu',None) is None


@GPU
@pytest.mark.parametrize('body,category', [('out.zero_()',None), ('out.fill_(float("inf"))','nonfinite'),
                                         ('out.zero_(); inputs["A"].zero_()','input_mutation')])
def test_perf_reference_never_claims_correctness(tmp_path, body, category):
    result = evaluate('c1',solution(tmp_path,body), device='cuda', workloads=[Workload(2,3,128)],
                      samples=2,warmup=0,perf_reference_only=True,output_dir=tmp_path/'results')
    assert result['summary']['passed'] is None and result['summary']['passed_cases'] is None
    record = result['workloads'][0]
    assert record['passed'] is None and not record['score_eligible'] and record['sol_ratio'] is None
    assert record['failure_category'] == category
    assert result['summary']['execution_passed'] == (category is None)
    assert 'perf_reference_only' in feedback(result)
    assert json.loads(Path(result['result_path']).read_text())['summary'] == result['summary']


@GPU
@pytest.mark.parametrize('task_id', ['c1','c2'])
@pytest.mark.parametrize('split', ['dev','hidden'])
def test_tuned_full_contract(tmp_path, task_id, split):
    result = evaluate(task_id,BASELINES/'triton_w4_tuned.py',split,seed=741,measure=False,include_baselines=True,output_dir=tmp_path)
    assert result['summary']['passed'], result['summary']


@GPU
@pytest.mark.parametrize('task_id', ['c1','c2'])
@pytest.mark.parametrize('bn', [1,8])
@pytest.mark.parametrize('k', [384,4096])
def test_fused_gemv_tails_and_quantization(task_id, bn, k):
    import triton
    from qkbench.baselines.c1c2.triton_w4_tuned_kernel import gemv
    f = random_pair((1,33,k),151)[0 if task_id == 'c1' else 1]
    w = {key:torch.tensor(value,device='cuda') for key,value in f.weight.arrays().items()}
    values = {key:torch.tensor(value,device='cuda') for key,value in f.calls[0].items()}
    y = torch.empty((1,33),device='cuda')
    gemv[(triton.cdiv(33,bn),)](w['qW'],w['b'],w['z'],w['sW'],values.get('X',y),
        values.get('A',y),values.get('sA',y),y,33,k,task_id == 'c2',triton.next_power_of_2(k),
        bn,num_warps=4,enable_fp_fusion=False)
    expected = reference.evaluate(task_id.upper(),f.weight,f.calls[0])
    np.testing.assert_array_max_ulp(y.cpu().numpy(),expected,maxulp=2)
