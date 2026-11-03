"""Untimed kernel attribution and common CPU fallback checks."""
import json
import sys
import numpy as np
import pytest
import torch
from qkbench.harness.diagnostics import CPUFallback, classify, gpu_only, kernel_names, profile_run
from qkbench.harness.evaluate import run_case
from qkbench.harness.sandbox import Session
from qkbench.tasks.c1c2.task import C1C2Task, from_fixture
from qkbench.tasks.c1c2.fixtures import zero_witness
from tests.test_harness import solution


def test_kernel_attribution_library_custom_mixed_unknown():
    source = '@triton.jit\ndef own(): pass\ns = "__global__ void custom_cuda(float *x) {}"'
    names = kernel_names(source)
    assert names == {'own','custom_cuda'}
    def event(name,dur): return dict(cat='kernel',name=name,dur=dur)
    assert classify([event('own',8),event('cublas::gemm',2)],names)['custom_kernel'] is True
    assert classify([event('void custom_cuda(float*)',8),event('at::copy',2)],names)['custom_kernel'] is True
    assert classify([event('own',2),event('cublas::gemm',8)],names)['custom_kernel'] is False
    assert classify([event('not_own',10)],names)['custom_kernel'] is False
    assert classify([],names)['custom_kernel'] is None
    assert profile_run(lambda:None,'cpu','')['custom_kernel'] is None


@pytest.mark.parametrize('body', ['torch.ones(1)', 'np.ones(1)', 'np.sum([1,2])'])
def test_common_cpu_fallback_rejected_without_gpu(body):
    previous = sys.getprofile()
    with pytest.raises(CPUFallback):
        with gpu_only('cuda'):
            exec(body,dict(__name__='solution',torch=torch,np=np))
    assert sys.getprofile() is previous


def test_profile_one_extra_call_and_unavailable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls=[]
    class Profile:
        def __init__(self,**kw): pass
        def __enter__(self): calls.append('enter'); return self
        def __exit__(self,*a): calls.append('exit')
        def export_chrome_trace(self,path):
            (tmp_path/path).write_text(json.dumps(dict(traceEvents=[dict(cat='kernel',name='own',dur=10)])))
    monkeypatch.setattr(torch.profiler,'profile',Profile)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda *a:None)
    result = profile_run(lambda:calls.append('run'),'cuda','@triton.jit\ndef own(): pass')
    assert calls == ['enter','run','exit'] and result['custom_kernel'] is True
    def unavailable(*a): raise RuntimeError('unavailable')
    monkeypatch.setattr(torch.cuda,'synchronize',unavailable)
    assert profile_run(lambda:None,'cuda','')['custom_kernel'] is None


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA correctness required')
@pytest.mark.parametrize('body', ['out.fill_(12)', 'out.copy_(torch.full_like(out.cpu(),12).cuda())',
                                 'value=out.sum().item(); out.fill_(12)', 'import numpy as np; value=np.sum([1,2]); out.fill_(12)'])
def test_real_worker_gpu_library_and_cpu_fallback(tmp_path, body):
    with Session(solution(tmp_path,body),'cuda') as session:
        result = run_case(session,C1C2Task('c1'),from_fixture(zero_witness()))
    assert result['passed'] == (body == 'out.fill_(12)'), result
    assert result['failure_category'] == (None if result['passed'] else 'cpu_fallback')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA correctness required')
def test_cuda_profiler_distinguishes_library_and_declared_triton(tmp_path, monkeypatch):
    import triton
    import triton.language as tl
    @triton.jit
    def own_fill(out):
        tl.store(out, 12.)
    monkeypatch.chdir(tmp_path)
    out = torch.empty(1,device='cuda')
    own_fill[(1,)](out)  # Compilation is outside the diagnostic invocation.
    custom = profile_run(lambda:own_fill[(1,)](out),'cuda','@triton.jit\ndef own_fill(out): pass')
    library = profile_run(lambda:out.fill_(12),'cuda','def run(): pass')
    assert custom['custom_kernel'] is True, custom
    assert library['custom_kernel'] is False, library
