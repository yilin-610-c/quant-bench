"""PR #10 timing, cache, researcher results and import-boundary regressions."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qkbench.harness.evaluate import evaluate, run_case
from qkbench.harness.feedback import feedback
from qkbench.harness.sandbox import Session
from qkbench.tasks.base import Workload
from qkbench.tasks.c1c2.task import C1C2Task, from_fixture
from qkbench.tasks.c1c2.fixtures import zero_witness
from tests.test_harness import solution


def test_dynamic_reference_import_cannot_see_parent_package(tmp_path):
    p = solution(tmp_path, 'out.fill_(12)', prepare='__import__("importlib").import_module("qkbench.tasks.c1c2.reference")')
    with Session(p) as session:
        package = session.directory/'runtime/qkbench'
        assert not (package/'tasks').exists()
        result = run_case(session, C1C2Task('c1'), from_fixture(zero_witness()))
    assert result['failure_category'] == 'build_error'
    assert 'qkbench.tasks' in result['error']


def test_hidden_raw_results_survive_and_feedback_redacts(tmp_path):
    p = solution(tmp_path, 'raise RuntimeError("private-error-secret" + "x"*3000)')
    result = evaluate('c1', p, 'hidden', 'cpu', seed=73917, output_dir=tmp_path, measure=False)
    saved = json.loads(Path(result['result_path']).read_text())
    assert saved['seed'] == 73917 and saved['cases']
    case = saved['cases'][0]
    assert case['name'] and case['shape'] and case['tags']
    assert 'private-error-secret' in case['error'] and 'x'*3000 in case['error']
    for text in (feedback(saved), feedback(saved, 'minimal'), Path(result['result_path']).with_name('feedback.txt').read_text()):
        for detail in ('73917', case['name'], str(case['shape']), 'private-error-secret'):
            assert detail not in text
        assert 'runtime_error' in text


def test_workload_cache_hit_and_invalidation(tmp_path, monkeypatch):
    from qkbench.tasks.c1c2 import performance
    task = C1C2Task('c2'); workload = Workload(2,3,128)
    first = task.workload_case(workload, 321, 8, cache_dir=tmp_path)
    assert not first.performance['cache_hit']
    assert len(first.exact_expected) == 4 and 7 in first.exact_expected
    build = performance.build_answers
    calls = []
    def counted(*args):
        calls.append(args)
        return build(*args)
    monkeypatch.setattr(performance, 'build_answers', counted)
    second = task.workload_case(workload, 321, 8, cache_dir=tmp_path)
    assert second.performance['cache_hit'] and not calls
    for i in first.exact_expected:
        np.testing.assert_array_equal(first.exact_expected[i], second.exact_expected[i])
    original_hash = performance.source_hash
    monkeypatch.setattr(performance, 'source_hash', lambda path: original_hash(path) + ('changed' if Path(path).name == 'reference.py' else ''))
    changed = task.workload_case(workload, 321, 8, cache_dir=tmp_path)
    assert not changed.performance['cache_hit'] and len(calls) == 1
    assert changed.performance['reference_source_hash'] != first.performance['reference_source_hash']
    assert task.workload_case(workload, 322, 8, cache_dir=tmp_path).performance['cache_key'] != changed.performance['cache_key']
    assert task.workload_case(Workload(1,3,128), 321, 8, cache_dir=tmp_path).performance['cache_key'] != changed.performance['cache_key']
    assert C1C2Task('c1').workload_case(workload, 321, 8, cache_dir=tmp_path).performance['cache_key'] != changed.performance['cache_key']


@pytest.mark.parametrize('delta,index,passed', [(3,2,True), (5,2,False), (3,3,False)])
def test_batch_fast_screen_and_exact_samples(tmp_path, delta, index, passed):
    case = from_fixture(zero_witness())
    case.inputs = [{k:v.copy() for k,v in case.inputs[0].items()} for _ in range(4)]
    case.expected *= 4
    case.performance = {'fast_max_ulps': 4}
    case.exact_expected = {3:case.expected[3]}
    p = solution(tmp_path, f'out.fill_(12); out.view(torch.int32).add_({delta} if ctx[0]=={index} else 0); ctx[0]+=1', prepare='return [0]')
    with Session(p) as session:
        result = run_case(session, C1C2Task('c1'), case, measure=True, warmup=0)
    assert result['passed'] == passed
    assert len(result['checks']) == 4
    assert len(result['samples']) == 3
    assert result['calibration_empty_call_us'] is None
    assert result['checks'][3]['exact_check']['passed'] == (index != 3)


def test_batch_loop_defers_hashes_and_io(tmp_path, monkeypatch):
    from qkbench.harness import worker
    monkeypatch.chdir(tmp_path)
    events = []
    original = worker.snapshot
    monkeypatch.setattr(worker, 'snapshot', lambda arrays: (events.append('hash'), original(arrays))[1])
    monkeypatch.setattr(worker, 'gpu_snapshot', lambda *a, **kw: (events.append('gpu'), {'status':'mock'})[1])
    monkeypatch.setattr(worker, 'profile_run', lambda *a: (events.append('profile'), {'custom_kernel': None})[1])
    w = worker.Worker('cpu')
    w.weights = {'w':torch.ones(1)}; w.weight_before = original(w.weights)
    w.static = {'output_shape':[1,1], 'output_dtype':'float32'}; w.ctx = None
    w.module = SimpleNamespace(run=lambda ctx, inputs, out: (events.append('run'), out.fill_(12)))
    np.savez('batch.npz', **{f'{i}/A':np.ones((1,1),np.float32) for i in range(8)})
    response = w.batch({'keys':['A'],'count':8,'warmup':1})
    assert response['ok']
    assert response['memory']['prepared_extra_bytes'] is None
    assert response['memory']['run_extra_peak_bytes'] is None
    assert response['gpu_state'] == {'before': {'status':'mock'}, 'after': {'status':'mock'}}
    assert events.count('gpu') == 2
    positions = [i for i, event in enumerate(events) if event == 'run']
    assert positions == list(range(positions[0], positions[0]+8))
    assert events.count('profile') == 1 and events.index('profile') > positions[-1]
    assert response['diagnostic']['custom_kernel'] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('mode', ['escape', 'late_change', 'joined'])
def test_cuda_stream_escape_and_joined_stream(tmp_path, mode):
    case = from_fixture(zero_witness())
    case.inputs = [{k:v.copy() for k,v in case.inputs[0].items()} for _ in range(7)]
    case.expected *= 7
    body = ('out.fill_(12)\n    ' if mode == 'late_change' else '')
    body += 'with torch.cuda.stream(ctx):\n        torch.cuda._sleep(10000000)\n        out.fill_(' + ('13' if mode == 'late_change' else '12') + ')'
    if mode == 'joined':
        body += '\n    torch.cuda.current_stream().wait_stream(ctx)'
    with Session(solution(tmp_path, body, prepare='return torch.cuda.Stream()'), 'cuda') as session:
        result = run_case(session, C1C2Task('c1'), case, measure=True, warmup=1)
    assert result['passed'] == (mode == 'joined'), result
    assert result['failure_category'] == (None if mode == 'joined' else 'stream_escape')
    assert result['calibration_empty_call_us'] is not None
    assert len(result['samples']) == 5


@pytest.mark.parametrize('which', ['input', 'weight'])
def test_batch_detects_mutation_after_timing(tmp_path, which):
    case = from_fixture(zero_witness())
    case.inputs = [{k:v.copy() for k,v in case.inputs[0].items()} for _ in range(4)]
    case.expected *= 4
    mutate = 'inputs["A"].zero_()' if which == 'input' else 'ctx["qW"].zero_()'
    p = solution(tmp_path, f'out.fill_(12); {mutate}', prepare='return weights')
    with Session(p) as session:
        result = run_case(session, C1C2Task('c1'), case, measure=True, warmup=0)
    assert not result['passed'] and result['failure_category'] == 'input_mutation'
    assert len(result['checks']) == 4
