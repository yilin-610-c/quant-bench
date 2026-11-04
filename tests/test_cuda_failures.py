"""Asynchronous device faults and OOM diagnostics, without CUDA execution."""
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from qkbench.harness import failures, gpu_state, worker
from qkbench.harness.evaluate import evaluate, run_case
from qkbench.harness.failures import exception_record, exception_source, failure_source
from qkbench.agent.evaluator import envelope
from qkbench.agent.model import ModelReply
from qkbench.agent.runner import run
from qkbench.tasks.c1c2.task import C1C2Task, from_fixture
from qkbench.tasks.c1c2.fixtures import zero_witness
from tests.test_agent import CODE, CONFIG
from tests.test_gpu_state import xml


MESSAGES = ('an illegal memory access was encountered', 'misaligned address',
            'illegal instruction', 'device-side assert triggered', 'unspecified launch failure')


def worker_failure(monkeypatch, action, exc):
    def fail(request):
        raise exc  # Simulate a delayed error reported at synchronization.
    output = io.StringIO()
    with monkeypatch.context() as patch:
        patch.setattr(worker, 'Worker', lambda device: SimpleNamespace(**{action: fail}))
        patch.setattr(worker.sys, 'argv', ['worker', 'cuda:1'])
        patch.setattr(worker.sys, 'stdin', io.StringIO(json.dumps({'action': action})+'\n'))
        patch.setattr(worker.sys, 'stdout', output)
        worker.main()
    return json.loads(output.getvalue())


@pytest.mark.parametrize('message', MESSAGES)
@pytest.mark.parametrize('action', ['prepare', 'run', 'batch', 'release'])
def test_async_worker_errors_are_candidate_runtime_errors(monkeypatch, message, action):
    monkeypatch.setattr(failures, 'gpu_snapshot', lambda *a, **kw: pytest.fail('Only OOM needs a snapshot'))
    exc = RuntimeError('CUDA error: '+message)
    result = worker_failure(monkeypatch, action, exc)
    assert exception_source(exc) == 'candidate'
    assert failure_source('runtime_error', str(exc)) == 'candidate'
    assert result['failure_category'] == 'runtime_error' and result['failure_source'] == 'candidate'
    assert result['error'].startswith('Asynchronous CUDA error, attributed to the candidate.\n')
    assert message in result['error'] and 'solution.py' not in result['error']


@pytest.mark.parametrize('others', [0, 2])
def test_oom_records_gpu_process_snapshot(monkeypatch, others):
    monkeypatch.setattr(gpu_state.torch.cuda, 'get_device_properties', lambda device: SimpleNamespace(uuid='selected'))
    pids = [os.getpid(), os.getppid(), *range(900001, 900001+others)]
    processes = ''.join(f'<process_info><pid>{pid}</pid><type>C</type></process_info>' for pid in pids)
    commands = []
    def query(command, **kwargs):
        commands.append(command)
        return xml(processes=processes)
    monkeypatch.setattr(gpu_state.subprocess, 'check_output', query)
    result = worker_failure(monkeypatch, 'run', RuntimeError('CUDA out of memory'))
    state = result['gpu_state']['on_failure']
    assert result['failure_source'] == 'unknown'
    assert state['status'] == 'ok' and state['other_compute_processes'] == others
    assert state['timestamp'] and state['pstate'] == 'P0'
    assert commands == [['nvidia-smi', '-q', '-x', '-i', 'GPU-selected']]
    assert 'GPU-selected' not in json.dumps(result)


def test_oom_snapshot_unavailable_does_not_mask_error(monkeypatch):
    monkeypatch.setattr(gpu_state.torch.cuda, 'get_device_properties', lambda device: SimpleNamespace(uuid='secret'))
    def missing(*args, **kwargs):
        raise FileNotFoundError('nvidia-smi missing')
    monkeypatch.setattr(gpu_state.subprocess, 'check_output', missing)
    record = exception_record(RuntimeError('CUDA out of memory'), device='cuda')
    state = record['gpu_state']['on_failure']
    assert record['failure_source'] == 'unknown' and 'CUDA out of memory' in record['error']
    assert state['status'] == 'unavailable' and state['other_compute_processes'] is None and state['reason']
    assert 'secret' not in json.dumps(record)


@pytest.mark.parametrize('phase', ['prepare', 'run', 'batch', 'release', 'parent'])
def test_oom_snapshot_survives_parent_record(monkeypatch, phase):
    snapshot = dict(status='ok', other_compute_processes=2)
    observations = []
    def observe(device, exclude_pids=()):
        observations.append((device, exclude_pids))
        return snapshot
    monkeypatch.setattr(failures, 'gpu_snapshot', observe)
    case = from_fixture(zero_witness())
    response = dict(ok=False, **exception_record(RuntimeError('CUDA out of memory'), 'runtime_error', device='cuda:1'))
    observations.clear()
    class Session:
        device = 'cuda:1'
        process = SimpleNamespace(pid=1234)
        def prepare(self, *a):
            if phase == 'parent': raise RuntimeError('CUDA out of memory')
            return response if phase == 'prepare' else dict(ok=True, timing={}, mutations=[], flush_bytes=0, device_warmup_ms=0)
        def call(self, *a):
            return (response, None) if phase == 'run' else (dict(ok=True, input_identities={}, mutations=[], timing={}), case.expected[0])
        def batch(self, *a): return response, []
        def release(self):
            assert phase == 'release', 'Do not release after OOM'
            return response
    result = run_case(Session(), C1C2Task('c1'), case, measure=phase == 'batch')
    assert not result['passed'] and result['failure_source'] == 'unknown'
    assert result['gpu_state']['on_failure'] == snapshot
    assert observations == ([('cuda:1', (1234,))] if phase == 'parent' else [])


@pytest.mark.parametrize('message', MESSAGES)
def test_async_fault_ends_evaluation_but_agent_continues(monkeypatch, tmp_path, message):
    import importlib
    harness = importlib.import_module('qkbench.harness.evaluate')
    events = []
    fault = dict(ok=False, **exception_record(RuntimeError('CUDA error: '+message)))
    class Session:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): events.append('exit')
        def prepare(self, *a):
            events.append('prepare')
            return dict(ok=True, timing={}, mutations=[], flush_bytes=0, device_warmup_ms=0)
        def call(self, *a): return fault, None
        def release(self): pytest.fail('Do not reuse a poisoned CUDA context')
    monkeypatch.setattr(harness, 'Session', Session)
    case = from_fixture(zero_witness())
    task = SimpleNamespace(task_id='c1', cases=lambda *a: [case, case])
    candidate = tmp_path/'candidate.py'; candidate.write_text('')
    result = evaluate(task, candidate, device='cpu', measure=False, output_dir=tmp_path/'eval')
    assert events == ['prepare', 'exit'] and len(result['cases']) == 1
    assert result['failure_source'] == 'candidate'
    assert result['summary']['failure_counts'] == {'runtime_error': 1}
    saved = json.loads(Path(result['result_path']).read_text())
    assert saved['cases'][0]['error'].startswith(failures.ASYNC_CUDA_NOTE)
    verdict = envelope(result, 'standard')
    histories = []
    def model(history, *a):
        histories.append(list(history))
        return ModelReply(CODE, dict(prompt_tokens=1, completion_tokens=1))
    _, summary = run(model, lambda d: lambda *a: verdict, CONFIG, output=tmp_path/'agent', rounds=2)
    assert len(histories) == 2 and failures.ASYNC_CUDA_NOTE in histories[1][-1]['content']
    assert summary['valid_for_analysis'] and summary['failure_categories'] == ['runtime_error']*2


def test_unknown_cuda_error_and_oom_precedence():
    assert exception_source(RuntimeError('CUDA error: unrecognized')) == 'unknown'
    assert exception_source(RuntimeError('harness failure')) == 'infrastructure'
    assert exception_source(RuntimeError('CUDA out of memory; unspecified launch failure')) == 'unknown'
