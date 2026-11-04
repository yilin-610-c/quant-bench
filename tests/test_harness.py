import sys
import os
import json
from pathlib import Path
import numpy as np
import pytest
from qkbench.harness.check import compare_output
from qkbench.harness.evaluate import evaluate, run_case
from qkbench.harness.feedback import feedback
from qkbench.harness.sandbox import Session, clean_environment
from qkbench.harness.timing import score_timing, summarize
from qkbench.tasks.base import Workload
from qkbench.tasks.c1c2.task import C1C2Task, from_fixture
from qkbench.tasks.c1c2.fixtures import zero_witness, group_witness, a8_witness, boundary_witness
from qkbench.tasks.c1c2.expectations import verified_expectations
from qkbench.tasks.c1c2.spec import ROOT

BASELINES = ROOT/'src/qkbench/baselines/c1c2'


def solution(tmp_path, body, prepare='return None', release='pass'):
    p = tmp_path/'candidate.py'
    p.write_text('import torch\nimport time\nimport os\nfrom pathlib import Path\n'
                 f'def prepare(weights, static_spec):\n    {prepare}\n'
                 f'def run(ctx, inputs, out):\n    {body}\n'
                 f'def release(ctx):\n    {release}\n')
    return p


def run(tmp_path, body, f=None, **kwargs):
    f = f or zero_witness()
    with Session(solution(tmp_path, body, **kwargs)) as session:
        return run_case(session, C1C2Task(f.task.lower()), from_fixture(f))


@pytest.mark.parametrize('body,category', [
    ('out.fill_(12)', None), ('pass', 'nonfinite'), ('out.fill_(float("inf"))', 'nonfinite'),
    ('out.resize_(1, 2).zero_()', 'wrong_shape_dtype'), ('out.fill_(0)', 'numerical_mismatch'),
    ('out.fill_(12); inputs["A"].zero_()', 'input_mutation'),
    ('out.fill_(12); inputs.pop("sA")', 'input_mutation'),
    ('raise RuntimeError("intentional")', 'runtime_error'),
])
def test_checks_on_real_subprocess(tmp_path, body, category):
    result = run(tmp_path, body)
    assert result['failure_category'] == category
    assert result['passed'] == (category is None)
    assert result['release_completed']


def test_prepare_has_no_activation_expected_or_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv('CUSTOM_PROVIDER_SECRET', 'do-not-inherit')
    prep = 'assert "CUSTOM_PROVIDER_SECRET" not in os.environ; assert not Path("inputs.npz").exists(); assert set(weights)=={"qW","b","z","sW"}; return None'
    assert run(tmp_path, 'out.fill_(12)', prepare=prep)['passed']
    env = clean_environment(tmp_path)
    assert 'CUSTOM_PROVIDER_SECRET' not in env


def test_worker_path_finds_tools_next_to_interpreter(tmp_path, monkeypatch):
    # CUDA C++ extensions need ninja from the evaluator's own environment even
    # when Python is launched by absolute path with an unrelated PATH.
    monkeypatch.setenv('PATH', '/usr/bin')
    entries = clean_environment(tmp_path)['PATH'].split(os.pathsep)
    assert entries[0] == str(Path(sys.executable).parent) and '/usr/bin' in entries


def test_prepare_mutation_and_release_failure(tmp_path):
    assert run(tmp_path, 'out.fill_(12)', prepare='weights["qW"].zero_(); return None')['failure_category'] == 'input_mutation'
    assert run(tmp_path, 'out.fill_(12)', release='raise RuntimeError("release failed")')['failure_category'] == 'runtime_error'


def test_stale_output_and_stable_activation_buffer(tmp_path):
    f = group_witness(True)
    f.calls.append({k: v.copy() for k,v in f.calls[0].items()})
    f.hardcoded.append(f.hardcoded[0].copy())
    result = run(tmp_path, 'out.fill_(3)', f)
    assert result['checks'][0]['passed'] and result['failure_category'] == 'numerical_mismatch'
    assert result['checks'][0]['input_identities'] == result['checks'][1]['input_identities']


def test_timeout_kills_worker(tmp_path):
    p = solution(tmp_path, 'time.sleep(30)')
    with Session(p, timeout=10) as session:
        case = from_fixture(zero_witness())
        assert session.prepare(case.weights, case.static_spec)['ok']
        session.timeout = 0.1
        with pytest.raises(RuntimeError,match='exceeded'):
            session.call(case.inputs[0])
        assert session.process.poll() is not None


def test_build_error_and_reference_import_rejected(tmp_path):
    p = tmp_path/'bad.py'; p.write_text('not python @@@')
    result = evaluate('c1', p, device='cpu', measure=False, output_dir=tmp_path/'results')
    assert result['summary']['failure_counts'] == {'build_error': 1}
    p.write_text('from qkbench.tasks.c1c2 import oracle')
    result = evaluate('c1', p, device='cpu', measure=False, output_dir=tmp_path/'results')
    assert result['summary']['failure_counts'] == {'build_error': 1}


def test_fixed_ulp_gate_zero_sign_dtype_and_locations():
    target = np.array([[1, 0]], np.float32)
    actual = target.copy(); actual[0, 0] = np.array(0x3f800002, np.uint32).view(np.float32)
    actual[0, 1] = -0.
    assert compare_output(actual, target)['passed']
    actual[0, 0] = np.array(0x3f800003, np.uint32).view(np.float32)
    r = compare_output(actual, target)
    assert r['failure_category'] == 'numerical_mismatch' and r['error_locations']['columns'] == [0]
    assert compare_output(target.astype(np.float64), target)['failure_category'] == 'wrong_shape_dtype'


def test_oracle_failure_is_harness_error(monkeypatch):
    from qkbench.tasks.c1c2 import oracle
    monkeypatch.setattr(oracle, 'evaluate', lambda *args: np.array([[999]], np.float32))
    with pytest.raises(AssertionError):
        verified_expectations(zero_witness())


@pytest.mark.parametrize('task_id', ['c1', 'c2'])
def test_cpu_baselines_dev_hidden(tmp_path, task_id):
    for name in ('torch_fp64', 'int8_online', 'int8_expanded'):
        for split in ('dev', 'hidden'):
            result = evaluate(task_id, BASELINES/f'{name}.py', split, 'cpu', seed=123,
                              measure=False, include_baselines=True, output_dir=tmp_path/'results')
            assert result['summary']['passed'], result
            if split == 'hidden':
                assert result['cases'] and result['seed'] == 123
                saved = json.loads(Path(result['result_path']).read_text())
                assert saved['cases'] == result['cases'] and saved['seed'] == 123


def test_hidden_feedback_is_summary_only():
    result = {'task': 'c2', 'split': 'hidden', 'cases': [{'error': 'SECRET', 'name': 'SECRET'}],
              'workloads': [], 'summary': {'passed': False, 'cases': 2, 'passed_cases': 1,
                                         'failure_counts': {'runtime_error': 1}}}
    for level in ('minimal', 'standard'):
        text = feedback(result, level)
        assert 'SECRET' not in text and 'runtime_error' in text
    result['split'] = 'dev'
    result['cases'] = [{'name': 'dev', 'shape': [1,1], 'passed': False, 'error': 'x'*3000}]
    assert 'x'*2000 in feedback(result) and 'x'*2001 not in feedback(result)


def test_sol_and_timing_gate():
    device = {'bandwidth_bytes_s': 3.35e12, 'dense_int8_ops_s': 1.979e15}
    sol = C1C2Task('c2').sol(Workload(1,4096,4096), device)
    assert sol['lower_bound_us'] == pytest.approx(2.6, abs=.1)
    assert sol['flops'] == 2*4096*4096
    assert C1C2Task('c1').sol(Workload(1,4096,4096), None)['lower_bound_us'] is None
    assert score_timing(7.9,10,True)['failure_category'] == 'suspicious_timing'
    assert score_timing(8,10,True)['score_eligible']
    assert score_timing(20,10,False)['sol_ratio'] is None
    assert summarize([{'wall_us':1.,'gpu_us':None}])['gpu']['median_us'] is None


def test_hidden_seed_shapes_and_sequence():
    task = C1C2Task('c2'); dev = task.cases('dev', 0); hidden = task.cases('hidden', 987)
    assert {(c.static_spec['M'],c.static_spec['N'],c.static_spec['K']) for c in hidden if c.name.startswith('random-')}.isdisjoint(
        {(c.static_spec['M'],c.static_spec['N'],c.static_spec['K']) for c in dev})
    sequence = next(c for c in hidden if c.name == 'activation-x0-x1-x0')
    assert np.array_equal(sequence.inputs[0]['X'], sequence.inputs[2]['X'])
    assert not np.array_equal(sequence.inputs[0]['X'], sequence.inputs[1]['X'])
    assert not np.array_equal(hidden[0].weights['qW'], task.cases('hidden',988)[0].weights['qW'])
    assert not np.array_equal(dev[0].weights['qW'], task.cases('dev',1)[0].weights['qW'])


@pytest.mark.parametrize('fault', ['wrong_group', 'missing_zero', 'swapped_nibbles', 'bypass_a8', 'stale_activation'])
@pytest.mark.parametrize('sensitive', [True, False])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_original_fault_controls(tmp_path, fault, sensitive, device):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from qkbench.tasks.c1c2.fixtures import insensitive_control
    f = (a8_witness() if fault == 'bypass_a8' else group_witness(True) if fault in ('wrong_group','stale_activation') else zero_witness())
    if not sensitive:
        f = insensitive_control('C2' if fault == 'bypass_a8' else 'C1', fault == 'stale_activation')
    alteration = {
        'wrong_group': "w['b'][:]=w['b'][:,:1].clone(); w['z'][:]=w['z'][:,:1].clone()",
        'missing_zero': "w['z'].zero_()",
        'swapped_nibbles': "w['qW']=(w['qW']>>4)|((w['qW']&15)<<4)",
        'bypass_a8': 'pass', 'stale_activation': 'pass',
    }[fault]
    body = "good_run(ctx['good'], inputs, out)"
    if fault == 'bypass_a8':
        body = "state=ctx['good'][1]; out.copy_((inputs['X'].double() @ state['r'].T * state['sW']).float())"
    if fault == 'stale_activation':
        body = "\n    if 'saved' not in ctx:\n        good_run(ctx['good'], inputs, out); ctx['saved']=out.clone()\n    out.copy_(ctx['saved'])"
    p = tmp_path/'fault.py'
    p.write_text('from qkbench.baselines.c1c2.torch_fp64 import prepare as good_prepare, run as good_run, release as good_release\n'
                 'def prepare(weights, static_spec):\n    w={k:v.clone() for k,v in weights.items()}\n'
                 f'    {alteration}\n    return {{"good":good_prepare(w,static_spec)}}\n'
                 f'def run(ctx,inputs,out):\n    {body}\n'
                 'def release(ctx):\n    if ctx: good_release(ctx["good"])\n')
    with Session(p, device=device, include_baselines=True) as session:
        result = run_case(session, C1C2Task(f.task.lower()), from_fixture(f))
    assert result['passed'] == (not sensitive)
    assert result['failure_category'] == ('numerical_mismatch' if sensitive else None)


def test_timer_stops_before_join():
    from qkbench.harness.timing import Timer
    actions = []
    class Event:
        def __init__(self, name): self.name = name
        def record(self): actions.append(self.name)
        def synchronize(self): actions.append('event_sync')
        def elapsed_time(self, other): return .01
    class Flush:
        def zero_(self): actions.append('flush')
    timer = Timer.__new__(Timer)
    timer.events = [Event('start'), Event('stop')]; timer.flush = Flush()
    timer.sync = lambda: actions.append('join')
    _, sample = timer.call(lambda: actions.append('run'), evict=True)
    assert actions == ['flush', 'join', 'start', 'run', 'stop', 'join']
    assert sample['gpu_us'] == 10


def test_measurement_output_failure_cannot_score(tmp_path):
    f = zero_witness(); f.calls *= 4; f.hardcoded *= 4
    p = solution(tmp_path, 'ctx[0]+=1; out.fill_(12 if ctx[0]<3 else 0)', prepare='return [0]')
    with Session(p) as session:
        result = run_case(session, C1C2Task('c1'), from_fixture(f), measure=True, warmup=0)
    assert not result['passed'] and result['failure_category'] == 'numerical_mismatch'
    assert score_timing(20, 10, result['passed'])['sol_ratio'] is None


@pytest.mark.parametrize('sA,sW', [(np.float32(2.**-149),np.float32(.5)),
                                 (np.float32(2.**-149),np.float32(3)),
                                 (np.float32(1),np.finfo(np.float32).max)])
def test_torch_extreme_legal_scales(tmp_path, sA, sW):
    f = boundary_witness(1,0,1,1); f.hardcoded = None
    f.calls[0]['sA'][:] = sA; f.weight.sW[:] = sW
    with Session(BASELINES/'torch_fp64.py', include_baselines=True) as session:
        assert run_case(session,C1C2Task('c1'),from_fixture(f))['passed']


def test_opaque_context_and_single_file_dataclass(tmp_path):
    p = tmp_path/'candidate.py'
    p.write_text('from __future__ import annotations\nfrom dataclasses import dataclass\n'
                 '@dataclass\nclass Context:\n    value: int\n'
                 'def prepare(weights,static_spec): return Context(12)\n'
                 'def run(ctx,inputs,out): out.fill_(ctx.value)\n'
                 'def release(ctx): pass\n')
    with Session(p) as session:
        assert run_case(session,C1C2Task('c1'),from_fixture(zero_witness()))['passed']


def test_lazy_build_failure_has_build_category(tmp_path):
    result = run(tmp_path, 'raise SyntaxError("lazy compilation failed")')
    assert result['failure_category'] == 'build_error' and not result['passed']


def test_workload_targets_and_fresh_activations(tmp_path):
    from qkbench.tasks.c1c2 import oracle
    from qkbench.tasks.c1c2.spec import Weight
    for task_id in ('c1','c2'):
        case = C1C2Task(task_id).workload_case(Workload(2,3,128),42,calls=3,cache_dir=tmp_path)
        for values, expected in zip(case.inputs,case.expected):
            assert compare_output(expected,oracle.evaluate(task_id.upper(),Weight(**case.weights),values),4)['passed']
        for i, expected in case.exact_expected.items():
            np.testing.assert_array_equal(expected,oracle.evaluate(task_id.upper(),Weight(**case.weights),case.inputs[i]))
        key = 'A' if task_id == 'c1' else 'X'
        assert not np.array_equal(case.inputs[0][key],case.inputs[1][key])
