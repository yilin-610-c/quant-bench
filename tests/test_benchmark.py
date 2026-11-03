import json
from pathlib import Path
import shutil
import pytest
from qkbench.baselines.c1c2 import benchmark as b


@pytest.fixture
def runner(monkeypatch):
    env = dict(commit='commit1', gpu='H100', driver='driver', versions={'torch':'2.8'}, dirty=False)
    calls, failures = [], []
    monkeypatch.setattr(b, 'environment', lambda device: env.copy())
    monkeypatch.setattr(b, 'preflight', lambda: {'under_load': []})
    def evaluate(task, solution, split, **kw):
        calls.append((task, solution.stem, split, kw['workloads']))
        folder = kw['output_dir']/f'{len(calls):03d}'
        folder.mkdir(parents=True)
        result = dict(summary={'passed': not failures}, environment=env.copy(), elapsed_seconds=2,
                      cases=[{'passed':True}], workloads=[] if not kw['measure'] else [
                          {'shape':[kw['workloads'][0].m,4096]}])
        if kw['perf_reference_only']:
            result['summary'] = dict(passed=None, execution_passed=not failures)
        (folder/'result.json').write_text(json.dumps(result))
        return result | dict(result_path=str(folder/'result.json'))
    monkeypatch.setattr(b, 'evaluate', evaluate)
    return calls, env, failures


def test_resume_filters_and_portable_paths(tmp_path, runner, capsys):
    calls, env, _ = runner
    root = tmp_path/'original'
    b.sweep(root, baselines=('fp16_dense_reference',), tasks=('c2',), ms=(1,))
    assert len(calls) == 3
    assert 'remaining~' in capsys.readouterr().out
    moved = tmp_path/'moved'
    shutil.copytree(root, moved)
    b.sweep(moved, baselines=('fp16_dense_reference',), tasks=('c2',), ms=(1,64))
    assert len(calls) == 6
    assert all(not Path(r['result_path']).is_absolute() for r in json.loads((moved/'measurements.json').read_text()))
    env['commit'] = 'commit2'
    with pytest.raises(ValueError, match='changed'): b.sweep(moved)


def test_failure_is_saved_and_retried(tmp_path, runner):
    calls, _, failures = runner
    failures.append(True)
    with pytest.raises(RuntimeError, match='Failed evaluation'):
        b.sweep(tmp_path, baselines=('triton_w4',), tasks=('c2',), ms=(1,))
    assert len(json.loads((tmp_path/'measurements.json').read_text())) == 1
    failures.clear()
    b.sweep(tmp_path, baselines=('triton_w4',), tasks=('c2',), ms=(1,))
    assert len(calls) == 4


def test_recover_result_before_index_update(tmp_path, runner, monkeypatch):
    original = b.atomic_json
    def interrupt(path, data):
        if path.name == 'measurements.json': raise KeyboardInterrupt
        original(path, data)
    monkeypatch.setattr(b, 'atomic_json', interrupt)
    with pytest.raises(KeyboardInterrupt):
        b.sweep(tmp_path, baselines=('triton_w4',), tasks=('c2',), ms=(1,))
    monkeypatch.setattr(b, 'atomic_json', original)
    b.sweep(tmp_path, baselines=('triton_w4',), tasks=('c2',), ms=(1,))
    assert len(runner[0]) == 3


def test_missing_result_reruns_and_check_excludes_reference(tmp_path, runner):
    b.sweep(tmp_path, check=True, baselines=('triton_w4','fp16_dense_reference'), tasks=('c1',))
    assert len(runner[0]) == 2
    row = json.loads((tmp_path/'correctness.json').read_text())[0]
    (tmp_path/row['result_path']).unlink()
    b.sweep(tmp_path, check=True, baselines=('triton_w4','fp16_dense_reference'), tasks=('c1',))
    assert len(runner[0]) == 3


def test_preflight_failure_prevents_evaluate(tmp_path, runner, monkeypatch):
    def fail(): raise RuntimeError('GPU preflight refused')
    monkeypatch.setattr(b, 'preflight', fail)
    with pytest.raises(RuntimeError, match='refused'): b.sweep(tmp_path)
    assert not runner[0]


def test_profile_links_runtime_and_driver_and_excludes_flush():
    events = [dict(cat='user_annotation',name='baseline_run_0',ts=10,dur=20),
              dict(cat='gpu_user_annotation',name='baseline_run_0',ts=100,dur=20),
              dict(cat='cuda_driver',ts=12,args={'correlation':1}),
              dict(cat='cuda_runtime',ts=15,args={'correlation':2}),
              dict(cat='cuda_runtime',ts=5,args={'correlation':3}),
              dict(cat='kernel',name='quantize',ts=100,dur=3,args={'correlation':1}),
              dict(cat='kernel',name='dot',ts=108,dur=10,args={'correlation':2}),
              dict(cat='kernel',name='flush',ts=90,dur=5,args={'correlation':3})]
    observed = b.profile_kernels(events)
    assert [e['name'] for e in observed] == ['quantize','dot']
    assert observed[1]['gap_before_us'] == 5


def test_summarize_selected_matrix_requires_three_repeats(tmp_path, runner):
    b.sweep(tmp_path, baselines=('triton_w4',), tasks=('c2',), ms=(1,))
    index = json.loads((tmp_path/'measurements.json').read_text())
    for row in index:
        path = tmp_path/row['result_path']
        result = json.loads(path.read_text())
        result['workloads'][0].update(passed=True, timing={'gpu':{'median_us':10+row['repeat']}},
            sol_ratio=.2, prepare={'wall_us':1000}, memory={'prepared_extra_bytes':0,'run_extra_peak_bytes':0})
        path.write_text(json.dumps(result))
    b.summarize(tmp_path, baselines=('triton_w4',), tasks=('c2',), ms=(1,))
    assert (tmp_path/'summary.csv').is_file()
    (tmp_path/'measurements.json').write_text(json.dumps(index[:2]))
    with pytest.raises(ValueError, match='Three independent'): b.summarize(tmp_path, baselines=('triton_w4',),tasks=('c2',),ms=(1,))
