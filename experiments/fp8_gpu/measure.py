"""T08 C: fixed Triton versus batched PyTorch eager, exact checks then timing."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F

from abi_check import metadata
from check_baseline import witness_cases
from qkbench.baselines.fp8_quant import triton_baseline
from qkbench.harness.diagnostics import gpu_only
from qkbench.harness.environment import ROOT, environment
from qkbench.harness.gpu_state import preflight, snapshot
from qkbench.harness.timing import Timer, summarize
from qkbench.harness.worker import output_escaped
from qkbench.tasks.fp8_quant.task import FP8QuantTask, from_inputs

SHAPES = ((1, 4096), (1, 8192), (64, 4096), (64, 8192))
WARMUP, SAMPLES, CALLS = 5, 60, 66  # one separately excluded first call
BANDWIDTH = 3.35e12
BASELINE_COMMIT = '11b12f6'
BASELINE_PATH = 'src/qkbench/baselines/fp8_quant/triton_baseline.py'


def eager_run(ctx, inputs, out):
    # One batched reduction over [M,G,128], never a Python loop over groups.
    x = inputs['X'].float()
    m, k = x.shape
    if k % 128:
        x = F.pad(x, (0, 128 - k % 128))
    blocks = x.reshape(m, -1, 128)
    a = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    exponent = torch.frexp(a)[1] - 9
    lower = torch.ldexp(torch.ones_like(a), exponent)
    scales = torch.where(a > 448 * lower, 2 * lower, lower)
    q = blocks * scales.reciprocal().unsqueeze(-1)
    # The exact threshold gives |q|<=448. No out-of-domain saturation is used;
    # PyTorch's E4M3FN RNE is checked against the independent task answers.
    codes = q.to(torch.float8_e4m3fn).view(torch.uint8)
    out['codes'].copy_(codes.reshape(m, -1)[:, :k])
    out['scales'].copy_(scales)


def buffers(shape, device):
    m, k = shape
    return dict(codes=torch.full((m, k), 255, dtype=torch.uint8, device=device),
                scales=torch.full((m, (k + 127) // 128), float('nan'),
                                  dtype=torch.float32, device=device))


def numpy_outputs(out):
    return {name: value.detach().cpu().numpy() for name, value in out.items()}


def check_once(action, task, case, device):
    values = {'X': torch.tensor(case.inputs[0]['X'], dtype=torch.bfloat16, device=device)}
    out = buffers(values['X'].shape, device)
    with gpu_only(device):
        action(None, values, out)
    check = task.check(numpy_outputs(out), case.expected[0], case)
    check['input_unchanged'] = np.array_equal(
        values['X'].cpu().view(torch.uint16).numpy(),
        (case.inputs[0]['X'].view(np.uint32) >> 16).astype(np.uint16))
    check['passed'] = check['passed'] and check['input_unchanged']
    return check


def metrics(raw, shape):
    if len(raw) != CALLS:
        raise ValueError(f'Expected {CALLS} calls, received {len(raw)}')
    samples = raw[1 + WARMUP:]
    if any(s['gpu_us'] is None or not np.isfinite(s['gpu_us']) or s['gpu_us'] <= 0 for s in samples):
        raise ValueError('All 60 GPU samples must be finite and positive')
    stats = summarize(samples)['gpu']
    m, k = shape
    byte_count = 3 * m * k + 4 * m * ((k + 127) // 128)
    seconds = stats['median_us'] * 1e-6
    return dict(**stats, sample_count=len(samples),
                iqr_over_median=stats['iqr_us'] / stats['median_us'],
                elements_per_second=m * k / seconds, necessary_bytes=byte_count,
                bandwidth_bytes_per_second=BANDWIDTH,
                bandwidth_model_us=byte_count / BANDWIDTH * 1e6,
                bw_sol_ratio=byte_count / (BANDWIDTH * seconds))


def exclusive_state():
    state = snapshot('cuda')
    if state['status'] != 'ok' or state['other_compute_processes'] != 0:
        raise RuntimeError(f'Cannot confirm exclusive GPU: {state}')
    return state


def validate_witnesses(report, task, actions):
    report['witness_checks'] = {}
    for name, action in actions.items():
        checks = report['witness_checks'][name] = []
        for case in witness_cases():
            check = check_once(action, task, case, 'cuda')
            checks.append(dict(name=case.name, **check))
            if not check['passed']:
                raise RuntimeError(f'Witness failed: {name}/{case.name}: {check}')
    print('Both implementations passed all 9 formal witness checks.', flush=True)


def measurement_case(shape, seed):
    rng = np.random.default_rng(seed)
    m, k = shape
    values = []
    for _ in range(CALLS):
        x = rng.standard_normal((m, k)) * np.exp2(rng.integers(-20, 101, (m, 1)))
        values.append({'X': x.astype(ml_dtypes.bfloat16).astype(np.float32)})
    # Both independent oracle and reference are evaluated before timing.
    return from_inputs(f'measure-{m}x{k}', values)


def measure_backend(result, timer, action, task, case, inputs, outputs):
    timer.warm_device()
    result['gpu_before'] = exclusive_state()
    raw, captures, empty = timer.batch(
        lambda values, out: action(None, values, out), inputs, outputs, WARMUP)
    result.update(raw_calls=raw, calibration_empty_call_us=empty,
                  first_call_index=0, warmup_indices=list(range(1, 6)),
                  sample_indices=list(range(6, 66)))
    result['gpu_after'] = exclusive_state()
    checks = result['checks'] = []
    for index, (out, early, target) in enumerate(zip(outputs, captures, case.expected, strict=True)):
        final = numpy_outputs(out)
        check = task.check(final, target, case)
        check['stream_escape_outputs'] = {
            name: output_escaped(early[name].numpy(), final[name]) for name in final}
        bits = inputs[index]['X'].cpu().view(torch.uint16).numpy()
        expected_bits = (case.inputs[index]['X'].view(np.uint32) >> 16).astype(np.uint16)
        check['input_unchanged'] = bool(np.array_equal(bits, expected_bits))
        check['passed'] = (check['passed'] and check['input_unchanged']
                           and not any(check['stream_escape_outputs'].values()))
        checks.append(check)
        if not check['passed']:
            raise RuntimeError(f'Measured output failed at call {index}: {check}')
    result['metrics'] = metrics(raw, case.inputs[0]['X'].shape)


def measure_shapes(report, task, actions, seed, save):
    # One Timer and identical sequence/caller-buffer policy for both backends.
    timer = Timer('cuda', measure=True)
    report['flush_bytes'] = timer.flush.numel() * timer.flush.element_size()
    report['shapes'] = []
    for index, shape in enumerate(SHAPES):
        tick = time.monotonic()
        case = measurement_case(shape, seed + index)
        row = dict(shape=list(shape), seed=seed + index, precheck={}, backends={})
        report['shapes'].append(row)
        for name, action in actions.items():
            row['precheck'][name] = check_once(action, task, case, 'cuda')
            if not row['precheck'][name]['passed']:
                raise RuntimeError(f'Pre-timing check failed: {shape}/{name}')
        inputs = [{'X': torch.tensor(v['X'], dtype=torch.bfloat16, device='cuda')}
                  for v in case.inputs]
        outputs = {name: [buffers(shape, 'cuda') for _ in inputs] for name in actions}
        # Alternate the order across shapes; never choose a faster repeat.
        order = list(actions) if index % 2 == 0 else list(reversed(actions))
        row['backend_order'] = order
        save()
        for name in order:
            result = row['backends'][name] = {}
            measure_backend(result, timer, actions[name], task, case, inputs, outputs[name])
            save()
            print(json.dumps(dict(shape=shape, backend=name, **result['metrics'])), flush=True)
        tri = row['backends']['triton']['metrics']['median_us']
        eager = row['backends']['torch_eager']['metrics']['median_us']
        row.update(pytorch_speedup=eager / tri, wall_seconds=time.monotonic() - tick)
        save()
        del inputs, outputs, case


def self_test():
    task = FP8QuantTask()
    cases = list(witness_cases())
    # CPU correctness only, including tails/extremes; no local GPU measurement.
    for case in cases:
        check = check_once(eager_run, task, case, 'cpu')
        assert check['passed'], (case.name, check)
    raw = [dict(gpu_us=10000., wall_us=None)] * 6 + [
        dict(gpu_us=float(i), wall_us=None) for i in range(1, 61)]
    got = metrics(raw, (1, 4096))
    assert got['sample_count'] == 60 and got['median_us'] == 30.5 and got['iqr_us'] == 29.5
    assert got['necessary_bytes'] == 12416
    assert np.isclose(got['elements_per_second'], 4096 / 30.5e-6)
    assert np.isclose(got['bw_sol_ratio'], 12416 / (3.35e12 * 30.5e-6))
    for invalid in (raw[:-1], raw[:6] + [dict(gpu_us=0., wall_us=None)] * 60):
        try:
            metrics(invalid, (1, 4096))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid sample set was accepted')
    print('Self-test passed: 9 eager/formal-checker cases, sample slicing, units, invalid samples.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.output is None:
        parser.error('--output is required for measurement')
    if args.output.exists():
        parser.error('Use a new output path; failed attempts must remain available')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), passed=False,
                  baseline_commit=BASELINE_COMMIT, seed=args.seed,
                  method=dict(timer='Timer.batch(measure=True)', warmup=WARMUP, samples=SAMPLES,
                              excluded_first_calls=1, cache='2x L2 before every call',
                              scope='current-stream CUDA events around complete run; host capture after stop',
                              excluded=['compilation', 'input/answer preparation', 'caller buffers',
                                        'L2 eviction', 'correctness checks', 'host capture'],
                              outlier_filter=None, graphs=False, autotuning=False,
                              eager='batched [M,G,128] reduction and broadcast; no per-group Python loop',
                              ratio='necessary bytes / (3.35e12 bytes/s * median seconds); not SOL-ExecBench SOL-Score'))

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))

    try:
        accepted = subprocess.check_output(
            ['git', 'show', f'{BASELINE_COMMIT}:{BASELINE_PATH}'], cwd=ROOT)
        if accepted != (ROOT / BASELINE_PATH).read_bytes():
            raise RuntimeError('The accepted Triton baseline must remain unchanged')
        report.update(metadata())
        if report['tracked_dirty']:
            raise RuntimeError('Commit all source changes before measurement')
        report['environment'] = environment('cuda')
        report['torch_runtime'] = torch.__version__
        report['preflight'] = preflight('cuda')
        task = FP8QuantTask()
        actions = dict(triton=triton_baseline.run, torch_eager=eager_run)
        with torch.inference_mode():
            validate_witnesses(report, task, actions)
            save()
            measure_shapes(report, task, actions, args.seed, save)
        report['passed'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started)
        save()
    print(json.dumps(dict(passed=report['passed'], error=report.get('error'),
                          output=str(args.output))), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
