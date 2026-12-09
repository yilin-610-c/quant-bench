"""T08 C: fixed Triton versus batched PyTorch eager, exact checks then timing."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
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
C2_SHAPES = tuple((m, 8192) for m in (64, 256, 1024, 4096))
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


def metrics(raw, shape, *, include_min=False):
    if len(raw) != CALLS:
        raise ValueError(f'Expected {CALLS} calls, received {len(raw)}')
    samples = raw[1 + WARMUP:]
    if any(s['gpu_us'] is None or not np.isfinite(s['gpu_us']) or s['gpu_us'] <= 0 for s in samples):
        raise ValueError('All 60 GPU samples must be finite and positive')
    stats = summarize(samples)['gpu']
    if include_min:
        stats['min_us'] = min(s['gpu_us'] for s in samples)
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


def measure_backend(result, timer, action, task, case, inputs, outputs, *, c2=False):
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
            context = f'{case.name}/{action.__name__}: ' if c2 else ''
            raise RuntimeError(f'{context}Measured output failed at call {index}: {check}')
    result['metrics'] = metrics(raw, case.inputs[0]['X'].shape, include_min=c2)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def measure_shape(rows, task, actions, timer, index, shape, seed, case, tick, save,
                  *, c2=False, publish=True):
    row = dict(shape=list(shape), seed=seed, precheck={}, backends={})
    rows.append(row)
    if c2:
        row['started_utc'] = utc_now()
        torch.cuda.reset_peak_memory_stats()
    for name, action in actions.items():
        row['precheck'][name] = check_once(action, task, case, 'cuda')
        if not row['precheck'][name]['passed']:
            detail = f': {row["precheck"][name]}' if c2 else ''
            raise RuntimeError(f'Pre-timing check failed: {shape}/{name}{detail}')
    inputs = [{'X': torch.tensor(v['X'], dtype=torch.bfloat16, device='cuda')}
              for v in case.inputs]
    outputs = {name: [buffers(shape, 'cuda') for _ in inputs] for name in actions}
    # Alternate the order across shapes; never choose a faster repeat.
    order = list(actions) if index % 2 == 0 else list(reversed(actions))
    row['backend_order'] = order
    save()
    for name in order:
        result = row['backends'][name] = {}
        if c2:
            result['started_utc'] = utc_now()
        measure_backend(result, timer, actions[name], task, case, inputs, outputs[name], c2=c2)
        if c2:
            result['finished_utc'] = utc_now()
        save()
        if publish:
            print(json.dumps(dict(shape=shape, backend=name, **result['metrics'])), flush=True)
    tri = row['backends']['triton']['metrics']['median_us']
    eager = row['backends']['torch_eager']['metrics']['median_us']
    if c2:
        row.update(finished_utc=utc_now(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
    row.update(pytorch_speedup=eager / tri, wall_seconds=time.monotonic() - tick)
    save()


def measure_shapes(report, task, actions, seed, save):
    timer = Timer('cuda', measure=True)
    report['flush_bytes'] = timer.flush.numel() * timer.flush.element_size()
    report['shapes'] = []
    for index, shape in enumerate(SHAPES):
        tick = time.monotonic()
        case = measurement_case(shape, seed + index)
        measure_shape(report['shapes'], task, actions, timer, index, shape, seed + index,
                      case, tick, save)
        del case


def prepare_largest(shape, seed, limit):
    # Bound only CPU input/oracle preparation, before any timing for this shape.
    def expired(signum, frame):
        raise TimeoutError(f'Input/answer preparation exceeded {limit:.1f}s')
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, limit)
        return measurement_case(shape, seed)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def measure_c2(report, task, actions, seed, save):
    shapes = list(C2_SHAPES)
    report['method'].update(suite='c2', preview_order=shapes.copy(),
                            preview_in_results=False, round_orders=[shapes.copy(), shapes[::-1]])
    timer = Timer('cuda', measure=True)
    report['flush_bytes'] = timer.flush.numel() * timer.flush.element_size()
    cases = {}
    preview = report['preview'] = dict(started_utc=utc_now(), completed_shapes=[],
                                       preparation_seconds={})
    save()
    for index, shape in enumerate(C2_SHAPES):
        tick = time.monotonic()
        try:
            if shape == C2_SHAPES[-1]:
                # Four times as many elements as the prior shape. Allow twice
                # its linear projection, with a one-minute minimum.
                limit = max(60., 8 * preview['preparation_seconds']['1024'])
                preview['largest_preparation_limit_seconds'] = limit
                cases[shape] = prepare_largest(shape, seed + index, limit)
            else:
                cases[shape] = measurement_case(shape, seed + index)
            preview['preparation_seconds'][str(shape[0])] = time.monotonic() - tick
            measure_shape([], task, actions, timer, index, shape, seed + index,
                          cases[shape], tick, lambda: None, c2=True, publish=False)
        except (MemoryError, torch.cuda.OutOfMemoryError, TimeoutError) as exc:
            if shape != C2_SHAPES[-1]:
                raise
            shapes.remove(shape)
            cases.pop(shape, None)
            preview['omitted'] = dict(shape=shape, reason=str(exc), elapsed_seconds=time.monotonic()-tick)
            report['method']['round_orders'] = [shapes.copy(), shapes[::-1]]
        else:
            preview['completed_shapes'].append(shape)
        print(f'Preview {shape}: {time.monotonic()-tick:.1f}s', flush=True)
        save()
    preview['finished_utc'] = utc_now()
    report['rounds'] = []
    for number, order in enumerate(report['method']['round_orders'], start=1):
        record = dict(round=number, started_utc=utc_now(), shapes=[])
        report['rounds'].append(record)
        save()
        for position, shape in enumerate(order):
            shape_seed = seed + C2_SHAPES.index(shape)
            measure_shape(record['shapes'], task, actions, timer, position, shape, shape_seed,
                          cases[shape], time.monotonic(), save, c2=True)
        record['finished_utc'] = utc_now()
        save()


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
    # Excluded first/warmup calls may also be faster than every formal sample.
    fast_warmup = [dict(gpu_us=.25, wall_us=None)] * 6 + raw[6:]
    assert 'min_us' not in got
    assert metrics(fast_warmup, (1, 4096), include_min=True) == got | {'min_us': 1.}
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
    parser.add_argument('--suite', choices=('official', 'c2'), default='official')
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.suite == 'c2' and args.seed != 20261206:
        parser.error('The C2 suite requires --seed 20261206')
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
            measure = measure_c2 if args.suite == 'c2' else measure_shapes
            measure(report, task, actions, args.seed, save)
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
