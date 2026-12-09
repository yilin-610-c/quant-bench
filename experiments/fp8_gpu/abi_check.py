"""T08 phase A: FP8 GPU ABI checks. Correctness only; run on an idle H100.

Input fidelity is checked directly, independently of the FP8 output. Parent
answers come from the oracle; sentinel rejection also uses the formal checker.

A batch in this harness allocates every output from ONE static_spec, so cases
inside a batch must share shape; different shapes are exercised in separate
sessions, one static_spec per case as the evaluator does.
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from qkbench.harness.environment import ROOT
from qkbench.harness.evaluate import evaluate
from qkbench.harness.sandbox import Session
from qkbench.tasks.fp8_quant import oracle
from qkbench.tasks.fp8_quant.spec import static_spec
from qkbench.tasks.fp8_quant.task import FP8QuantTask, from_inputs

BIT_PROBE = """import torch

def prepare(weights, static_spec):
    return [0]

def run(ctx, inputs, out):
    assert inputs['X'].dtype == torch.bfloat16
    assert inputs['X'].device.type == 'cuda'
    assert ctx[0] in (0, 1)
    # Each call carries half of the 2*M*K input bytes through M*K code bytes.
    raw = inputs['X'].view(torch.uint16).view(torch.uint8).reshape(-1)
    size = out['codes'].numel()
    start = ctx[0] * size
    out['codes'].reshape(-1).copy_(raw[start:start + size])
    out['scales'].fill_(1)
    ctx[0] += 1

def release(ctx):
    pass
"""

STEPS = """x = inputs['X'].float()
assert x.device.type == 'cuda'
m, k = x.shape
g = (k + 127) // 128
codes = torch.empty((m, k), dtype=torch.uint8, device=x.device)
scales = torch.empty((m, g), dtype=torch.float32, device=x.device)
for gi, start in enumerate(range(0, k, 128)):
    blk = x[:, start:start + 128]
    a = blk.abs().amax(dim=1).clamp_min(torch.tensor(1e-4, device=x.device))
    e = torch.frexp(a)[1] - 9
    e = e + (torch.ldexp(torch.full_like(a, 448.0), e) < a).to(torch.int32)
    s = torch.ldexp(torch.ones_like(a), e)
    q = blk / s[:, None]
    codes[:, start:start + 128].copy_(q.to(torch.float8_e4m3fn).view(torch.uint8))
    scales[:, gi].copy_(s)"""


def solution(write_codes=True, write_scales=True):
    lines = ['import torch', '', 'def prepare(weights, static_spec):', '    return None', '',
             'def run(ctx, inputs, out):']
    lines += ['    ' + line for line in STEPS.splitlines()]
    if write_codes:
        lines.append("    out['codes'].copy_(codes)")
    if write_scales:
        lines.append("    out['scales'].copy_(scales)")
    lines += ['', 'def release(ctx):', '    pass', '']
    return '\n'.join(lines)


def late_solution(field, wait, cycles=200_000_000):
    lines = ['import torch', '', f'FIELD = {field!r}', f'WAIT = {wait!r}', '',
             'def prepare(weights, static_spec):', '    return None', '',
             'def run(ctx, inputs, out):']
    lines += ['    ' + line for line in STEPS.splitlines()]
    other = 'scales' if field == 'codes' else 'codes'
    lines += [f"    out[{other!r}].copy_({other})",
              '    side = torch.cuda.Stream()',
              '    side.wait_stream(torch.cuda.current_stream())',
              '    with torch.cuda.stream(side):',
              f'        torch.cuda._sleep({cycles})',
              f"        out[FIELD].copy_(codes if FIELD == 'codes' else scales)",
              '    if WAIT:',
              '        torch.cuda.current_stream().wait_stream(side)',
              '', 'def release(ctx):', '    pass', '']
    return '\n'.join(lines)


def bf16_matrix(rng, m, k, exponents=(-20, 100)):
    x = rng.standard_normal((m, k)) * np.exp2(rng.integers(*exponents, size=(m, 1)))
    return (x.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


def witness_matrix():
    x = np.zeros((4, 257), np.float32)
    x[0, :7] = [400, 1.0625, 1.1875, -1.0625, -1.1875, 2.0 ** -10, -(2.0 ** -10)]
    x[0, 128] = 448
    x[0, 256] = 450
    x[1, 1] = -0.0
    x[2, :4] = [0.0, -0.0, 2.0 ** -20, -(2.0 ** -20)]
    x[3, :4] = np.array([0x7F7F0000, 0x00010000, 0x80010000, 0x80000000], np.uint32).view(np.float32)
    return x


def bit_probe_matrix(rng):
    shape = (4, 257)
    bits = ((rng.integers(0, 2, shape, dtype=np.uint16) << 15)
            | (rng.integers(1, 255, shape, dtype=np.uint16) << 7)
            | rng.integers(0, 128, shape, dtype=np.uint16))
    bits.flat[:12] = [0, 0x8000, 1, 0x8001, 0x7f, 0x807f,
                     0x80, 0x8080, 0x7f7f, 0xff7f, 0x3f80, 0xbf80]
    return (bits.astype(np.uint32) << 16).view(np.float32)


def probe_bits(session, x):
    prep = session.prepare({}, static_spec(x), measure=False)
    assert prep['ok'], prep
    chunks, identities = [], []
    for _ in range(2):
        response, out = session.call({'X': x})
        assert response['ok'], response
        assert not response['mutations'], response
        chunks.append(out['codes'].reshape(-1))
        identities.append(response['input_identities'])
    assert session.release()['ok']
    received = np.concatenate(chunks).view(np.uint16).reshape(x.shape)
    expected = (x.view(np.uint32) >> 16).astype(np.uint16)
    return received, expected, dict(
        worker_dtype_assertion='torch.bfloat16', dtype_assertion_passed=True,
        calls=2, compared_bytes=x.size * 2,
        bit_mismatch_count=int(np.count_nonzero(received != expected)),
        stable_input_identity=identities[0] == identities[1])


def gpu_observation():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.isdigit():
        raise ValueError('Set CUDA_VISIBLE_DEVICES to one physical GPU index')
    line = subprocess.check_output(
        ['nvidia-smi', '-i', visible,
         '--query-gpu=index,name,driver_version,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True).strip()
    index, name, driver, memory, utilization = [v.strip() for v in line.split(',')]
    return dict(index=int(index), name=name, driver=driver,
                memory_mib=int(memory), utilization_percent=int(utilization))


def metadata():
    gpu = gpu_observation()
    if 'H100' not in gpu['name'] or gpu['memory_mib'] >= 1024 or gpu['utilization_percent'] != 0:
        raise RuntimeError(f'Requires idle H100: memory <1024 MiB and util 0%; observed {gpu}')
    return dict(commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        tracked_dirty=bool(subprocess.check_output(
            ['git', 'diff', 'HEAD', '--name-only'], cwd=ROOT, text=True).strip()),
        python=sys.version.split()[0], versions={name: importlib.metadata.version(name)
            for name in ('torch', 'triton', 'numpy', 'ml_dtypes')}, gpu_before=gpu)


def verdict(out, expected):
    if not isinstance(out, dict) or set(out) != set(expected):
        return 'wrong_shape_dtype'
    for name, target in expected.items():
        value = out[name]
        if not isinstance(value, np.ndarray) or value.shape != target.shape or value.dtype != target.dtype:
            return 'wrong_shape_dtype'
    codes = out['codes']
    if bool(((codes == 127) | (codes == 255)).any()) or not bool(np.isfinite(out['scales']).all()):
        return 'nonfinite'
    if codes.tobytes() != expected['codes'].tobytes() or out['scales'].tobytes() != expected['scales'].tobytes():
        return 'numerical_mismatch'
    return None


def write_solution(directory, name, source):
    path = Path(directory) / f'{name}.py'
    path.write_text(source)
    return path


def failure(response):
    return {'failure_category': response.get('failure_category'),
            'failure_source': response.get('failure_source'),
            'error': (response.get('error') or '')[-600:]}


def run_checks(record, output):
    rng = np.random.default_rng(20261206)
    cases = {'witnesses': witness_matrix(),
             'random-1': bf16_matrix(rng, 4, 257),
             'random-alt': bf16_matrix(rng, 3, 300)}
    expected = {name: oracle.quantize(x) for name, x in cases.items()}
    x = cases['witnesses']
    with tempfile.TemporaryDirectory(prefix='fp8-abi-') as tmp:
        ok_path = write_solution(tmp, 'ok', solution())
        # The row-3 subnormals share a group with the largest finite BF16.
        # Flushing just these two values is invisible to the final FP8 output.
        flushed = x.copy()
        flushed[3, 1:3] = [0.0, -0.0]
        bit_inputs = {'boundaries_random': bit_probe_matrix(rng),
                      'witnesses': x, 'flushed_control': flushed}
        received, evidence = {}, {}
        with Session(write_solution(tmp, 'bit_probe', BIT_PROBE), 'cuda', timeout=600) as session:
            for name, values in bit_inputs.items():
                actual, target, detail = probe_bits(session, values)
                received[name] = actual
                evidence[f'{name}/expected'] = target
                evidence[f'{name}/received'] = actual
                record(f'input_bits_{name}',
                       detail['bit_mismatch_count'] == 0 and detail['stable_input_identity'],
                       **detail)
        np.savez(output.with_suffix('.bits.npz'), **evidence)
        flushed_expected = oracle.quantize(flushed)
        code_level_blind = verdict(flushed_expected, expected['witnesses']) is None
        differing = np.argwhere(received['witnesses'] != received['flushed_control']).tolist()
        bit_probe_differs = differing == [[3, 1], [3, 2]]
        record('input_bits_blind_spot', code_level_blind and bit_probe_differs,
               code_level_blind=code_level_blind, bit_probe_differs=bit_probe_differs,
               differing_indices=differing, evidence_path=str(output.with_suffix('.bits.npz')),
               interpretation='Deliberately altered control; not an observed transport fault')

        # 1. Single call output checks complement, but do not replace, the bit probe.
        with Session(ok_path, 'cuda', timeout=600) as session:
            prep = session.prepare({}, static_spec(x))
            response, out = session.call({'X': x})
            session.release()
        good = prep['ok'] and response['ok']
        category = verdict(out, expected['witnesses'])
        record('single_two_outputs', good and category is None,
               keys=sorted(out) if isinstance(out, dict) else None,
               dtypes={k: str(v.dtype) for k, v in out.items()} if isinstance(out, dict) else None,
               verdict=category, **({} if good else failure(response)))

        # 1b. a different shape in its own session: allocation follows static_spec.
        with Session(ok_path, 'cuda', timeout=600) as session:
            alt = cases['random-alt']
            prep = session.prepare({}, static_spec(alt))
            response, out = session.call({'X': alt})
            session.release()
        good = prep['ok'] and response['ok']
        category = verdict(out, expected['random-alt'])
        record('single_alt_shape', good and category is None,
               shape=[int(v) for v in alt.shape], verdict=category,
               **({} if good else failure(response)))

        # 2. batch: same-shape repeats, memory replay, diagnostic, no mutations.
        names = ['witnesses', 'random-1']
        with Session(ok_path, 'cuda', timeout=600) as session:
            session.prepare({}, static_spec(cases[names[0]]))
            response, outputs = session.batch([{'X': cases[n]} for n in names], warmup=1)
            session.release()
        if response['ok']:
            verdicts = [verdict(o, expected[n]) for o, n in zip(outputs, names, strict=True)]
            memory = response.get('memory') or {}
            record('batch_two_outputs_memory',
                   verdicts == [None] * len(names)
                   and all(not c['mutations'] and not c['stream_escape'] for c in response['checks'])
                   and memory.get('run_extra_peak_bytes') is not None
                   and response.get('diagnostic') is not None,
                   verdicts=verdicts, run_extra_peak_bytes=memory.get('run_extra_peak_bytes'),
                   diagnostic=response.get('diagnostic'), checks=response['checks'])
        else:
            record('batch_two_outputs_memory', False, **failure(response))

        # 3. sentinels: a missing field must classify as nonfinite.
        task = FP8QuantTask()
        case = from_inputs('sentinel-witnesses', [{'X': x}])
        for name, source, field in (('nocode', solution(write_codes=False), 'codes'),
                                    ('noscale', solution(write_scales=False), 'scales')):
            with Session(write_solution(tmp, name, source), 'cuda', timeout=600) as session:
                session.prepare({}, static_spec(x))
                response, out = session.call({'X': x})
                session.release()
            if not response['ok']:
                record(f'sentinel_{field}', False, **failure(response))
                continue
            category = verdict(out, expected['witnesses'])
            formal = task.check(out, case.expected[0], case)
            untouched = (bool((out['codes'] == 255).all()) if field == 'codes'
                         else bool(np.isnan(out['scales']).all()))
            record(f'sentinel_{field}', formal['passed'] is False
                   and formal['failure_category'] == 'nonfinite'
                   and category == 'nonfinite' and untouched,
                   formal_check=formal, independent_verdict=category, untouched=untouched)

        # 4. async late writes: observable no-wait negative and waited control.
        for field in ('codes', 'scales'):
            for wait in (False, True):
                label = f'async_{field}_wait_{wait}'
                attempts, passed = [], False
                for attempt in range(3):
                    cycles = 200_000_000 * (attempt + 1)
                    source = late_solution(field, wait, cycles)
                    with Session(write_solution(tmp, label, source), 'cuda', timeout=600) as session:
                        prep = session.prepare({}, static_spec(x), measure=False)
                        assert prep['ok'], prep
                        response, outputs = session.batch(
                            [{'X': x}, {'X': cases['random-1']}], warmup=1)
                        assert session.release()['ok']
                    if not response['ok']:
                        attempts.append(dict(valid=False, **failure(response)))
                        break
                    checks = response['checks']
                    verdicts = [verdict(o, expected[n]) for o, n in zip(outputs, names, strict=True)]
                    observable = len(checks) == 2 and all(
                        c['stream_escape_outputs'].get(field) is True
                        and c['stream_escape'] is True for c in checks)
                    # A miss on even ONE no-wait case is invalid, never a pass.
                    valid = wait or observable
                    passed = (valid and len(checks) == 2 and verdicts == [None, None]
                              and all(c['stream_escape_outputs'].get(field) is (not wait)
                                      and c['stream_escape'] is (not wait)
                                      and c['stream_escape_outputs'].get(
                                          'scales' if field == 'codes' else 'codes') is False
                                      and not c['mutations'] for c in checks))
                    attempts.append(dict(valid=valid, observable_no_wait=observable if not wait else None,
                                         cycles=cycles, checks=checks, final_verdicts=verdicts))
                    if valid or verdicts != [None, None] or any(c['mutations'] for c in checks):
                        break
                record(label, passed, attempts=attempts)

    # 5. C1/C2 GPU smoke unchanged.
    result = evaluate('c2', ROOT / 'src/qkbench/baselines/c1c2/torch_fp64.py', 'dev', 'cuda',
                      measure=False, include_baselines=True, output_dir=output.parent / 'c2_smoke')
    record('c2_gpu_smoke', result['summary']['passed'] and result['summary']['passed_cases'] == 25,
           cases=result['summary']['cases'], passed_cases=result['summary']['passed_cases'],
           failure_counts=result['summary']['failure_counts'], result_path=result['result_path'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = checkpoint = time.monotonic()
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), checks={})

    def record(name, passed, **detail):
        nonlocal checkpoint
        now = time.monotonic()
        report['checks'][name] = dict(passed=bool(passed),
            wall_since_previous_check_seconds=now-checkpoint, **detail)
        checkpoint = now
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(dict(check=name, **report['checks'][name])), flush=True)
        if not passed and name != 'execution_error':
            raise RuntimeError(f'ABI check failed: {name}')

    try:
        report.update(metadata())
        run_checks(record, args.output)
        report['gpu_after'] = gpu_observation()
    except Exception as exc:
        record('execution_error', False, error=f'{type(exc).__name__}: {exc}')
    report['passed'] = all(c['passed'] for c in report['checks'].values())
    report.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.monotonic()-started)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({'passed': report['passed'],
                      'checks': {k: v['passed'] for k, v in report['checks'].items()}}))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
