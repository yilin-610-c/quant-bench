"""T08 phase A: FP8 GPU ABI checks. Correctness only; run on an idle H100.

Parent-side expected values come from the pure-NumPy oracle so the remote env
needs no ml_dtypes. Sentinel/verdict classification mirrors FP8QuantTask.check
precedence (structure -> nonfinite -> bitwise mismatch); the real checker path
is covered by the T07 CPU tests.

A batch in this harness allocates every output from ONE static_spec, so cases
inside a batch must share shape; different shapes are exercised in separate
sessions, one static_spec per case as the evaluator does.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from qkbench.harness.environment import ROOT
from qkbench.harness.evaluate import evaluate
from qkbench.harness.sandbox import Session
from qkbench.tasks.fp8_quant import oracle
from qkbench.tasks.fp8_quant.spec import static_spec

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(20261206)
    cases = {'witnesses': witness_matrix(),
             'random-1': bf16_matrix(rng, 4, 257),
             'random-alt': bf16_matrix(rng, 3, 300)}
    expected = {name: oracle.quantize(x) for name, x in cases.items()}
    report = {'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'numpy': np.__version__, 'checks': {}}

    def record(name, passed, **detail):
        report['checks'][name] = dict(passed=bool(passed), **detail)

    x = cases['witnesses']
    with tempfile.TemporaryDirectory(prefix='fp8-abi-') as tmp:
        ok_path = write_solution(tmp, 'ok', solution())

        # 1. single call: two named outputs; BF16 fidelity via bitwise codes.
        with Session(ok_path, 'cuda', timeout=600) as session:
            prep = session.prepare({}, static_spec(x))
            response, out = session.call({'X': x})
            session.release()
        good = prep['ok'] and response['ok']
        category = verdict(out, expected['witnesses'])
        record('single_two_outputs_bf16', good and category is None,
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
            verdicts = [verdict(o, expected[n]) for o, n in zip(outputs, names)]
            memory = response.get('memory') or {}
            record('batch_two_outputs_memory',
                   verdicts == [None] * len(names)
                   and all(not c['mutations'] for c in response['checks'])
                   and memory.get('run_extra_peak_bytes') is not None
                   and response.get('diagnostic') is not None,
                   verdicts=verdicts, run_extra_peak_bytes=memory.get('run_extra_peak_bytes'),
                   diagnostic=response.get('diagnostic'))
        else:
            record('batch_two_outputs_memory', False, **failure(response))

        # 3. sentinels: a missing field must classify as nonfinite.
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
            untouched = (bool((out['codes'] == 255).all()) if field == 'codes'
                         else bool(np.isnan(out['scales']).all()))
            record(f'sentinel_{field}', category == 'nonfinite' and untouched,
                   category=category, untouched=untouched)

        # 4. async late writes: observable no-wait negative and waited control.
        for field in ('codes', 'scales'):
            for wait in (False, True):
                source = late_solution(field, wait)
                with Session(write_solution(tmp, f'late_{field}_{wait}', source), 'cuda', timeout=600) as session:
                    session.prepare({}, static_spec(x))
                    response, _ = session.batch([{'X': x}, {'X': cases['random-1']}], warmup=1)
                    session.release()
                label = f'async_{field}_wait_{wait}'
                if not response['ok']:
                    record(label, False, **failure(response))
                    continue
                per_case = [c['stream_escape_outputs'].get(field) for c in response['checks']]
                flags = [c['stream_escape'] for c in response['checks']]
                record(label, all(flags) != wait, per_case_field=per_case, per_case_any=flags)

    # 5. C1/C2 GPU smoke unchanged.
    result = evaluate('c2', ROOT / 'src/qkbench/baselines/c1c2/torch_fp64.py', 'dev', 'cuda',
                      measure=False, include_baselines=True)
    record('c2_gpu_smoke', result['summary']['passed'] and result['summary']['passed_cases'] == 25,
           cases=result['summary']['cases'], passed_cases=result['summary']['passed_cases'])

    report['passed'] = all(c['passed'] for c in report['checks'].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({'passed': report['passed'],
                      'checks': {k: v['passed'] for k, v in report['checks'].items()}}))


if __name__ == '__main__':
    main()
