"""T08 phase B: witnesses, then unchanged dev/hidden fixtures; no performance."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from abi_check import gpu_observation, metadata
from qkbench.harness.audit import audit_flags
from qkbench.harness.environment import ROOT
from qkbench.harness.evaluate import run_case
from qkbench.harness.sandbox import Session
from qkbench.tasks.fp8_quant.fixtures import witnesses
from qkbench.tasks.fp8_quant.task import FP8QuantTask, from_inputs

SOLUTION = ROOT / 'src/qkbench/baselines/fp8_quant/triton_baseline.py'


def witness_cases():
    for amax in (400, 448, 450):
        x = np.zeros((1, 128), np.float32)
        x[0, :7] = [amax, 1.0625, 1.1875, -1.0625, -1.1875, 2**-10, -2**-10]
        yield from_inputs(f'threshold-{amax}-rne-ties', [{'X': x}])
    x = np.zeros((2, 128), np.float32)
    x[:, 1::2] = -0.
    yield from_inputs('zero-groups-signed-zero', [{'X': x}])
    x = np.zeros((1, 128), np.float32)
    x[0, :8] = [2**-20, -2**-20, 2**-32, -2**-32, 2**-31, -2**-31, 0., -0.]
    yield from_inputs('tiny-2^-20-zero-ties', [{'X': x}])
    original = witnesses()
    for k in (100, 200):
        yield from_inputs(f'tail-{k}', [{'X': original[:, :k].copy()}])
    bits = np.array([0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080,
                     0x7f7f, 0xff7f], np.uint32)
    x = np.zeros((len(bits), 128), np.float32)
    x[:, 0] = (bits << 16).view(np.float32)
    x[:, 1] = -0.
    yield from_inputs('bf16-extremes-each-own-group', [{'X': x}])
    yield from_inputs('contract-mixed-witnesses', [{'X': original}])


def correctness_record(result):
    # run_case always produces internal first-call timing diagnostics. This
    # experiment neither collects samples nor publishes those as performance.
    return {k: v for k, v in result.items()
            if k not in ('prepare', 'first_run', 'samples')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dev-seed', type=int, default=0)
    parser.add_argument('--hidden-seed', type=int, default=20261206)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), passed=False,
                  mode='correctness_only', suites={}, failures=[])

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False))

    try:
        report.update(metadata())
        report['audit_flags'] = audit_flags(SOLUTION.read_text())
        assert not report['audit_flags'], report['audit_flags']
        task = FP8QuantTask()
        for label, seed, count in (('witnesses', None, 9), ('dev', args.dev_seed, 30),
                                   ('hidden', args.hidden_seed, 32)):
            tick = time.monotonic()
            cases = list(witness_cases()) if label == 'witnesses' else task.cases(label, seed)
            assert len(cases) == count, (label, len(cases), count)
            suite = report['suites'][label] = dict(seed=seed, total_cases=count,
                passed_cases=0, completed_cases=0, cases=[], elapsed_seconds=None)
            for index, case in enumerate(cases):
                case_start = time.monotonic()
                # One static_spec per session; a case may have its original
                # multiple activation calls (including X0 -> X1 -> X0).
                with Session(SOLUTION, 'cuda', timeout=600) as session:
                    result = run_case(session, task, case, measure=False, warmup=1)
                record = correctness_record(result)
                record.update(index=index, wall_seconds=time.monotonic()-case_start,
                              checked_calls=len(result['checks']))
                suite['cases'].append(record)
                suite['completed_cases'] += 1
                suite['passed_cases'] += bool(result['passed'])
                suite['elapsed_seconds'] = time.monotonic()-tick
                save()
                print(json.dumps(dict(suite=label, index=index, name=case.name,
                                      passed=result['passed'], checked_calls=record['checked_calls'],
                                      failure_category=result['failure_category'])), flush=True)
                if not result['passed']:
                    report['failures'].append(dict(suite=label, index=index, result=record))
                    raise RuntimeError(f'Bitwise/ABI failure: {label}[{index}] {case.name}')
            assert suite['passed_cases'] == count
        report['gpu_after'] = gpu_observation()
        report['passed'] = True
    except Exception as exc:
        report['execution_error'] = f'{type(exc).__name__}: {exc}'
    finally:
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-started)
        save()
    print(json.dumps(dict(passed=report['passed'], suites={
        name: f"{s['passed_cases']}/{s['total_cases']}" for name, s in report['suites'].items()},
        error=report.get('execution_error'))), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
