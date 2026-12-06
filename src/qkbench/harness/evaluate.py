"""Parent-side numerical verdicts and CLI for file-based solutions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sys
import time
from .check import compare_output
from .environment import environment
from .feedback import feedback
from .sandbox import Session
from .audit import audit_flags
from .failures import exception_record, failure_source, combined_source, is_async_cuda_error
from .timing import summarize, score_timing


def record_failure(result, response):
    result.update(passed=False, **{key: response[key] for key in ('failure_category', 'failure_source', 'error') if key in response})
    if 'gpu_state' in response:
        result['gpu_state'] = (result.get('gpu_state') or {}) | response['gpu_state']


def stop_evaluation(record):
    # A device fault poisons the worker's CUDA context. Return its original
    # candidate failure instead of running more cases in the damaged context.
    return (record['failure_category'] == 'timeout' or record.get('failure_source') in ('infrastructure', 'unknown')
            or is_async_cuda_error(record.get('error', '')))


def run_case(session, task, case, measure=False, warmup=5, perf_reference_only=False):
    named = 'outputs' in case.static_spec
    if named and (case.performance or perf_reference_only):
        raise ValueError('Named outputs require exact task checks; performance bypass is unavailable')
    shape = {s['name']: s['shape'] for s in case.static_spec['outputs']} if named else case.static_spec['output_shape']
    result = {'name': case.name, 'tags': case.tags, 'shape': shape,
              'passed': False, 'failure_category': None, 'failure_source': None, 'checks': [], 'samples': []}
    if named:
        result['outputs'] = case.static_spec['outputs']
    alive = True
    process = getattr(session, 'process', None)
    exception_context = dict(device=getattr(session, 'device', 'cpu'), exclude_pids=(process.pid,) if process else ())
    try:
        prep = session.prepare(case.weights, case.static_spec, measure)
        if not prep['ok']:
            record_failure(result, prep)
            return result
        result['prepare'] = prep['timing']
        result['memory'] = prep.get('memory')
        result['configuration'] = prep.get('configuration')
        result['flush_bytes'] = prep['flush_bytes']
        result['device_warmup_ms'] = prep['device_warmup_ms']
        if prep['mutations']:
            result.update(failure_category='input_mutation', mutations=prep['mutations'])
            return result
        if measure:
            response, outputs = session.batch(case.inputs, warmup)
            if not response['ok']:
                record_failure(result, response)
                return result
            result['memory'] = response.get('memory')
            result['gpu_state'] = response.get('gpu_state')
            result['diagnostic'] = response.get('diagnostic')
            result['custom_kernel'] = (response.get('diagnostic') or {}).get('custom_kernel')
            result['calibration_empty_call_us'] = response['calibration_empty_call_us']
            result['first_run'] = response['timings'][0]
            result['samples'] = response['timings'][1+warmup:]
            result['verification'] = case.performance
            for index, (output, details) in enumerate(zip(outputs, response['checks'], strict=True)):
                check = (compare_output(output, output) if perf_reference_only and output.shape == tuple(case.static_spec['output_shape'])
                         else compare_output(output, case.expected[index], 4) if case.performance
                         else task.check(output, case.expected[index], case))
                if not perf_reference_only and index in case.exact_expected:
                    exact = task.check(output, case.exact_expected[index], case)
                    check['exact_check'] = exact
                    if not exact['passed']:
                        check.update(passed=False, failure_category=exact['failure_category'])
                check.update(details)
                if details['mutations']:
                    check.update(passed=False, failure_category='input_mutation')
                if details['stream_escape']:
                    check.update(passed=False, failure_category='stream_escape')
                result['checks'].append(check)
            result['failure_category'] = next((c['failure_category'] for c in result['checks'] if not c['passed']), None)
        else:
            for index, (inputs, expected) in enumerate(zip(case.inputs, case.expected, strict=True)):
                response, output = session.call(inputs)
                if not response['ok']:
                    record_failure(result, response)
                    return result
                check = task.check(output, expected, case)
                check['input_identities'] = response['input_identities']
                check['mutations'] = response['mutations']
                if response['mutations']:
                    check.update(passed=False, failure_category='input_mutation')
                result['checks'].append(check)
                if index == 0:
                    result['first_run'] = response['timing']
                if not check['passed']:
                    result['failure_category'] = check['failure_category']
                    return result
        result['passed'] = bool(result['checks']) and all(c['passed'] for c in result['checks'])
    except Exception as exc:
        alive = False
        record_failure(result, exception_record(exc, **exception_context))
    finally:
        if alive and not stop_evaluation(result):
            try:
                release = session.release()
                result['release_completed'] = release['ok']
                if not release['ok']:
                    record_failure(result, release)
            except Exception as exc:
                result['release_completed'] = False
                record_failure(result, exception_record(exc, **exception_context))
        if result['failure_category'] and not result['failure_source']:
            result['failure_source'] = failure_source(result['failure_category'], result.get('error', ''))
    if measure:
        result['timing'] = summarize(result['samples'])
        result['timing_method'] = {'warmup': warmup, 'samples': len(result['samples']),
                                  'cache': 'write 2x L2 before each sample', 'scope': 'current-stream events; stop then async host capture, join after loop',
                                  'wall_samples': 'null: queued calls have no individual synchronized wall time',
                                  'excluded': ['input staging', 'output allocation', 'hashing', 'L2 flush', 'output check']}
    return result


def evaluate(task, solution_path, split='dev', device='cuda', *, seed=None, timeout=120,
             measure=True, output_dir='results', warmup=5, samples=60, progress=False,
             workloads=None, perf_reference_only=False, cache_dir=None, include_baselines=False, audit_submission=False):
    started = time.perf_counter()
    if isinstance(task, str):
        if task == 'fp8_quant':
            from qkbench.tasks.fp8_quant.task import FP8QuantTask
            task = FP8QuantTask()
        else:
            from qkbench.tasks.c1c2.task import C1C2Task
            task = C1C2Task(task)
    if task.task_id == 'fp8_quant' and (str(device) != 'cpu' or perf_reference_only or workloads):
        raise ValueError('FP8 CPU stage does not support GPU, performance workloads or reference-only bypass')
    if split not in ('dev', 'hidden'):
        raise ValueError('split must be dev or hidden')
    if warmup < 0 or samples < 1:
        raise ValueError('warmup must be nonnegative and samples positive')
    seed = (secrets.randbits(32) if split == 'hidden' else 0) if seed is None else seed
    result = {'schema_version': 2, 'task': task.task_id, 'split': split, 'seed': seed,
              'perf_reference_only': perf_reference_only, 'solution': Path(solution_path).name, 'environment': environment(device), 'cases': [], 'workloads': []}
    result['audit_flags'] = audit_flags(Path(solution_path).read_text()) if audit_submission else []
    cases = []
    try:
        cases = [] if perf_reference_only else task.cases(split, seed)
        with ThreadPoolExecutor(max_workers=1) as answers, Session(solution_path, device, timeout, include_baselines=include_baselines) as session:
            workloads = (task.workloads() if workloads is None else list(workloads)) if measure and str(device).startswith('cuda') else []
            # Parent-only answer generation overlaps correctness/compilation.
            # Join ALL work before timing so CPU contention cannot distort run.
            pending = [answers.submit(task.workload_case, workload, seed, 1+warmup+samples,
                                      cache_dir=Path(output_dir)/'.cache' if cache_dir is None else Path(cache_dir)) for workload in workloads]
            for case in cases:
                record = run_case(session, task, case)
                result['cases'].append(record)
                if stop_evaluation(record):
                    break
            if measure and str(device).startswith('cuda') and all(c['passed'] for c in result['cases']):
                prepared = [future.result() for future in pending]
                for index, (workload, case) in enumerate(zip(workloads, prepared, strict=True), 1):
                    if progress:
                        print(f'Evaluating workload {index} in worker...', file=sys.stderr, flush=True)
                    record = run_case(session, task, case, True, warmup, perf_reference_only)
                    record['sol'] = task.sol(workload, result['environment']['device_profile'])
                    latency = record.get('timing', {}).get('gpu', {}).get('median_us')
                    score = (dict(failure_category=None, score_eligible=False, sol_ratio=None) if perf_reference_only
                             else score_timing(latency, record['sol']['lower_bound_us'], record['passed']))
                    if score['failure_category']:
                        record.update(passed=False, failure_category=score['failure_category'], failure_source='candidate')
                    record.update(score_eligible=score['score_eligible'], sol_ratio=score['sol_ratio'])
                    result['workloads'].append(record)
                    if stop_evaluation(record):
                        break
            for future in pending:
                if not future.cancel():
                    future.result()  # An oracle failure also invalidates a numerically failing candidate.
    except Exception as exc:
        result['cases'].append({'name': 'evaluation', 'shape': None, 'passed': False,
                                **exception_record(exc, device=device)})
    records = result['cases'] + result['workloads']
    result['failure_source'] = combined_source(records)
    result['summary'] = {'passed': len(result['cases']) == len(cases) and all(c['passed'] for c in records),
                         'cases': len(cases), 'passed_cases': sum(c['passed'] for c in result['cases']),
                         'failure_counts': dict(Counter(c['failure_category'] for c in records if c['failure_category']))}
    result['requires_manual_review'] = bool(result['summary']['passed'] and result['audit_flags'])
    if perf_reference_only:
        result['summary'].update(execution_passed=bool(result['workloads']) and result['summary']['passed'],
                                 passed=None, cases=None, passed_cases=None)
        for record in records:
            record.update(execution_passed=record['passed'], passed=None, perf_reference_only=True)
            for check in record.get('checks', []):
                check.update(execution_passed=check['passed'], passed=None)
                for key in ('max_ulps', 'max_absolute_error', 'error_locations'):
                    check.pop(key, None)
    flags = [w.get('custom_kernel') for w in result['workloads']]
    result['custom_kernel'] = (all(flags) if flags and all(f is not None for f in flags) else None)
    result['elapsed_seconds'] = time.perf_counter() - started
    directory = Path(output_dir)/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    directory.mkdir(parents=True)
    (directory/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    (directory/'feedback.txt').write_text(feedback(result)+'\n')
    result['result_path'] = str(directory/'result.json')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['c1', 'c2', 'fp8_quant'], required=True)
    parser.add_argument('--solution', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'hidden'], default='dev')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--include-baselines', action='store_true', help='Trusted baseline evaluations only')
    parser.add_argument('--no-timing', action='store_true')
    parser.add_argument('--perf-reference-only', action='store_true')
    parser.add_argument('--workload-m', type=int, nargs='+', help='M values; N=K=4096')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--feedback', choices=['minimal', 'standard'], default='standard')
    args = parser.parse_args()
    from qkbench.tasks.base import Workload
    result = evaluate(args.task, args.solution, args.split, args.device, seed=args.seed,
                      timeout=args.timeout, include_baselines=args.include_baselines, measure=not args.no_timing, output_dir=args.output, progress=True,
                      perf_reference_only=args.perf_reference_only,
                      workloads=None if args.workload_m is None else [Workload(m,4096,4096) for m in args.workload_m])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    print(feedback(result, args.feedback))
    return 0 if result['summary'].get('execution_passed', result['summary']['passed']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
