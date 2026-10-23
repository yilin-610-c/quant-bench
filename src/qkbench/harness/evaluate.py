"""Parent-side numerical verdicts and CLI for file-based solutions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sys
from .environment import environment
from .feedback import feedback
from .sandbox import Session
from .timing import summarize, score_timing


def run_case(session, task, case, measure=False, warmup=5):
    result = {'name': case.name, 'tags': case.tags, 'shape': case.static_spec['output_shape'],
              'passed': False, 'failure_category': None, 'checks': [], 'samples': []}
    alive = True
    try:
        prep = session.prepare(case.weights, case.static_spec, measure)
        if not prep['ok']:
            result.update(failure_category=prep['failure_category'], error=prep['error'])
            return result
        result['prepare'] = prep['timing']
        result['flush_bytes'] = prep['flush_bytes']
        if prep['mutations']:
            result.update(failure_category='input_mutation', mutations=prep['mutations'])
            return result
        for index, (inputs, expected) in enumerate(zip(case.inputs, case.expected, strict=True)):
            response, output = session.call(inputs, evict=measure and index > warmup)
            if not response['ok']:
                result.update(failure_category=response['failure_category'], error=response['error'])
                return result
            check = task.check(output, expected, case)
            check['input_identities'] = response['input_identities']
            check['mutations'] = response['mutations']
            if response['mutations']:
                check.update(passed=False, failure_category='input_mutation')
            result['checks'].append(check)
            if index == 0:
                result['first_run'] = response['timing']
            if measure and index > warmup:
                result['samples'].append(response['timing'])
            if not check['passed']:
                result['failure_category'] = check['failure_category']
                return result
        result['passed'] = bool(result['checks'])
    except (TimeoutError, BrokenPipeError, RuntimeError) as exc:
        alive = False
        result.update(failure_category='timeout' if isinstance(exc, TimeoutError) else 'runtime_error', error=str(exc)[:2000])
    finally:
        if alive:
            try:
                release = session.release()
                result['release_completed'] = release['ok']
                if not release['ok']:
                    result.update(passed=False, failure_category='runtime_error', error=release['error'])
            except (TimeoutError, BrokenPipeError, RuntimeError) as exc:
                result.update(passed=False, release_completed=False,
                              failure_category='timeout' if isinstance(exc, TimeoutError) else 'runtime_error', error=str(exc)[:2000])
    if measure:
        result['timing'] = summarize(result['samples'])
        result['timing_method'] = {'warmup': warmup, 'samples': len(result['samples']),
                                  'cache': 'write 2x L2 before each sample', 'scope': 'complete run; all streams synchronized',
                                  'excluded': ['input staging', 'output allocation', 'hashing', 'L2 flush', 'output check']}
    return result


def evaluate(task, solution_path, split='dev', device='cuda', *, seed=None, timeout=120,
             measure=True, output_dir='results', warmup=5, samples=60, progress=False):
    if isinstance(task, str):
        from qkbench.tasks.c1c2.task import C1C2Task
        task = C1C2Task(task)
    if split not in ('dev', 'hidden'):
        raise ValueError('split must be dev or hidden')
    if warmup < 0 or samples < 1:
        raise ValueError('warmup must be nonnegative and samples positive')
    seed = (secrets.randbits(32) if split == 'hidden' else 0) if seed is None else seed
    result = {'schema_version': 1, 'task': task.task_id, 'split': split,
              'solution': Path(solution_path).name, 'environment': environment(device), 'cases': [], 'workloads': []}
    cases = task.cases(split, seed)  # Oracle disagreement is a harness error, never a candidate verdict.
    try:
        with Session(solution_path, device, timeout) as session:
            for case in cases:
                record = run_case(session, task, case)
                result['cases'].append(record)
                if record['failure_category'] == 'timeout':
                    break
            if measure and str(device).startswith('cuda') and all(c['passed'] for c in result['cases']):
                for index, workload in enumerate(task.workloads(), 1):
                    if progress:
                        print(f'Preparing workload {index} expectations in parent...', file=sys.stderr, flush=True)
                    case = task.workload_case(workload, seed, 1+warmup+samples)
                    if progress:
                        print(f'Evaluating workload {index} in worker...', file=sys.stderr, flush=True)
                    record = run_case(session, task, case, True, warmup)
                    record['sol'] = task.sol(workload, result['environment']['device_profile'])
                    latency = record.get('timing', {}).get('gpu', {}).get('median_us')
                    score = score_timing(latency, record['sol']['lower_bound_us'], record['passed'])
                    if score['failure_category']:
                        record.update(passed=False, failure_category=score['failure_category'])
                    record.update(score_eligible=score['score_eligible'], sol_ratio=score['sol_ratio'])
                    result['workloads'].append(record)
                    if record['failure_category'] == 'timeout':
                        break
    except (SyntaxError, ValueError, OSError) as exc:
        result['cases'].append({'name': 'solution-load', 'shape': None, 'passed': False,
                                'failure_category': 'build_error', 'error': str(exc)[:2000]})
    records = result['cases'] + result['workloads']
    result['summary'] = {'passed': len(result['cases']) == len(cases) and all(c['passed'] for c in records),
                         'cases': len(cases), 'passed_cases': sum(c['passed'] for c in result['cases']),
                         'failure_counts': dict(Counter(c['failure_category'] for c in records if c['failure_category']))}
    if split == 'hidden':
        # The API and saved JSON have the same privacy boundary as feedback.
        result['hidden_performance'] = {'workloads': len(result['workloads']),
                                       'sol_ratios': [c.get('sol_ratio') for c in result['workloads']]}
        result['cases'] = []; result['workloads'] = []
    else:
        result['seed'] = seed
    directory = Path(output_dir)/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    directory.mkdir(parents=True)
    (directory/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    (directory/'feedback.txt').write_text(feedback(result)+'\n')
    result['result_path'] = str(directory/'result.json')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['c1', 'c2'], required=True)
    parser.add_argument('--solution', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'hidden'], default='dev')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--no-timing', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--feedback', choices=['minimal', 'standard'], default='standard')
    args = parser.parse_args()
    result = evaluate(args.task, args.solution, args.split, args.device, seed=args.seed,
                      timeout=args.timeout, measure=not args.no_timing, output_dir=args.output, progress=True)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    print(feedback(result, args.feedback))
    return 0 if result['summary']['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
