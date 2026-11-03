"""Agent-facing feedback; hidden results never expose individual observations."""
import json


def feedback(result, level='standard'):
    if level not in ('minimal', 'standard'):
        raise ValueError('feedback level must be minimal or standard')
    summary = result['summary']
    if result.get('perf_reference_only'):
        return json.dumps({'mode': 'perf_reference_only', 'passed': None, 'score_eligible': False,
                           'execution_passed': summary['execution_passed'],
                           'failure_counts': summary['failure_counts']})
    if level == 'minimal':
        return json.dumps({'passed': summary['passed'], 'failure_categories': sorted(summary['failure_counts'])})
    if result['split'] == 'hidden':
        return json.dumps({'passed': summary['passed'], 'cases': summary['cases'],
                           'passed_cases': summary['passed_cases'], 'failure_counts': summary['failure_counts']}, ensure_ascii=False)
    lines = [f"{result['task']}: {'PASS' if summary['passed'] else 'FAIL'}"]
    for case in result['cases'] + result['workloads']:
        lines.append(f"{case['name']} {case['shape']}: {'PASS' if case['passed'] else 'FAIL'} {case.get('failure_category') or ''}")
        if case.get('error'):
            lines.append(case['error'][:2000])
        for check in case.get('checks', []):
            if not check['passed']:
                lines.append(json.dumps({k: check.get(k) for k in ('max_ulps', 'max_absolute_error', 'error_locations')}))
        if 'timing' in case:
            lines.append(f"run median/IQR (us): {case['timing']['gpu']}; SOL ratio: {case.get('sol_ratio')}")
    return '\n'.join(lines)


def failure_feedback(category, level='standard'):
    """Fixed public diagnostics for failures before a candidate can be evaluated."""
    return feedback(dict(task='submission', split='dev', summary=dict(passed=False,
        failure_counts={category:1}), cases=[dict(name='submission', shape=None,
        passed=False, failure_category=category)], workloads=[]), level)
