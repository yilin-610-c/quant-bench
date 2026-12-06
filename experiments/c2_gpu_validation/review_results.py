"""Recompute saved GPU numerical checks on CPU and summarize measured rounds."""
import json
from pathlib import Path
import numpy as np
from analyze import analyze
from qkbench.harness.check import compare_output
from qkbench.tasks.c1c2 import reference
from qkbench.tasks.c1c2.spec import Weight


def review(root):
    replay = json.loads((root / 'replay/result.json').read_text())
    names = ('baseline', 'fp32_epilogue', 'int32_split2', 'fp32_split2')
    summary = {n: {'cases': 0, 'ulp2_pass': 0, 'max_ulp': 0, 'max_abs': 0, 'histogram': {}} for n in names}
    for case in replay['cases']:
        with np.load(root / 'replay' / (case['name'] + '.npz'), allow_pickle=False) as data:
            w = Weight(*(data['w_' + k] for k in ('qW', 'b', 'z', 'sW')))
            a, scale = reference.quantize(data['X'])
            r = reference.reconstruct(w)
            np.testing.assert_array_equal(reference.c2(w, data['X']).view(np.uint32), data['reference'].view(np.uint32))
            cut = ((w.k // 128 + 1) // 2) * 128
            for part, (lo, hi) in enumerate(((0, cut), (cut, w.k))):
                target = reference.safe_integer_dot(a[:, lo:hi], r[:, lo:hi]) if lo < hi else np.zeros_like(data['reference'], dtype=np.int64)
                for name in ('int32_split2', 'fp32_split2'):
                    np.testing.assert_array_equal(data['parts__' + name][part], target)
            for name in names:
                check = analyze(data['Y__' + name], data['reference'])
                saved = case['paths'][name]
                assert check['pass'] == saved['pass'] and check['metrics'] == saved['metrics']
                s, metrics = summary[name], check['metrics']
                s['cases'] += 1
                s['ulp2_pass'] += check['pass']['ulp2']
                s['max_ulp'] = max(s['max_ulp'], metrics['max_ulp'])
                s['max_abs'] = max(s['max_abs'], metrics['max_abs'])
                for key, count in metrics['ulp_histogram'].items():
                    s['histogram'][key] = s['histogram'].get(key, 0) + count
    perf = json.loads((root / 'performance/result.json').read_text())
    timings, checked = [], 0
    for m in (1, 64):
        with np.load(root / 'perf_inputs' / f'm{m}.npz', allow_pickle=False) as targets:
            exact_indices = targets['exact_indices'].tolist()
            fast, exact = targets['fast'], targets['exact']
            selected = [r for r in perf['runs'] if r['M'] == m]
            for run in selected:
                with np.load(root / 'performance' / run['archive'], allow_pickle=False) as outputs:
                    for i, y in enumerate(outputs['Y']):
                        target = exact[exact_indices.index(i)] if i in exact_indices else fast[i]
                        check = compare_output(y, target, 2 if i in exact_indices else 4)
                        assert all(check[k] == run['checks'][i][k] for k in check)
                        checked += 1
            values = {n: [r['summary']['gpu']['median_us'] for r in selected if r['path'] == n] for n in names[:2]}
            times = {n: {'round_medians_us': v, 'median_us': float(np.median(v)), 'min_us': min(v), 'max_us': max(v)} for n, v in values.items()}
            times['M'] = m
            times['baseline_over_fp32_ratio'] = times['baseline']['median_us'] / times['fp32_epilogue']['median_us']
            times['paired_latency_reduction_percent'] = [100*(a-b)/a for a,b in zip(values['baseline'], values['fp32_epilogue'])]
            timings.append(times)
    report = {'replayed_numerical_checks': len(replay['cases']) * 4, 'replayed_performance_checks': checked,
              'integer_partials_independently_verified': True, 'numerical': summary, 'timings': timings,
              'fp32_split2_performance': None,
              'fp32_split2_performance_reason': 'Diagnostic only: no established benefit over the identical INT32 split reduction; not timed',
              'total_gpu_session_seconds': perf['total_gpu_session_seconds'],
              'all_performance_checks_pass': all(r['correctness_pass'] for r in perf['runs']),
              'all_performance_gpu_states_valid': all(not r['state_rejections'] for r in perf['runs'])}
    (root / 'verified_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    review(Path(__file__).resolve().parent / 'runs')
