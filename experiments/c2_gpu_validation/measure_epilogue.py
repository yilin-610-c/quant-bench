"""Conditional baseline/FP32 epilogue timing through the unchanged harness Timer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
import torch
from paths import baseline, run_path
from replay_gpu import available, ensure_uncontended, save_compiled, save_json, device_hashes
from qkbench.harness.check import compare_output
from qkbench.harness.gpu_state import preflight, snapshot, rejection_reasons
from qkbench.harness.timing import Timer, summarize


def main(inputs, replay, output):
    prior = json.loads((replay / 'result.json').read_text())
    assert prior['status'] == 'complete' and len(prior['cases']) == 29
    assert all(c['paths'][n]['pass']['ulp2'] for c in prior['cases'] for n in ('baseline', 'fp32_epilogue'))
    assert all(c['paths']['fp32_epilogue']['matches_cpu_bits'] for c in prior['cases'])
    remaining = 1800 - prior['gpu_session_seconds']
    assert remaining >= 120, 'Insufficient total GPU budget'
    output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'checking_availability', 'environment': prior['environment'],
        'base_commit': prior['source_manifest']['base_commit'], 'score_eligible': False, 'sol_ratio': None,
        'prior_gpu_seconds': prior['gpu_session_seconds'], 'runs': [],
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        'timing_method': {'implementation': 'qkbench.harness.timing.Timer.batch', 'rounds': 3,
            'warmup': 5, 'steady_samples': 60, 'first_run_separate': True, 'device_warmup_ms': 200,
            'l2_flush': '2*device L2 before each call, outside events', 'boundary': 'complete C2 run',
            'order': 'baseline/fp32, fp32/baseline, baseline/fp32', 'inputs': '66 distinct fixed activations reused across paths and rounds'}}
    started = None
    try:
        state['idle_before_cuda'] = available()
        started = time.monotonic()
        state['started_utc'] = datetime.now(timezone.utc).isoformat()
        signal.alarm(int(remaining))
        state['preflight'] = preflight()
        for m in (1, 64):
            with np.load(inputs / f'm{m}.npz', allow_pickle=False) as a:
                data = {k: a[k] for k in a.files}
            wg = {k.split('/')[1]: torch.from_numpy(v.copy()).cuda() for k, v in data.items() if k.startswith('weight/')}
            xs = [{'X': torch.from_numpy(x.copy()).cuda()} for x in data['input/X']]
            expected_hashes = [device_hashes(wg, x['X']) for x in xs]
            exact_indices = data['exact_indices'].tolist()
            for round_id in range(3):
                ensure_uncontended()
                ctx = baseline.prepare(wg, {'task_id': 'c2', 'M': m, 'N': 4096, 'K': 4096})
                options = baseline.configuration(ctx)
                order = ('baseline', 'fp32_epilogue') if round_id % 2 == 0 else ('fp32_epilogue', 'baseline')
                for name in order:
                    before = ensure_uncontended()
                    outputs = [torch.full((m, 4096), float('nan'), device='cuda', dtype=torch.float32) for _ in xs]
                    # Compile using a synthetic zero activation, outside the measured run.
                    kernels = run_path(ctx, {'X': torch.zeros_like(xs[0]['X'])}, outputs[0], name, capture=True)
                    compiled = save_compiled(output / 'compiled', kernels)
                    outputs[0].fill_(float('nan'))
                    timer = Timer('cuda', measure=True)
                    samples, captures, empty = timer.batch(lambda values, out: run_path(ctx, values, out, name), xs, outputs, 5)
                    after = snapshot()
                    checks, ys = [], []
                    for i, (capture, tensor) in enumerate(zip(captures, outputs)):
                        y = tensor.cpu().numpy().copy()
                        stream_ok = np.array_equal(capture.numpy(), y)
                        intact = device_hashes(wg, xs[i]['X']) == expected_hashes[i]
                        target = data['exact'][exact_indices.index(i)] if i in exact_indices else data['fast'][i]
                        check = compare_output(y, target, 2 if i in exact_indices else 4)
                        check.update(reference_kind='exact' if i in exact_indices else 'fp64_screen',
                                     input_intact=intact, stream_complete=stream_ok)
                        check['passed'] = check['passed'] and intact and stream_ok
                        checks.append(check)
                        ys.append(y)
                    archive = f'm{m}_r{round_id}_{name}.npz'
                    np.savez_compressed(output / archive, Y=np.stack(ys))
                    record = {'M': m, 'N': 4096, 'K': 4096, 'round': round_id, 'path': name,
                        'configuration': options, 'samples': samples[6:], 'summary': summarize(samples[6:]),
                        'first_run': samples[0], 'warmup': samples[1:6], 'empty_call_us': empty,
                        'before': before, 'after': after, 'state_rejections': rejection_reasons(after),
                        'checks': checks, 'correctness_pass': all(c['passed'] for c in checks),
                        'archive': archive, 'inputs_reference': f'../perf_inputs/m{m}.npz', 'compiled': compiled,
                        'score_eligible': False, 'sol_ratio': None}
                    state['runs'].append(record)
                    state['status'] = 'measuring'
                    save_json(output / 'result.json', state)
                    print(f'M={m} round={round_id} {name}: {record["summary"]["gpu"]}, checks={record["correctness_pass"]}', flush=True)
                    if record['state_rejections']:
                        raise RuntimeError('GPU state invalid after timing; stop, keep diagnostic data')
                    del outputs, captures, ys, timer
                baseline.release(ctx)
            del wg, xs
        state['status'] = 'complete'
    except Exception as error:
        state['status'] = 'stopped'
        state['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        state['gpu_session_seconds'] = time.monotonic() - started if started is not None else 0
        state['total_gpu_session_seconds'] = prior['gpu_session_seconds'] + state['gpu_session_seconds']
        save_json(output / 'result.json', state)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--replay', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    main(a.inputs, a.replay, a.output)
