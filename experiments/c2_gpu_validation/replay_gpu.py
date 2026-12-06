"""One-device bounded replay. No official scores; reuse existing numerical analysis."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import time
import numpy as np
import torch
import triton
from analyze import analyze
from paths import baseline, prepare_split, run_path
from qkbench.harness.gpu_state import inventory, idle, snapshot, preflight, rejection_reasons
from qkbench.tasks.c1c2.spec import Weight, validate_inputs, buffer_hash

NAMES = ('baseline', 'fp32_epilogue', 'int32_split2', 'fp32_split2')


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def weights(data):
    return Weight(*(data['w_' + key].copy() for key in ('qW', 'b', 'z', 'sW')))


def host_hashes(w, x):
    return {key: buffer_hash(a) for key, a in {**w.arrays(), 'X': x}.items()}


def device_hashes(w, x):
    return {key: buffer_hash(a.cpu().numpy()) for key, a in {**w, 'X': x}.items()}


def available():
    states = inventory(subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True))
    chosen = int(os.environ['CUDA_VISIBLE_DEVICES'])
    if not idle(states[chosen]):
        raise RuntimeError('Selected GPU is not idle; stop without waiting or taking another device')
    return states[chosen]


def ensure_uncontended():
    state = snapshot()
    if state['status'] != 'ok' or state['other_compute_processes'] != 0:
        raise RuntimeError('GPU observation unavailable or another process appeared; stopping')
    return state


def save_compiled(folder, kernels):
    names = []
    folder.mkdir(exist_ok=True)
    for kernel in kernels:
        name = kernel.name + '_' + str(kernel.hash)[:12]
        names.append(name)
        for kind in ('ptx', 'ttir', 'llir', 'cubin'):
            path = folder / (name + '.' + kind)
            if kind in kernel.asm and not path.exists():
                value = kernel.asm[kind]
                path.write_bytes(value if isinstance(value, bytes) else value.encode())
    return names


def replay_case(case, source, output):
    with np.load(source / (case['name'] + '.npz'), allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    w, x = weights(data), data['X']
    validate_inputs('C2', w, {'X': x})
    original = host_hashes(w, x)
    wg = {key: torch.from_numpy(a.copy()).cuda() for key, a in w.arrays().items()}
    xg = torch.from_numpy(x.copy()).cuda()
    m, n, k = case['shape']
    ctx = baseline.prepare(wg, {'task_id': 'c2', 'M': m, 'N': n, 'K': k})
    split = prepare_split(wg, (m, n, k))
    assert device_hashes(wg, xg) == original
    record = {'name': case['name'], 'shape': case['shape'], 'configuration': baseline.configuration(ctx), 'paths': {}}
    for name in NAMES:
        y = torch.full((m, n), float('nan'), device='cuda', dtype=torch.float32)
        context = split if name.endswith('split2') else ctx
        kernels = run_path(context, {'X': xg}, y, name, capture=True)
        torch.cuda.synchronize()
        actual = y.cpu().numpy().copy()
        integrity = device_hashes(wg, xg) == original
        result = analyze(actual, data['reference'], integrity)
        result['compiled'] = save_compiled(output / 'compiled', kernels)
        data['Y__' + name] = actual
        if name.endswith('split2'):
            data['parts__' + name] = split['parts'].cpu().numpy().copy()
            result['A_equal'] = bool(np.array_equal(split['a'].cpu().numpy(), data['A__exact']))
            result['scale_bits_equal'] = bool(np.array_equal(split['sa'].cpu().numpy().view(np.uint32), data['sA__exact'].view(np.uint32)))
            assert result['A_equal'] and result['scale_bits_equal']
        if name in ('fp32_epilogue', 'fp32_split2'):
            # Preserve the CPU predictions separately from the actual GPU outputs.
            with np.load(source / (case['name'] + '.npz'), allow_pickle=False) as archive:
                prediction = archive['Y__' + name]
            data['cpu_Y__' + name] = prediction
            result['matches_cpu_bits'] = bool(np.array_equal(actual.view(np.uint32), prediction.view(np.uint32)))
        record['paths'][name] = result
    # Check capture-mode baseline launch agrees with the unchanged upstream ABI.
    baseline.run(ctx, {'X': xg}, y)
    np.testing.assert_array_equal(y.cpu().numpy().view(np.uint32), data['Y__baseline'].view(np.uint32))
    np.savez_compressed(output / (case['name'] + '.npz'), **data)
    baseline.release(ctx)
    return record


def main(source, output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source / 'manifest.json').read_text())
    state = {'source_manifest': manifest, 'status': 'checking_availability', 'cases': [], 'performance': None}
    save_json(output / 'result.json', state)
    started = None
    try:
        state['idle_before_cuda'] = available()
        started = time.monotonic()
        state['started_utc'] = datetime.now(timezone.utc).isoformat()
        signal.alarm(1800)
        state['preflight'] = preflight()
        state['environment'] = {'python': platform.python_version(), 'numpy': np.__version__,
            'torch': torch.__version__, 'triton': triton.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()),
            'driver': subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines()[0]}
        smoke = ['dev__cancellation_residual', 'dev__cancellation_near_zero', 'dev__random_1101', 'dev__random_1102']
        ordered = sorted(manifest['cases'], key=lambda c: smoke.index(c['name']) if c['name'] in smoke else len(smoke))
        for i, case in enumerate(ordered):
            ensure_uncontended()
            record = replay_case(case, source, output)
            state['cases'].append(record)
            state['status'] = 'smoke' if i < len(smoke) else 'expanded_replay'
            save_json(output / 'result.json', state)
            print(case['name'], {n: r['metrics']['max_ulp'] for n, r in record['paths'].items()}, flush=True)
            if i == len(smoke) - 1:
                assert all(c['paths']['baseline']['pass']['ulp2'] and c['paths']['int32_split2']['pass']['ulp2'] for c in state['cases'])
                assert state['cases'][0]['paths']['fp32_split2']['metrics']['max_ulp'] == 1024
        state['status'] = 'complete'
    except Exception as error:
        state['status'] = 'stopped'
        state['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        state['gpu_session_seconds'] = time.monotonic() - started if started is not None else 0
        if started is not None:
            state['after'] = snapshot()
        save_json(output / 'result.json', state)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    main(args.inputs, args.output)
