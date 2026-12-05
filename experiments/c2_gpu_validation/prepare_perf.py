"""Prepare standard workload inputs/answers on CPU before GPU occupancy."""
from pathlib import Path
import json
import numpy as np
from qkbench.tasks.c1c2.performance import build_answers

if __name__ == '__main__':
    folder = Path(__file__).resolve().parent / 'runs/perf_inputs'
    folder.mkdir(parents=True, exist_ok=False)
    metadata = []
    for m in (1, 64):
        seed = 3300 + m
        data = build_answers('c2', (m, 4096, 4096), seed, 66)
        np.savez_compressed(folder / f'm{m}.npz', **data)
        metadata.append({'M': m, 'N': 4096, 'K': 4096, 'seed': seed, 'calls': 66,
                         'reference': 'existing performance.build_answers: FP64 screen + 4 full exact samples, scalar oracle samples',
                         'exact_indices': data['exact_indices'].tolist()})
        print(f'CPU performance input ready: M={m}', flush=True)
    (folder / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
