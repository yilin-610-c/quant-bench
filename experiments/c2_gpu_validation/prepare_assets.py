"""CPU-only: freeze inputs and derive an epilogue-only variant from existing code."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def prepare():
    source = ROOT / 'src/qkbench/baselines/c1c2/triton_w4_tuned_kernel.py'
    original = source.read_text()
    changed = original.replace('tl.float64', 'tl.float32')
    assert original != changed
    a, b = ast.parse(original), ast.parse(changed)
    modified = [x.name for x, y in zip(a.body, b.body)
                if isinstance(x, ast.FunctionDef) and ast.dump(x) != ast.dump(y)]
    assert modified == ['finish', 'gemv'], modified
    (HERE / '_generated_epilogue.py').write_text(changed)
    target = HERE / 'runs/inputs'
    target.mkdir(parents=True, exist_ok=False)
    manifest = {'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'epilogue_derivation': 'replace tl.float64 with tl.float32 only in finish and gemv', 'cases': []}
    for split in ('dev', 'validation'):
        old = ROOT / 'experiments/c2_policy_calibration/runs/cpu_v1' / split
        for case in json.loads((old / 'manifest.json').read_text())['cases']:
            with np.load(old / case['archive'], allow_pickle=False) as data:
                payload = {key: data[key] for key in ('X', 'w_qW', 'w_b', 'w_z', 'w_sW', 'reference', 'oracle',
                                                    'A__exact', 'sA__exact', 'Y__fp32_split2', 'Y__fp32_epilogue')}
            name = split + '__' + case['name']
            np.savez_compressed(target / (name + '.npz'), **payload)
            manifest['cases'].append({'name': name, 'shape': case['shape'], 'seed': case['seed'], 'family': case['family']})
    files = [source, ROOT / 'src/qkbench/baselines/c1c2/triton_w4_tuned.py',
             ROOT / 'src/qkbench/harness/timing.py', ROOT / 'src/qkbench/tasks/c1c2/reference.py',
             ROOT / 'src/qkbench/tasks/c1c2/oracle.py', *HERE.glob('*.py')]
    manifest['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Prepared {len(manifest["cases"])} cases; changed upstream functions: {modified}')


if __name__ == '__main__':
    prepare()
