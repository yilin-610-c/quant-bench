"""Parent-only workload answers: vectorized screen and cached exact samples."""
import hashlib
import json
from pathlib import Path
import secrets
import tempfile
import numpy as np
from qkbench.tasks.base import Case
from . import reference, oracle
from .fixtures import random_pair
from .spec import Weight


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workload_case(task_id, workload, seed, calls, cache_dir):
    shape = [workload.m, workload.n, workload.k]
    identity = {'task': task_id, 'seed': seed, 'shape': shape, 'calls': calls,
                'reference_source_hash': source_hash(reference.__file__),
                'dependencies': [source_hash(Path(__file__).with_name(name)) for name in
                                 ('performance.py', 'fixtures.py', 'oracle.py', 'spec.py')]}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f'{key}.npz'
    hit = path.is_file()
    if hit:
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
    else:
        data = build_answers(task_id, shape, seed, calls)
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.npz', delete=False) as pending:
            np.savez(pending, **data)
            pending.flush()
            Path(pending.name).replace(path)
    return case_from_cache(task_id, shape, data, identity | {'cache_key': key, 'cache_hit': hit})


def build_answers(task_id, shape, seed, calls):
    m, n, k = shape
    weight = random_pair(shape, seed)[0].weight
    rng = np.random.default_rng(seed + 1)
    codes, scales, xs = [], [], []
    for _ in range(calls):
        x = rng.normal(0, 2, (m, k)).astype(np.float16)
        a, scale = reference.quantize(x)
        xs.append(x); codes.append(a); scales.append(scale)
    r = np.ascontiguousarray(reference.reconstruct(weight))
    # Legal INT8 operands at these sizes have exactly representable FP64 sums.
    # This is only the 4-ULP screen; exact dyadic rounding remains below.
    dots = np.concatenate(codes).astype(np.float64) @ r.astype(np.float64).T
    fast = (dots * np.concatenate(scales).astype(np.float64)[:, None]
            * weight.sW.astype(np.float64)[None, :]).astype(np.float32).reshape(calls, m, n)
    indices = sorted(secrets.SystemRandom().sample(range(calls - 1), min(3, calls - 1)) + [calls - 1])
    exact = []
    for i in indices:
        # Every product and partial sum is an integer within FP64's exact range;
        # reuse that exact dot, then retain reference's exact dyadic epilogue.
        dot = (dots.reshape(calls, m, n)[i].astype(np.int64) if k*127*128 < 2**53
               else reference.safe_integer_dot(codes[i], r))
        target = reference.exact_epilogue(dot, scales[i], weight.sW)
        rows, cols = rng.choice(m, min(m, 2), replace=False), rng.choice(n, min(n, 4), replace=False)
        small_w = Weight(*(v[cols].copy() for v in weight.arrays().values()))
        values = {'A': codes[i], 'sA': scales[i]} if task_id == 'c1' else {'X': xs[i]}
        np.testing.assert_array_equal(target[np.ix_(rows, cols)], oracle.evaluate(
            task_id.upper(), small_w, {name: value[rows].copy() for name, value in values.items()}))
        exact.append(target)
    values = {'A': np.stack(codes), 'sA': np.stack(scales)} if task_id == 'c1' else {'X': np.stack(xs)}
    return {**{f'weight/{k}': v for k, v in weight.arrays().items()},
            **{f'input/{k}': v for k, v in values.items()},
            'fast': fast, 'exact': np.stack(exact), 'exact_indices': np.array(indices)}


def case_from_cache(task_id, shape, data, metadata):
    m, n, k = shape
    weights = {key.split('/')[1]: v for key, v in data.items() if key.startswith('weight/')}
    inputs = [{key.split('/')[1]: v[i] for key, v in data.items() if key.startswith('input/')}
              for i in range(len(data['fast']))]
    indices = data['exact_indices'].tolist()
    return Case(f'workload-{m}-{n}-{k}', ['performance'], weights, inputs, list(data['fast']),
                {'task_id': task_id, 'M': m, 'N': n, 'K': k, 'output_shape': [m, n], 'output_dtype': 'float32'},
                exact_expected=dict(zip(indices, data['exact'], strict=True)),
                performance=metadata | {'exact_indices': indices, 'fast_max_ulps': 4, 'exact_max_ulps': 2})
