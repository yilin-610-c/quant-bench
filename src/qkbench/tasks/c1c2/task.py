"""C1/C2 adapters: fixed semantics, reproducible dev and fresh hidden cases."""
import copy
from pathlib import Path
import numpy as np
from qkbench.tasks.base import Case, Workload
from qkbench.harness.check import compare_output
from . import reference, oracle
from .spec import CONTRACT, Weight, POLICY
from .fixtures import diagnostic_fixtures, random_pair, Fixture
from .int8_cases import positive_cases, lifecycle_cases, extra_witness_cases
from .expectations import verified_expectations


def from_fixture(f):
    expected = verified_expectations(f)
    a = f.calls[0]['A' if f.task == 'C1' else 'X']
    tags = ['packed_w4', 'nibble_order', 'outer_scale']
    if f.weight.k > 128:
        tags.append('group_boundary')
    if f.task == 'C2':
        tags.append('dynamic_a8')
        if 'tie' in f.name:
            tags.append('a8_tie')
        if any(np.any(np.all(call['X'] == 0, axis=1)) for call in f.calls):
            tags.append('zero_row')
    if 'subnormal' in f.name:
        tags.append('subnormal')
    if len(f.calls) > 1:
        tags.append('activation_reuse')
    return Case(f.name, tags, f.weight.arrays(), f.calls, expected,
                {'task_id': f.task.lower(), 'M': a.shape[0], 'N': f.weight.n, 'K': f.weight.k,
                 'output_shape': [a.shape[0], f.weight.n], 'output_dtype': 'float32'})


class C1C2Task:
    contract_path = CONTRACT

    def __init__(self, task_id):
        if task_id not in ('c1', 'c2'):
            raise ValueError(f'Unknown task: {task_id}')
        self.task_id = task_id
        self.task_path = Path(__file__).with_name(f'{task_id}.md')

    def cases(self, split, seed):
        if split not in ('dev', 'hidden'):
            raise ValueError(f'Unknown split: {split}')
        if split == 'dev':
            fixtures = positive_cases() + lifecycle_cases() + extra_witness_cases()
            if seed:
                fixtures = [random_pair((f.calls[0]['A' if f.task == 'C1' else 'X'].shape[0],
                                         f.weight.n, f.weight.k), seed + f.seed)[0 if f.task == 'C1' else 1]
                            if f.seed is not None else f for f in fixtures]
        else:
            rng = np.random.default_rng(seed)
            fixtures = [f for shape in [(2, 7, 128), (5, 9, 384), (17, 33, 768)]
                        for f in random_pair(shape, int(rng.integers(0, 2**32)))]
            # Preserve targeted bugs while randomizing weights/scales for hidden.
            witnesses = [f for f in diagnostic_fixtures() if f.seed is None]
            for f in witnesses:
                f.weight.sW *= np.float32(rng.choice([0.5, 1, 2]))
                f.hardcoded = None
            fixtures += witnesses
        selected = [f for f in fixtures if f.task.lower() == self.task_id]
        # A fresh context with X0 -> X1 -> X0 tests reuse at the same buffer address.
        sequence = copy.deepcopy(next(f for f in selected if f.name.startswith('random-')))
        first = sequence.calls[0]
        second = {k: v.copy() for k, v in first.items()}
        key = 'A' if self.task_id == 'c1' else 'X'
        second[key] = -second[key]
        sequence.calls = [first, second, {k: v.copy() for k, v in first.items()}]
        sequence.name = 'activation-x0-x1-x0'
        sequence.hardcoded = None
        return [from_fixture(f) for f in selected + [sequence]]

    def check(self, output, expected, case):
        return compare_output(output, expected, POLICY['max_output_ulps'])

    def workloads(self):
        return [Workload(m, 4096, 4096) for m in (1, 64)]

    def workload_case(self, workload, seed, calls=66):
        """Full reference outputs; independently check a random output subset.

        Large timing workloads are separate from full-oracle correctness cases.
        Oracle sampling bounds scalar Python cost without changing its math.
        """
        m, n, k = workload.m, workload.n, workload.k
        f = random_pair((m, n, k), seed)[0 if self.task_id == 'c1' else 1]
        rng = np.random.default_rng(seed + 1)
        # Advanced-index reconstruction can be column-major; contiguous rows
        # avoid strided integer dot products without changing any arithmetic.
        r = np.ascontiguousarray(reference.reconstruct(f.weight))
        inputs, targets = [], []
        for i in range(calls):
            x = rng.normal(0, 2, (m, k)).astype(np.float16)
            a, scale = reference.quantize(x)
            values = {'A': a, 'sA': scale} if self.task_id == 'c1' else {'X': x}
            target = reference.exact_epilogue(reference.safe_integer_dot(a, r), scale, f.weight.sW)
            # Private random rows/channels, never delivered to the child.
            rows = rng.choice(m, min(m, 2), replace=False)
            cols = rng.choice(n, min(n, 4), replace=False)
            small_w = Weight(*(v[cols].copy() for v in f.weight.arrays().values()))
            small_inputs = {name: value[rows].copy() for name, value in values.items()}
            np.testing.assert_array_equal(target[np.ix_(rows, cols)],
                                          oracle.evaluate(self.task_id.upper(), small_w, small_inputs))
            inputs.append(values)
            targets.append(target)
        return Case(f'workload-{m}-{n}-{k}', ['performance'], f.weight.arrays(), inputs, targets,
                    {'task_id': self.task_id, 'M': m, 'N': n, 'K': k,
                     'output_shape': [m, n], 'output_dtype': 'float32'})

    def sol(self, workload, device):
        m, n, k = workload.m, workload.n, workload.k
        weights = n*k//2 + 2*n*k//128 + 4*n
        inputs = m*k + 4*m if self.task_id == 'c1' else 2*m*k
        count = weights + inputs + 4*m*n
        flops = 2*m*n*k
        bound = None if device is None else max(count/device['bandwidth_bytes_s'],
                                                flops/device['dense_int8_ops_s'])*1e6
        return {'bytes': count, 'flops': flops, 'lower_bound_us': bound}
