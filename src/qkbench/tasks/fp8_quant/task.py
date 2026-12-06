"""FP8 CPU task and bitwise two-field verdicts (no performance bypass)."""
import numpy as np
from qkbench.tasks.base import Case
from . import oracle, reference
from .fixtures import fixtures
from .spec import CONTRACT, static_spec


def from_inputs(name, inputs):
    expected = [oracle.quantize(x['X']) for x in inputs]
    for values, answer in zip(inputs, expected, strict=True):
        actual = reference.quantize(values['X'])
        assert all(actual[k].tobytes() == v.tobytes() for k, v in answer.items())
    return Case(name, ['fp8_quant', 'bf16', 'bitwise'], {}, inputs, expected, static_spec(inputs[0]['X']))


class FP8QuantTask:
    task_id = 'fp8_quant'
    contract_path = task_path = CONTRACT

    def cases(self, split, seed):
        cases = [from_inputs(name, [{'X': x}]) for name, x in fixtures(split, seed)]
        x = cases[0].inputs[0]['X']
        return cases + [from_inputs('activation-x0-x1-x0', [{'X': x}, {'X': -x}, {'X': x.copy()}])]

    def check(self, output, expected, case):
        if case.performance:
            raise ValueError('FP8 performance cases are not supported in the CPU stage')
        details = {}
        result = dict(passed=False, failure_category='wrong_shape_dtype', max_ulps=None,
                      max_absolute_error=None, error_locations={'outputs': details})
        for name in expected.keys() | (output.keys() if isinstance(output, dict) else set()):
            actual = output.get(name) if isinstance(output, dict) else None
            target = expected.get(name)
            def layout(value):
                return dict(shape=list(value.shape), dtype=str(value.dtype)) if isinstance(value, np.ndarray) else None
            if target is None or layout(actual) != layout(target):
                details[name] = dict(count=1, first=dict(index=None, expected=layout(target), actual=layout(actual)))
        if details:
            return result
        for category in ('nonfinite', 'numerical_mismatch'):
            for name, target in expected.items():
                actual = output[name]
                a, e = (actual, target) if name == 'codes' else (actual.view(np.uint32), target.view(np.uint32))
                bad = ((actual == 127) | (actual == 255) if name == 'codes' else ~np.isfinite(actual)) if category == 'nonfinite' else a != e
                count = int(bad.sum())
                if count:
                    index = tuple(np.argwhere(bad)[0])
                    def value(bits):
                        return dict(value=int(bits), bits=f'0x{int(bits):02x}') if name == 'codes' else f'0x{int(bits):08x}'
                    details[name] = dict(count=count, first=dict(index=list(map(int, index)),
                                        expected=value(e[index]), actual=value(a[index])))
            if details:
                result['failure_category'] = category
                return result
        return result | dict(passed=True, failure_category=None)

    def workloads(self):
        return []
