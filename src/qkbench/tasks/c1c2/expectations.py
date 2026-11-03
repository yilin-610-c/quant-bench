import numpy as np
from . import oracle, reference
from .fixtures import validate_fixture
from .spec import Weight


def verified_expectations(fixture, *, sample_oracle=False):
    validate_fixture(fixture)
    if sample_oracle:
        # Only the new large stress fixture opts in. As for performance
        # workloads, compute full reference answers and independently check
        # sampled output rows/columns, retaining the entire K reduction.
        rng = np.random.default_rng(fixture.seed)
        expected = []
        for inputs in fixture.calls:
            target = reference.evaluate(fixture.task, fixture.weight, inputs)
            rows = rng.choice(target.shape[0], min(2, target.shape[0]), replace=False)
            cols = rng.choice(target.shape[1], min(4, target.shape[1]), replace=False)
            small_w = Weight(*(v[cols].copy() for v in fixture.weight.arrays().values()))
            independent = oracle.evaluate(fixture.task, small_w, {k:v[rows].copy() for k,v in inputs.items()})
            np.testing.assert_array_equal(target[np.ix_(rows, cols)], independent)
            expected.append(target)
        return expected
    # Compare reconstruction and quantization independently, not only final Y.
    np.testing.assert_array_equal(reference.reconstruct(fixture.weight), oracle.reconstruction_scalar(fixture.weight))
    expected = []
    for i, inputs in enumerate(fixture.calls):
        if fixture.task == "C2":
            ar, sr = reference.quantize(inputs["X"])
            ao, so = oracle.quantize_scalar(inputs["X"])
            np.testing.assert_array_equal(ar, ao)
            np.testing.assert_array_equal(sr.view(np.uint32), so.view(np.uint32))
        target = reference.evaluate(fixture.task, fixture.weight, inputs)
        independent = oracle.evaluate(fixture.task, fixture.weight, inputs)
        np.testing.assert_array_equal(target, independent)
        if fixture.hardcoded is not None:
            np.testing.assert_array_equal(target, fixture.hardcoded[i])
        expected.append(target)
    return expected
