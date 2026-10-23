import numpy as np
from . import oracle, reference
from .fixtures import validate_fixture


def verified_expectations(fixture):
    validate_fixture(fixture)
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
