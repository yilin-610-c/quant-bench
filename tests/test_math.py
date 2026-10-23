from fractions import Fraction
import numpy as np
import pytest
from qkbench.tasks.c1c2 import oracle, reference
from qkbench.tasks.c1c2.fixtures import (SHAPES, SEEDS, random_pair, group_witness, zero_witness,
    a8_witness, boundary_witness, insensitive_control, weight_from_codes)
from qkbench.tasks.c1c2.expectations import verified_expectations
from qkbench.tasks.c1c2.spec import InvalidInput, validate_inputs


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", SEEDS)
def test_random_pairs_against_independent_oracle(shape, seed):
    f1, f2 = random_pair(shape, seed)
    y1 = verified_expectations(f1)[0]
    y2 = verified_expectations(f2)[0]
    np.testing.assert_array_equal(y1, y2)


@pytest.mark.parametrize("fixture", [group_witness(), zero_witness(), a8_witness(), a8_witness(True),
    boundary_witness(), boundary_witness(16, 8, 15, 112), insensitive_control("C2")])
def test_handworked_expected_values(fixture):
    for actual, hardcoded in zip(verified_expectations(fixture), fixture.hardcoded, strict=True):
        np.testing.assert_array_equal(actual, hardcoded)


def test_nibble_bytes_and_group_boundary():
    w = group_witness().weight
    assert int(w.qW[0, 0]) == 0x12
    assert int(w.qW[0, 64]) == 0x34
    assert int(a8_witness().weight.qW[0, 0]) == 0x98
    q = reference.unpack(w)
    assert list(q[0, [0, 1, 127, 128, 129]]) == [2, 1, 1, 4, 3]


def test_quantizer_signed_ties_zero_rows_and_fp16_subnormal():
    x = np.zeros((3, 128), np.float16)
    x[0, :5] = [127, 0.5, 1.5, -0.5, -1.5]
    x[1, 0] = np.nextafter(np.float16(0), np.float16(1))
    a, s = reference.quantize(x)
    ao, so = oracle.quantize_scalar(x)
    assert a[0, :5].tolist() == [127, 0, 2, 0, -2]
    assert a[1, 0] == 127 and s[1] > 0
    assert s[2] == 1 and np.all(a[2] == 0)
    np.testing.assert_array_equal(a, ao)
    np.testing.assert_array_equal(s.view(np.uint32), so.view(np.uint32))


@pytest.mark.parametrize("integer,exponent", [(1, -150), (3, -150), (-3, -150),
    ((1 << 24) - 1, -150), ((1 << 24) - 1, 104),
    ((1 << 80) + (1 << 56) + 1, -80)])
def test_exact_dyadic_rounding_normal_subnormal_and_ties(integer, exponent):
    rational = Fraction(integer) * (Fraction(2) ** exponent)
    assert reference.round_dyadic_bits(integer, exponent) == oracle.round_fraction_bits(rational)


def test_double_rounding_is_not_exact_oracle():
    p = (1 << 80) + (1 << 56) + 1
    exact = reference.round_dyadic_bits(p, -80)
    via_double = np.asarray(np.float32(float(p) * 2.0**-80)).view(np.uint32).item()
    assert exact == 0x3f800001
    assert via_double == 0x3f800000


def test_epilogue_scale_broadcast_and_underflow():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    dot = np.array([[1, 3, -3], [1, 2, 4]], np.int64)
    sA = np.array([tiny, 0.5], np.float32)
    sW = np.array([0.5, 1, 2], np.float32)
    out = reference.exact_epilogue(dot, sA, sW)
    for m in range(2):
        for n in range(3):
            f = Fraction.from_float(float(sA[m])) * Fraction.from_float(float(sW[n])) * int(dot[m, n])
            assert out.view(np.uint32)[m, n] == oracle.round_fraction_bits(f)


def test_int64_overflow_guard_falls_back_to_python_integer():
    a = np.array([[1 << 62]], np.int64)
    r = np.array([[4]], np.int64)
    assert reference.safe_integer_dot(a, r)[0, 0] == 1 << 64


@pytest.mark.parametrize("fault", ["b_zero", "zero_high_bits", "r_overflow", "A_minus128", "scale_zero",
    "scale_nan", "X_inf", "wrong_dtype", "noncontiguous", "overlap"])
def test_invalid_inputs_rejected(fault):
    f = boundary_witness()
    inputs = f.calls[0]
    task = "C1"
    if fault == "b_zero": f.weight.b[0, 0] = 0
    elif fault == "zero_high_bits": f.weight.z[0, 0] = 16
    elif fault == "r_overflow": f.weight.qW[0, 0] = 0x12
    elif fault == "A_minus128": inputs["A"][0, 0] = -128
    elif fault == "scale_zero": inputs["sA"][0] = 0
    elif fault == "scale_nan": f.weight.sW[0] = np.nan
    elif fault == "X_inf":
        task = "C2"; inputs = {"X": np.zeros((1, 128), np.float16)}; inputs["X"][0, 0] = np.inf
    elif fault == "wrong_dtype": inputs["A"] = inputs["A"].astype(np.int16)
    elif fault == "noncontiguous": inputs["A"] = np.zeros((1, 256), np.int8)[:, ::2]
    elif fault == "overlap": inputs["sA"] = f.weight.sW
    with pytest.raises(InvalidInput): validate_inputs(task, f.weight, inputs)


def test_nonzero_activation_is_not_required_for_weight_legality():
    f = boundary_witness()
    f.calls[0]["A"][:] = 0
    f.weight.qW[0, 0] = 0x12
    with pytest.raises(InvalidInput): reference.evaluate(f.task, f.weight, f.calls[0])


def test_exact_output_domain_overflow_rejected():
    with pytest.raises(InvalidInput):
        reference.exact_epilogue(np.array([[2]], np.int64), np.array([np.finfo(np.float32).max]),
                                 np.ones(1, np.float32))


def test_c1_accepts_consumer_domain_and_zero_row_arbitrary_positive_scale():
    f = zero_witness()  # max code 2, not a C2 producer image
    assert reference.evaluate("C1", f.weight, f.calls[0])[0, 0] == 12
    f.calls[0]["A"][:] = 0
    f.calls[0]["sA"][:] = 3.5
    assert reference.evaluate("C1", f.weight, f.calls[0])[0, 0] == 0


def test_all_zero_group_with_uint8_b255_is_legal():
    w = weight_from_codes(np.full((1, 128), 15, np.uint8), [[255]], [[15]], [1])
    inputs = {"A": np.ones((1, 128), np.int8), "sA": np.ones(1, np.float32)}
    assert reference.evaluate("C1", w, inputs)[0, 0] == 0
