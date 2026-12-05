"""Independent hand calculations and analyzer checks; deliberately no torch."""
import json
import numpy as np
import pytest
from analyze import POLICIES, analyze, replay
from candidates import CANDIDATES, calculate
from cases import build_cases, cancellation, semantic_cases
from run import fingerprints
from qkbench.harness.check import compare_output
from qkbench.tasks.c1c2 import reference, oracle
from qkbench.tasks.c1c2.spec import validate_inputs


@pytest.mark.parametrize("fault", ["shape", "dtype", "nan", "inf", "mutation"])
def test_common_gate(fault):
    ref = np.zeros((1, 1), np.float32)
    y = ref.copy()
    if fault == "shape": y = np.zeros((2, 1), np.float32)
    if fault == "dtype": y = y.astype(np.float64)
    if fault == "nan": y[:] = np.nan
    if fault == "inf": y[:] = np.inf
    result = analyze(y, ref, input_intact=fault != "mutation")
    assert not result["structural_pass"] and result["metrics"] is None
    assert not any(result["pass"].values())


def test_exact_comparison_boundaries_and_signed_zero():
    ref = np.ones((1, 1), np.float32)
    for delta in (0, 2, 3, 4, 5, 8, 9, 16, 17):
        y = (ref.view(np.uint32) + delta).view(np.float32)
        result = analyze(y, ref)
        for n in (2, 4, 8, 16):
            assert result["pass"][f"ulp{n}"] == (delta <= n)
        assert result["pass"]["ulp2"] == compare_output(y, ref)["passed"]
    assert all(analyze(np.array([[-0.]], np.float32), np.zeros((1, 1), np.float32))["pass"].values())


def test_tolerance_formula_uses_reference_and_relative_zero_is_undefined():
    ref = np.zeros((1, 1), np.float32)
    below = np.array([[1e-4]], np.float32)
    above = np.nextafter(below, np.float32(np.inf))
    assert analyze(below, ref)["pass"]["tol1e-4"]
    assert not analyze(above, ref)["pass"]["tol1e-4"]
    result = analyze(below, ref)
    assert result["metrics"]["max_relative_nonzero"] is None
    assert result["metrics"]["zero_reference_nonzero_actual"] == 1
    assert sum(result["metrics"]["ulp_histogram"].values()) == 1


@pytest.mark.parametrize("split,targets", [("dev", [3, 24, 7, 0]), ("validation", [8, 96, -7, 0])])
def test_handworked_witnesses_and_fault_observability(split, targets):
    faults = ("wrong_group", "missing_zero", "swapped_nibbles", "round_away")
    for (_, w, x), target, fault in zip(semantic_cases(split), targets, faults):
        validate_inputs("C2", w, {"X": x})
        y = reference.c2(w, x)
        assert y.item() == target
        np.testing.assert_array_equal(y, oracle.evaluate("C2", w, {"X": x}))
        bad, _ = calculate(fault, w, x)
        assert not any(analyze(bad, y)["pass"].values())


@pytest.mark.parametrize("split,expected", [("dev", 15114), ("validation", 15112)])
def test_split_accumulation_preserves_quantizer_but_rounds_partial(split, expected):
    w, x = cancellation(split, near_zero=False)
    y, state = calculate("fp32_split2", w, x)
    a, scale = reference.quantize(x)
    np.testing.assert_array_equal(a, state["A"])
    np.testing.assert_array_equal(scale.view(np.uint32), state["sA"].view(np.uint32))
    assert reference.c2(w, x).item() == 15113
    assert y.item() == expected
    result = analyze(y, reference.c2(w, x))
    assert result["metrics"]["max_ulp"] == 1024
    assert not result["pass"]["ulp16"] and result["pass"]["tol1e-4"]


@pytest.mark.parametrize("split,expected", [("dev", 2), ("validation", 0)])
def test_cancellation_can_have_large_relative_error(split, expected):
    w, x = cancellation(split, near_zero=True)
    assert reference.c2(w, x).item() == 1
    assert calculate("fp32_split2", w, x)[0].item() == expected


def test_mutation_fingerprint_covers_all_external_inputs():
    case = next(build_cases("dev"))
    original = fingerprints(case.w, case.x)
    for a in [case.x, *case.w.arrays().values()]:
        bits = a.view(np.uint8).reshape(-1)
        bits[0] ^= 1
        assert fingerprints(case.w, case.x) != original
        bits[0] ^= 1
    assert fingerprints(case.w, case.x) == original


def test_saved_outputs_support_offline_rescoring(tmp_path):
    expected = np.array([[0., 1.]], np.float32)
    actual = np.array([[2.0**-20, 1.]], np.float32)
    np.savez(tmp_path / "case.npz", reference=expected, Y__mutant=actual)
    (tmp_path / "manifest.json").write_text(json.dumps({"cases": [{"name": "case", "family": "test",
        "witness": False, "archive": "case.npz", "candidates": ["mutant"], "input_intact": {"mutant": True}}]}))
    assert replay(tmp_path)[0]["pass"] == analyze(actual, expected)["pass"]


def test_candidate_and_input_sets_are_fixed_and_separated():
    assert len(CANDIDATES) == 10 and len(POLICIES) == 6
    dev, val = list(build_cases("dev")), list(build_cases("validation"))
    assert len(dev) == 15 and len(val) == 14
    assert {c.seed for c in dev if c.seed is not None} == {1101, 1102}
    assert {c.seed for c in val if c.seed is not None} == {2101, 2102}
    assert sum(c.witness for c in val) == 4
