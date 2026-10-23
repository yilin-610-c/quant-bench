"""Generic FP32 checks; C1/C2 keep their fixed 2-ULP gate."""
import numpy as np


def compare_output(actual, expected, max_ulps=2):
    if actual.shape != expected.shape:
        return {"passed": False, "failure_category": "wrong_shape_dtype", "max_ulps": None}
    if actual.dtype != np.float32:
        return {"passed": False, "failure_category": "wrong_shape_dtype", "max_ulps": None}
    if not np.all(np.isfinite(actual)):
        return {"passed": False, "failure_category": "nonfinite", "max_ulps": None,
                "has_nan": bool(np.isnan(actual).any()), "has_inf": bool(np.isinf(actual).any())}
    distance = ulp_distance(actual, expected)
    abs_error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    passed = bool(np.all(distance <= max_ulps))
    return {"passed": passed, "failure_category": None if passed else "numerical_mismatch",
            "max_ulps": int(distance.max()), "max_absolute_error": float(abs_error.max()),
            "has_nan": False, "has_inf": False,
            "error_locations": error_locations(actual, expected, max_ulps)}


def ulp_distance(left, right):
    """Finite FP32 distance, with both signs of zero at the same position."""
    def ordered(a):
        bits = a.view(np.uint32).astype(np.int64)
        return np.where(bits & 0x80000000, 0x80000000 - (bits & 0x7fffffff), 0x80000000 + bits)
    return np.abs(ordered(left) - ordered(right))


def error_locations(actual, expected, max_ulps=2):
    bad = ulp_distance(actual, expected) > max_ulps
    rows, cols = np.nonzero(bad)
    return {'count': int(bad.sum()), 'rows': sorted(set(rows.tolist()))[:16],
            'columns': sorted(set(cols.tolist()))[:16]}
