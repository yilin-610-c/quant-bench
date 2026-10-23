import numpy as np
from qkbench.harness.check import compare_output, ulp_distance


def paired_outputs(left, right, target):
    """Caller supplies the SAME oracle target; no exact candidate-pair gate."""
    a, b = compare_output(left, target), compare_output(right, target)
    valid = a["passed"] and b["passed"]
    return {"left": a, "right": b, "both_pass": valid,
            "bitwise_equal": bool(np.array_equal(left.view(np.uint32), right.view(np.uint32))) if valid else None,
            "pair_max_ulps": int(ulp_distance(left, right).max()) if valid else None,
            "pair_max_absolute_difference": float(np.max(np.abs(left.astype(np.float64)-right.astype(np.float64)))) if valid else None,
            "pair_difference_is_acceptance_gate": False}
