"""Observable validity and paired-output reporting, independent of execution recipe."""
from .results import compare_output, ulp_distance
import numpy as np


def output_valid(record):
    correctness = record["correctness"]
    return (record["execution"]["status"] == "completed"
            and correctness["status"] == "pass"
            and correctness["cases_completed"] == correctness["cases_planned"]
            and correctness["cases_passed"] == correctness["cases_planned"]
            and record["diagnostics"].get("release_completed") is True)


def gpu_validation(records, *, device, complete):
    gpu = complete and device == "cuda" and bool(records) and all(
        output_valid(r) and isinstance(r["environment"].get("observed_gpu"), dict)
        and r["environment"]["observed_gpu"].get("uuid") not in (None, "unknown", "")
        and r["environment"]["observed_gpu"].get("name")
        for r in records)
    h100 = gpu and all("H100" in r["environment"]["observed_gpu"]["name"] for r in records)
    return {"GPU_validated": bool(gpu), "H100_validated": bool(h100)}


def paired_outputs(left, right, target):
    """Caller supplies the SAME oracle target; no exact candidate-pair gate."""
    a, b = compare_output(left, target), compare_output(right, target)
    valid = a["passed"] and b["passed"]
    return {"left": a, "right": b, "both_pass": valid,
            "bitwise_equal": bool(np.array_equal(left.view(np.uint32), right.view(np.uint32))) if valid else None,
            "pair_max_ulps": int(ulp_distance(left, right).max()) if valid else None,
            "pair_max_absolute_difference": float(np.max(np.abs(left.astype(np.float64)-right.astype(np.float64)))) if valid else None,
            "pair_difference_is_acceptance_gate": False}
