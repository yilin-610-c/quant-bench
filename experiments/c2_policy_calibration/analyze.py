"""Offline numerical comparison. No candidate execution and no GPU imports."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from qkbench.harness.check import compare_output, ulp_distance

POLICIES = ("ulp2", "ulp4", "ulp8", "ulp16", "tol1e-6", "tol1e-4")


def analyze(actual, expected, input_intact=True):
    gate = compare_output(actual, expected)
    failure = "input_mutation" if not input_intact else gate["failure_category"]
    if failure not in (None, "numerical_mismatch"):
        return {"structural_pass": False, "failure": failure, "metrics": None,
                "pass": dict.fromkeys(POLICIES, False)}
    distance = ulp_distance(actual, expected)
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    magnitude = np.abs(expected.astype(np.float64))
    nonzero = magnitude > 0
    # Relative error at a zero reference is undefined, not epsilon-normalized.
    relative = error[nonzero] / magnitude[nonzero]
    masks = {f"ulp{n}": distance <= n for n in (2, 4, 8, 16)}
    masks.update({f"tol{t}": error <= float(t) + float(t) * magnitude for t in ("1e-6", "1e-4")})
    passed = {name: bool(mask.all()) for name, mask in masks.items()}
    assert passed["ulp2"] == gate["passed"]  # parity with current official numerical layer
    ranges = ((0, 0), (1, 2), (3, 4), (5, 8), (9, 16), (17, 1024), (1025, 2**33))
    metrics = {"elements": int(error.size), "max_ulp": int(distance.max()),
        "ulp_histogram": {f"{lo}-{hi}": int(((distance >= lo) & (distance <= hi)).sum()) for lo, hi in ranges},
        "ulp_percentiles": dict(zip(("p50", "p90", "p99"), np.quantile(distance, [.5, .9, .99]).tolist())),
        "max_abs": float(error.max()), "max_relative_nonzero": float(relative.max()) if relative.size else None,
        "reference_zeros": int((~nonzero).sum()), "zero_reference_nonzero_actual": int(((~nonzero) & (error > 0)).sum()),
        "near_zero_nonzero_reference_le_1e-6": int((nonzero & (magnitude <= 1e-6)).sum()),
        "failed_elements": {name: int((~mask).sum()) for name, mask in masks.items()},
        "worst_ulp_index": list(np.unravel_index(int(distance.argmax()), distance.shape)),
        "worst_abs_index": list(np.unravel_index(int(error.argmax()), error.shape))}
    for key in ("worst_ulp_index", "worst_abs_index"):
        metrics[key] = [int(i) for i in metrics[key]]
    return {"structural_pass": True, "failure": None, "metrics": metrics, "pass": passed}


def replay(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = []
    for case in manifest["cases"]:
        with np.load(folder / case["archive"], allow_pickle=False) as data:
            for name in case["candidates"]:
                result = analyze(data[f"Y__{name}"], data["reference"], case["input_intact"][name])
                rows.append({"case": case["name"], "family": case["family"], "witness": case["witness"],
                             "candidate": name, "archive": case["archive"], **result})
    return rows


def write_analysis(folder):
    rows = replay(folder)
    (folder / "analysis.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    groups = defaultdict(list)
    for row in rows:
        groups[row["candidate"]].append(row)
    lines = ["| 候选 | " + " | ".join(POLICIES) + " |", "|---|" + "---|" * len(POLICIES)]
    combined = {}
    for name, group in groups.items():
        lines.append("| " + name + " | " + " | ".join(f"{sum(r['pass'][p] for r in group)}/{len(group)}" for p in POLICIES) + " |")
        witness = [r for r in group if r["witness"]]
        # Observable, unit-scale semantic witnesses use the existing 2-ULP gate.
        gate = all(r["pass"]["ulp2"] for r in witness) if witness else None
        combined[name] = {"witness_ulp2_pass": gate,
            "joint_all_cases": {p: bool(gate and all(r["pass"][p] for r in group)) if gate is not None else None for p in POLICIES}}
    (folder / "matrix.md").write_text("\n".join(lines) + "\n")
    (folder / "joint.json").write_text(json.dumps(combined, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    write_analysis(args.folder)
