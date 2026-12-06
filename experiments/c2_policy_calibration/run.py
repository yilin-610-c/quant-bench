"""Run a fixed CPU-only calibration; refuse to overwrite an existing run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np
from analyze import write_analysis
from candidates import CANDIDATES, calculate
from cases import build_cases
from qkbench.tasks.c1c2 import reference, oracle
from qkbench.tasks.c1c2.spec import ROOT, Weight, validate_inputs, buffer_hash


def fingerprints(w, x):
    return {k: buffer_hash(v) for k, v in {**w.arrays(), "X": x}.items()}


def run(folder, split):
    folder.mkdir(parents=True, exist_ok=False)
    snapshot = folder / "source"
    snapshot.mkdir()
    source_hashes = {}
    for path in sorted(Path(__file__).parent.glob("*")):
        if path.suffix in (".py", ".md"):
            shutil.copyfile(path, snapshot / path.name)
            source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    git = lambda *args: subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    manifest = {"base_commit": git("rev-parse", "HEAD"), "working_tree_status": git("status", "--short"),
        "source_sha256": source_hashes, "split": split, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "python_executable": sys.executable, "numpy": np.__version__,
        "platform": platform.platform(), "command": sys.argv, "gpu_execution": False,
        "performance": None, "candidates": CANDIDATES,
        "comparison": {"ulp": "all finite FP32 ordered distances <= {2,4,8,16}; signed zeros equal",
                       "tolerance": "all abs(float64(actual)-float64(reference)) <= t+t*abs(float64(reference)); t=1e-6 or 1e-4",
                       "joint": "all four unit semantic witnesses pass ulp2 AND all cases pass selected numerical rule"}, "cases": []}
    for case in build_cases(split):
        validate_inputs("C2", case.w, {"X": case.x})
        expected = reference.c2(case.w, case.x)
        independent = oracle.evaluate("C2", case.w, {"X": case.x})
        np.testing.assert_array_equal(expected.view(np.uint32), independent.view(np.uint32))
        a, scale = reference.quantize(case.x)
        oa, os = oracle.quantize_scalar(case.x)
        np.testing.assert_array_equal(a, oa)
        np.testing.assert_array_equal(scale.view(np.uint32), os.view(np.uint32))
        r = reference.reconstruct(case.w)
        np.testing.assert_array_equal(r, oracle.reconstruction_scalar(case.w))
        payload = {"reference": expected, "oracle": independent, "X": case.x,
                   **{"w_" + k: v for k, v in case.w.arrays().items()}}
        integrity, diagnostic = {}, {}
        for name in CANDIDATES:
            w = Weight(*(v.copy() for v in case.w.arrays().values()))
            x = case.x.copy()
            before = fingerprints(w, x)
            actual, state = calculate(name, w, x)
            integrity[name] = before == fingerprints(w, x)
            payload[f"Y__{name}"] = actual
            payload.update({f"{key}__{name}": value for key, value in state.items()})
            diagnostic[name] = {"codes_changed": int((state["A"] != a).sum()),
                "scales_changed": int((state["sA"].view(np.uint32) != scale.view(np.uint32)).sum()),
                "weights_changed": int((state["R"] != r).sum())}
        if case.observed is not None:
            payload["Y__historical_observed"] = case.observed
            integrity["historical_observed"] = True
            # This verifies offline loaded buffers only, not the original GPU run.
            diagnostic["historical_observed"] = {"historical_execution_integrity": "not reverified", "internals": None}
        archive = case.name + ".npz"
        np.savez_compressed(folder / archive, **payload)
        manifest["cases"].append({"name": case.name, "family": case.family, "witness": case.witness,
            "seed": case.seed, "shape": [case.x.shape[0], case.w.n, case.w.k], "archive": archive,
            "input_fingerprints": fingerprints(case.w, case.x), "input_intact": integrity,
            "candidates": list(integrity), "diagnostic": diagnostic, "oracle_coverage": "full"})
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        print(f"{split}: {case.name}: reference/oracle agree; {len(integrity)} outputs saved", flush=True)
    write_analysis(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("dev", "validation"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.output, args.split)
