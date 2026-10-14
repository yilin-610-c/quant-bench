"""Minimal records: experimental validity, metric status, and raw artifacts."""
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import uuid
import numpy as np
from .spec import CONTRACT, PACKAGE, POLICY, MEASUREMENT_PROFILE, digest_bytes, digest_json, metric
from .environment import inspect_environment

METRICS = {
    "build_load_wall": "ms", "prepare_wall": "ms", "prepare_gpu": "ms", "first_run": "ms",
    "run_wall": "ms", "run_gpu_flow": "ms", "canonical_weight_bytes": "bytes",
    "persistent_extra_device_bytes": "bytes", "host_persistent_bytes": "bytes",
    "peak_prepare_device_live_bytes": "bytes", "peak_run_device_live_bytes": "bytes",
    "peak_transient_workspace_bytes": "bytes", "allocator_reserved_peak_bytes": "bytes",
    "amortized_latency": "ms",
}


def source_hash():
    files = sorted(PACKAGE.rglob("*.py"))
    return digest_bytes(b"".join(str(p.relative_to(PACKAGE)).encode() + p.read_bytes() for p in files))


def environment(device):
    versions = {}
    for name in ("numpy", "torch", "triton", "pytest"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"status": "measured", "requested_device": device, "target_gpu": "NVIDIA H100",
            "observed_gpu": None, "cuda_driver": None, "python": platform.python_version(),
            "executable": os.sys.executable, "platform": platform.platform(), "packages": versions,
            "import_provenance": inspect_environment()}


def new_record(job):
    return {
        "schema_version": "0.1.0-draft", "record_id": uuid.uuid4().hex, "record_kind": "evaluation",
        "mode": "exploratory", "created_at": datetime.now(timezone.utc).isoformat(),
        "repetition_id": job["id"], "retry_of": None,
        "task": {"id": job["task"], "version": "pilot-exploratory-v1",
                 "contract": {"version": "0.1", "status": "draft", "path": str(CONTRACT),
                              "sha256": digest_bytes(CONTRACT.read_bytes())}, "abi_revision": "S2-provisional"},
        "candidate": {"id": job["candidate"], "source_sha256": source_hash(),
                      "interface_version": "0.1-exploratory"},
        "runner": {"source_sha256": source_hash()}, "environment": environment(job["device"]),
        "workload": {"id": job["name"], "sha256": job["fixture_sha256"], "axes": job["axes"],
                     "weight_fixture_sha256": job["weight_sha256"],
                     "seed": job.get("seed"), "pair_id": job.get("pair_id"),
                     "rng": "numpy.Generator(PCG64)", "recipe_version": "diagnostic-v1"},
        "protocol": {"status": "exploratory", "policy": POLICY, "policy_sha256": digest_json(POLICY),
                     "measure_requested": job["measure"], "measurement_profile": MEASUREMENT_PROFILE,
                     "sha256": digest_json({"policy": POLICY, "profile": MEASUREMENT_PROFILE})},
        "lifecycle": {"id": job["id"], "weight_key": job["weight_sha256"], "prepare_record_id": None, "observed_reuse_count": 0,
                      "hypothetical_R": None, "specialization_scope": job["axes"]},
        "execution": {"status": "not_run", "last_stage": None, "failure_category": None, "reason": None},
        "correctness": {"status": "not_measured", "cases_planned": job["calls"], "cases_completed": 0,
                        "cases_passed": 0, "policy_sha256": digest_json(POLICY), "cases": [],
                        "oracle_sha256": digest_bytes((PACKAGE / "oracle.py").read_bytes()),
                        "independent_expectations": job.get("oracle_verified", False)},
        "runtime_compliance": {"status": "not_assessed", "checked_rules": [],
                               "unknowns": ["no permanent resource policy; no complete allocation tracking"],
                               "violations": []},
        "comparison": {"eligible_for_comparison": False, "metric_keys": [],
                       "reasons": ["exploratory_only", "no_performance_baseline"], "baseline_record_id": None,
                       "speedup": metric(unit="ratio", reason="no baseline selected")},
        "metrics": {k: metric(unit=u, reason="not requested or instrumentation unavailable") for k, u in METRICS.items()},
        "energy": {"status": "not_measured", "reason": "external team; no instrumentation", "records": []},
        "agent": {"status": "not_applicable", "reason": "controlled human-written candidates"},
        "artifacts": [], "diagnostics": {},
    }


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def add_artifact(record, path, role):
    path = Path(path)
    if path.exists():
        record["artifacts"].append({"id": path.name, "role": role, "path": str(path.resolve()),
                                    "sha256": digest_bytes(path.read_bytes())})


def compare_output(actual, expected):
    if actual.shape != expected.shape:
        return {"passed": False, "failure_category": "incorrect_shape", "max_ulps": None}
    if actual.dtype != np.float32:
        return {"passed": False, "failure_category": "incorrect_dtype", "max_ulps": None}
    if not np.all(np.isfinite(actual)):
        return {"passed": False, "failure_category": "incorrect_numerical", "max_ulps": None,
                "has_nan": bool(np.isnan(actual).any()), "has_inf": bool(np.isinf(actual).any())}
    distance = ulp_distance(actual, expected)
    abs_error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    passed = bool(np.all(distance <= POLICY["max_output_ulps"]))
    return {"passed": passed, "failure_category": None if passed else "incorrect_numerical",
            "max_ulps": int(distance.max()), "max_absolute_error": float(abs_error.max()),
            "has_nan": False, "has_inf": False}


def ulp_distance(left, right):
    """Finite FP32 distance, with both signs of zero at the same position."""
    def ordered(a):
        bits = a.view(np.uint32).astype(np.int64)
        return np.where(bits & 0x80000000, 0x80000000 - (bits & 0x7fffffff), 0x80000000 + bits)
    return np.abs(ordered(left) - ordered(right))
