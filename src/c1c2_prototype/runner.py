"""Independent expectations and a bounded sequential subprocess driver."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid
import numpy as np
from . import oracle, reference
from .fixtures import save_fixture, validate_fixture
from .results import write_json, new_record, add_artifact
from .spec import ROOT, digest_bytes, digest_json, buffer_hash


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


def fixture_job(fixture, expected, candidate, directory, device="cpu", measure=False):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "fixture.npz"
    save_fixture(path, fixture, expected)
    first = fixture.calls[0]["A" if fixture.task == "C1" else "X"]
    job = {"id": uuid.uuid4().hex, "name": fixture.name, "task": fixture.task,
           "candidate": candidate, "device": device, "measure": measure,
           "directory": str(directory), "fixture_path": str(path),
           "fixture_sha256": digest_bytes(path.read_bytes()), "calls": len(fixture.calls),
           "weight_sha256": digest_json({k: buffer_hash(v) for k, v in fixture.weight.arrays().items()}),
           "axes": {"M": first.shape[0], "N": fixture.weight.n, "K": fixture.weight.k, "G": 128},
           "seed": fixture.seed, "pair_id": fixture.pair_id, "oracle_verified": expected is not None}
    write_json(directory / "job.json", job)
    return job


def subprocess_job(job, timeout=120):
    directory = Path(job["directory"])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    command = [sys.executable, "-m", "c1c2_prototype.worker", str(directory / "job.json")]
    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
    (directory / "stdout.log").write_text(stdout)
    (directory / "stderr.log").write_text(stderr)
    path = directory / "result.json"
    if timed_out or not path.exists():
        checkpoint = directory / "stage.json"
        record = json.loads(checkpoint.read_text()) if checkpoint.exists() else new_record(job)
        record["execution"].update(status="failed", failure_category="timeout" if timed_out else "run_error",
                                   reason=f"worker timed out after {timeout}s" if timed_out else f"worker exited {proc.returncode}")
        record["diagnostics"]["release_completed"] = False
        record["diagnostics"]["cleanup"] = "worker process group terminated" if timed_out else "worker exited"
        if record["correctness"]["status"] != "pass":
            record["correctness"]["status"] = "not_measured"
    else:
        record = json.loads(path.read_text())
    record["diagnostics"]["worker_exit_code"] = proc.returncode
    record["diagnostics"]["command"] = command
    for name, role in (("stdout.log", "worker_stdout"), ("stderr.log", "worker_stderr"), ("job.json", "invocation")):
        add_artifact(record, directory / name, role)
    write_json(path, record)
    return record
