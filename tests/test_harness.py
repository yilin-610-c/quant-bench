import json
import numpy as np
import pytest
from c1c2_prototype.fixtures import (fault_fixtures, group_witness, zero_witness, a8_witness,
                                    boundary_witness, insensitive_control, random_pair)
from c1c2_prototype.runner import verified_expectations, fixture_job, subprocess_job
from c1c2_prototype.worker import execute_job
from c1c2_prototype.results import compare_output
from c1c2_prototype.candidates import Direct, REGISTRY


def run_fixture(tmp_path, fixture, candidate="direct", measure=False):
    job = fixture_job(fixture, verified_expectations(fixture), candidate, tmp_path, measure=measure)
    return execute_job(job)


@pytest.mark.parametrize("candidate", ["direct", "factorized", "torch"])
@pytest.mark.parametrize("fixture", [group_witness(), zero_witness(), a8_witness(), a8_witness(True),
    boundary_witness(), boundary_witness(16, 8, 15, 112), insensitive_control("C2")])
def test_positive_and_equivalent_candidates(tmp_path, candidate, fixture):
    result = run_fixture(tmp_path, fixture, candidate)
    assert result["correctness"]["status"] == "pass"
    assert result["execution"]["status"] == "completed"
    assert result["diagnostics"]["release_completed"]
    assert result["comparison"]["eligible_for_comparison"] is False
    assert result["metrics"]["run_gpu_flow"]["value"] is None
    assert result["energy"]["status"] == "not_measured"


@pytest.mark.parametrize("candidate,fixture,expected_pass", fault_fixtures())
def test_sensitive_faults_and_insensitive_controls(tmp_path, candidate, fixture, expected_pass):
    result = run_fixture(tmp_path, fixture, candidate)
    assert result["correctness"]["status"] == ("pass" if expected_pass else "fail")
    if not expected_pass:
        assert result["execution"]["failure_category"] in ("incorrect_numerical", "input_mutation")
    if candidate == "stale_activation":
        cases = result["correctness"]["cases"]
        assert cases[0]["input_buffer_identities"] == cases[1]["input_buffer_identities"]
        if not expected_pass:
            assert cases[0]["passed"] and not cases[1]["passed"]


@pytest.mark.parametrize("candidate,category", [("prepare_error", "prepare_error"), ("run_error", "run_error"),
                                               ("prepare_mutation", "input_mutation")])
def test_lifecycle_failures_and_cleanup(tmp_path, candidate, category):
    result = run_fixture(tmp_path, zero_witness(), candidate)
    assert result["execution"]["failure_category"] == category
    assert result["diagnostics"]["release_attempted"]
    assert result["diagnostics"]["release_completed"]
    assert result["correctness"]["status"] != "pass"


def test_timeout_is_not_a_correctness_pass(tmp_path):
    f = zero_witness()
    job = fixture_job(f, verified_expectations(f), "sleep", tmp_path)
    result = subprocess_job(job, timeout=1)
    assert result["execution"]["failure_category"] == "timeout"
    assert result["correctness"]["status"] != "pass"
    assert (tmp_path / "stdout.log").exists()


def test_subprocess_result_and_raw_artifacts(tmp_path):
    f = group_witness(True)
    result = subprocess_job(fixture_job(f, verified_expectations(f), "factorized", tmp_path))
    assert result["correctness"]["status"] == "pass"
    assert result["correctness"]["cases_completed"] == 2
    assert json.loads((tmp_path / "result.json").read_text())["record_id"] == result["record_id"]
    assert {"worker_stdout", "worker_stderr", "actual_candidate_outputs"} <= {a["role"] for a in result["artifacts"]}


def test_ulp_gate_ignores_zero_sign_and_is_fixed():
    target = np.array([[1, 0]], np.float32)
    candidate = np.array([[np.asarray(np.uint32(0x3f800002)).view(np.float32).item(), -0.0]], np.float32)
    assert compare_output(candidate, target)["passed"]
    candidate[0, 0] = np.asarray(np.uint32(0x3f800003)).view(np.float32)
    assert not compare_output(candidate, target)["passed"]
    assert compare_output(np.array([[np.nan, 0]], np.float32), target)["failure_category"] == "incorrect_numerical"
    assert compare_output(target.astype(np.float64), target)["failure_category"] == "incorrect_dtype"


def test_basic_measurement_uses_fresh_context_and_explicit_missing_gpu_metrics(tmp_path):
    result = run_fixture(tmp_path, zero_witness(), "direct", measure=True)
    assert result["execution"]["status"] == "completed"
    assert result["metrics"]["prepare_wall"]["status"] == "measured"
    assert result["metrics"]["run_wall"]["value"] > 0
    assert result["metrics"]["run_gpu_flow"]["status"] == "not_measured"
    assert result["metrics"]["persistent_extra_device_bytes"]["value"] is None
    samples = json.loads((tmp_path / "samples.json").read_text())
    assert len(samples["wall"]) == 60 and samples["gpu"] == []
    assert result["lifecycle"]["observed_reuse_count"] == 66
    assert result["lifecycle"]["correctness_context_id"] != result["lifecycle"]["measurement_context_id"]


def test_cuda_unavailable_is_environment_failure_without_gpu_execution(tmp_path, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    f = zero_witness()
    job = fixture_job(f, verified_expectations(f), "torch", tmp_path, device="cuda")
    result = execute_job(job)
    assert result["execution"]["failure_category"] == "environment_error"
    assert result["correctness"]["status"] == "not_measured"
    assert result["environment"]["observed_gpu"] is None
    assert result["metrics"]["run_gpu_flow"]["value"] is None


def test_invalid_input_classified_before_candidate(tmp_path):
    f = zero_witness()
    expected = verified_expectations(f)
    f.weight.b[0, 0] = 0
    result = execute_job(fixture_job(f, expected, "direct", tmp_path))
    assert result["execution"]["failure_category"] == "invalid_input"
    assert result["correctness"]["status"] == "not_measured"


def test_oracle_failure_is_not_candidate_failure(monkeypatch):
    from c1c2_prototype import runner
    monkeypatch.setattr(runner.oracle, "evaluate", lambda *a: np.array([[999]], np.float32))
    with pytest.raises(AssertionError): runner.verified_expectations(zero_witness())


def test_prepared_storage_records_retained_scratch_as_persistent(tmp_path, monkeypatch):
    class Scratch(Direct):
        def prepare(self, w, spec):
            ctx = super().prepare(w, spec)
            ctx["scratch"] = np.zeros(100, np.float32)
            ctx["scratch_view"] = ctx["scratch"][:10]
            return ctx
    monkeypatch.setitem(REGISTRY, "scratch", Scratch)
    result = run_fixture(tmp_path, zero_witness(), "scratch")
    # r: 128 INT64; sW: one FP32; scratch: one unique 400-byte storage.
    assert result["metrics"]["host_persistent_bytes"]["value"] == 128 * 8 + 4 + 400


def test_fixture_hash_is_verified_before_execution(tmp_path):
    f = zero_witness()
    job = fixture_job(f, verified_expectations(f), "direct", tmp_path)
    job["fixture_sha256"] = "wrong"
    result = execute_job(job)
    assert result["execution"]["failure_category"] == "invalid_input"


def test_oracle_error_serializes_without_candidate_execution(tmp_path, monkeypatch):
    from c1c2_prototype import __main__ as cli
    monkeypatch.setattr(cli, "verified_expectations", lambda *a: (_ for _ in ()).throw(AssertionError("controlled oracle disagreement")))
    monkeypatch.setattr("sys.argv", ["prototype", "--suite", "smoke", "--candidate", "direct", "--output", str(tmp_path)])
    assert cli.main() == 1
    run = next(tmp_path.iterdir())
    record = json.loads((run / "results.jsonl").read_text())
    assert record["execution"]["failure_category"] == "oracle_error"
    assert record["correctness"]["status"] == "error"
    assert record["correctness"]["independent_expectations"] is False
    assert record["metrics"]["prepare_wall"]["value"] is None


@pytest.mark.parametrize("sA,sW", [(np.float32(2.0**-149), np.float32(0.5)),
    (np.float32(2.0**-149), np.float32(3)), (np.float32(1), np.finfo(np.float32).max)])
def test_torch_candidate_extreme_legal_scales(tmp_path, sA, sW):
    f = boundary_witness(1, 0, 1, 1)
    f.hardcoded = None
    f.calls[0]["sA"][:] = sA
    f.weight.sW[:] = sW
    result = run_fixture(tmp_path, f, "torch")
    assert result["correctness"]["status"] == "pass"


def test_measurement_context_wrong_output_revokes_pass(tmp_path, monkeypatch):
    class WrongSecondContext(Direct):
        def __init__(self, device="cpu"):
            super().__init__(device)
            self.count = 0
        def prepare(self, w, spec):
            self.count += 1
            ctx = super().prepare(w, spec)
            if self.count == 2:
                ctx["r"][:] = 0
            return ctx
    monkeypatch.setitem(REGISTRY, "wrong_second", WrongSecondContext)
    result = run_fixture(tmp_path, zero_witness(), "wrong_second", measure=True)
    assert result["correctness"]["cases_passed"] == 1
    assert result["correctness"]["status"] == "fail"
    assert result["execution"]["failure_category"] == "incorrect_numerical"
    assert result["metrics"]["run_wall"]["value"] is None


def test_candidate_source_identity_is_archived(tmp_path):
    import hashlib
    result = run_fixture(tmp_path, zero_witness(), "direct")
    assert result["candidate"]["entrypoint"].endswith(":Direct")
    assert hashlib.sha256((tmp_path / "candidate_source.py").read_bytes()).hexdigest() == result["candidate"]["source_sha256"]


def test_failed_measurement_retains_samples_but_invalidates_metrics(tmp_path, monkeypatch):
    class MutatingMeasuredRun(Direct):
        def __init__(self, device="cpu"):
            super().__init__(device)
            self.calls = 0
        def run(self, ctx, task, inputs, y):
            self.calls += 1
            super().run(ctx, task, inputs, y)
            if self.calls > 3:
                inputs["A"][0, -1] = 1
    monkeypatch.setitem(REGISTRY, "mutating_measured", MutatingMeasuredRun)
    result = run_fixture(tmp_path, zero_witness(), "mutating_measured", measure=True)
    assert result["correctness"]["status"] == "fail"
    assert result["execution"]["failure_category"] == "input_mutation"
    assert result["metrics"]["run_wall"]["status"] == "invalid"
    assert (tmp_path / "samples.json").exists()


def test_weight_identity_excludes_current_activation_and_matches_paired_tasks(tmp_path):
    f1, f2 = random_pair((2, 3, 256), 0)
    j1 = fixture_job(f1, verified_expectations(f1), "direct", tmp_path / "c1")
    j2 = fixture_job(f2, verified_expectations(f2), "direct", tmp_path / "c2")
    assert j1["weight_sha256"] == j2["weight_sha256"]
    assert j1["fixture_sha256"] != j2["fixture_sha256"]
    f1.calls[0]["A"][:] = 0
    j3 = fixture_job(f1, verified_expectations(f1), "direct", tmp_path / "changed_activation")
    assert j1["weight_sha256"] == j3["weight_sha256"]
    f1.weight.sW[:] *= np.float32(2)
    j4 = fixture_job(f1, verified_expectations(f1), "direct", tmp_path / "changed_weight")
    assert j1["weight_sha256"] != j4["weight_sha256"]


def test_opaque_prepared_context_is_legal_and_memory_unknown(tmp_path, monkeypatch):
    from types import SimpleNamespace
    class Opaque(Direct):
        def prepare(self, w, spec):
            return SimpleNamespace(private=super().prepare(w, spec))
        def run(self, ctx, task, inputs, y):
            super().run(ctx.private, task, inputs, y)
        def release(self, ctx):
            if ctx is not None:
                ctx.private.clear()
    monkeypatch.setitem(REGISTRY, "opaque", Opaque)
    result = run_fixture(tmp_path, zero_witness(), "opaque", measure=True)
    assert result["execution"]["status"] == "completed"
    assert result["correctness"]["status"] == "pass"
    assert result["metrics"]["host_persistent_bytes"]["status"] == "not_measured"
    assert result["metrics"]["host_persistent_bytes"]["value"] is None
