"""One controlled candidate/workload process, with failure and cleanup records."""
import json
import inspect
from pathlib import Path
import time
import traceback
import numpy as np
from .spec import Weight, InvalidInput, UnsupportedBackend, buffer_hash, metric, measured, digest_bytes
from .fixtures import load_fixture, validate_fixture
from .candidates import load_candidate
from .measurement import (synchronize, storage_inventory, inventory_metric, wall_prepare,
                          one_run, repeated_runs)
from .results import new_record, write_json, add_artifact, compare_output
from .environment import inspect_environment


def cpu_array(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    return value.detach().cpu().contiguous().numpy().copy()


def snapshot(w, inputs=None):
    data = {"W." + k: v for k, v in w.arrays().items()}
    if inputs:
        data.update(inputs)
    return {k: buffer_hash(cpu_array(v)) for k, v in data.items()}


def stage_weight(candidate, w):
    if candidate.backend != "torch":
        return w
    import torch
    return Weight(*(torch.tensor(v, device=candidate.device) for v in w.arrays().values()))


def update_inputs(candidate, buffers, values):
    if buffers is None:
        if candidate.backend == "torch":
            import torch
            return {name: torch.tensor(value, device=candidate.device) for name, value in values.items()}
        return {name: value.copy() for name, value in values.items()}
    for name, value in values.items():
        if candidate.backend == "torch":
            import torch
            buffers[name].copy_(torch.as_tensor(value, device=candidate.device))
        else:
            np.copyto(buffers[name], value)
    return buffers


def output_buffer(candidate, shape):
    if candidate.backend == "torch":
        import torch
        return torch.full(shape, float("nan"), dtype=torch.float32, device=candidate.device)
    return np.full(shape, np.nan, dtype=np.float32)


def execute_job(job):
    directory = Path(job["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    record = new_record(job)
    candidate, ctx, w = None, None, None
    category = None
    outputs = {}

    def phase(name):
        record["execution"]["last_stage"] = name
        write_json(directory / "stage.json", record)
        print(f"phase={name}", flush=True)

    def fail(kind, reason):
        record["execution"].update(status="failed", failure_category=kind, reason=reason)

    try:
        phase("input_validation")
        category = "invalid_input"
        if digest_bytes(Path(job["fixture_path"]).read_bytes()) != job["fixture_sha256"]:
            raise InvalidInput("fixture artifact hash mismatch")
        fixture, expected = load_fixture(job["fixture_path"], job)
        validate_fixture(fixture)
        if any(not np.all(np.isfinite(y)) or y.dtype != np.float32 for y in expected):
            raise InvalidInput("expected outputs must be finite FP32")
        phase("load_build")
        category = "environment_error" if job["device"] == "cuda" else "invalid_candidate"
        start = time.perf_counter_ns()
        candidate = load_candidate(job["candidate"], job["device"])
        record["environment"]["import_provenance"] = inspect_environment()
        record["metrics"]["build_load_wall"] = measured((time.perf_counter_ns() - start) / 1e6, "ms",
                                                              {"id": "perf_counter_ns", "scope": "candidate import/construct"})
        record["candidate"]["package_sha256"] = record["candidate"]["source_sha256"]
        source = inspect.getsourcefile(type(candidate))
        if source and Path(source).is_file():
            source_bytes = Path(source).read_bytes()
            (directory / "candidate_source.py").write_bytes(source_bytes)
            record["candidate"].update(source_sha256=digest_bytes(source_bytes),
                                       entrypoint=f"{type(candidate).__module__}:{type(candidate).__name__}")
        else:
            record["candidate"].update(source_sha256=None, source_identity_reason="source file unavailable")
        # Staging is harness work, explicitly outside the GPU-ready prepare/run boundary.
        staging_start = time.perf_counter_ns()
        w = stage_weight(candidate, fixture.weight)
        synchronize(candidate)
        record["diagnostics"]["harness_weight_staging_wall_ms"] = (time.perf_counter_ns() - staging_start) / 1e6
        if candidate.backend == "torch":
            import torch
            record["environment"]["torch_version"] = torch.__version__
            record["environment"]["torch_cuda_build"] = torch.version.cuda
            record["environment"]["torch_cpu_threads"] = torch.get_num_threads()
            if job["device"] == "cuda":
                props = torch.cuda.get_device_properties(0)
                record["environment"]["observed_gpu"] = {"name": props.name,
                    "total_memory": props.total_memory, "capability": [props.major, props.minor],
                    "uuid": str(getattr(props, "uuid", "unknown"))}
                import subprocess
                try:
                    query = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total",
                                            "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
                    record["environment"]["nvidia_smi_query"] = {"exit_code": query.returncode,
                        "stdout": query.stdout, "stderr": query.stderr}
                    drivers = {line.split(",")[2].strip() for line in query.stdout.splitlines() if len(line.split(",")) == 4}
                    if query.returncode == 0 and len(drivers) == 1:
                        record["environment"]["cuda_driver"] = next(iter(drivers))
                except (OSError, subprocess.TimeoutExpired) as exc:
                    record["environment"]["driver_query_error"] = str(exc)
        weight_snapshot = snapshot(w)
        canonical = sum(a.nbytes for a in fixture.weight.arrays().values())
        record["metrics"]["canonical_weight_bytes"] = metric(canonical, "bytes", "derived", None,
                                                                  {"id": "canonical_array_nbytes"})
        phase("prepare")
        category = "prepare_error"
        ctx, prep_metrics = wall_prepare(candidate, w, job["axes"], job["measure"])
        record["metrics"].update(prep_metrics)
        record["lifecycle"]["prepare_record_id"] = record["record_id"]
        record["lifecycle"]["correctness_context_id"] = job["id"] + "-correctness"
        if snapshot(w) != weight_snapshot:
            record["correctness"]["status"] = "fail"
            fail("input_mutation", "prepare modified canonical weight")
        else:
            phase("correctness")
            category = "run_error"
            buffers = None
            output_start = time.perf_counter_ns()
            y = output_buffer(candidate, expected[0].shape)
            synchronize(candidate)
            record["diagnostics"]["harness_output_allocation_wall_ms"] = (time.perf_counter_ns() - output_start) / 1e6
            for i, (values, target) in enumerate(zip(fixture.calls, expected, strict=True)):
                staging_start = time.perf_counter_ns()
                buffers = update_inputs(candidate, buffers, values)
                synchronize(candidate)
                staging_ms = (time.perf_counter_ns() - staging_start) / 1e6
                before = snapshot(w, buffers)
                input_identities = {k: int(v.ctypes.data) if isinstance(v, np.ndarray) else int(v.data_ptr())
                                    for k, v in buffers.items()}
                elapsed = one_run(candidate, ctx, fixture.task, buffers, y)
                record["lifecycle"]["observed_reuse_count"] += 1
                if i == 0:
                    record["metrics"]["first_run"] = measured(elapsed, "ms",
                        {"id": "synchronized_wall", "scope": "first correctness call, diagnostic only"})
                actual = cpu_array(y)
                outputs[f"call_{i}"] = actual
                result = compare_output(actual, target)
                after = snapshot(w, buffers)
                mutations = [k for k, digest in before.items() if after.get(k) != digest]
                result.update(call_index=i, input_buffer_identities=input_identities,
                              input_mutations=mutations, harness_input_staging_wall_ms=staging_ms)
                if mutations:
                    result.update(passed=False, failure_category="input_mutation")
                record["correctness"]["cases"].append(result)
                record["correctness"]["cases_completed"] += 1
                record["correctness"]["cases_passed"] += int(result["passed"])
                if not result["passed"]:
                    record["correctness"]["status"] = "fail"
                    fail(result["failure_category"], f"rejected call {i}")
                    break
            else:
                record["correctness"]["status"] = "pass"
                record["execution"].update(status="completed", failure_category=None, reason=None)
                record["runtime_compliance"]["checked_rules"] = ["readonly canonical W and current inputs",
                                                                "prepare receives only fixed W and static axes"]
            if job["measure"] and record["correctness"]["status"] == "pass":
                # Fresh context: no setup gets absorbed into correctness/warmup.
                candidate.release(ctx)
                ctx = None
                phase("measurement_prepare")
                category = "prepare_error"
                ctx, mp = wall_prepare(candidate, w, job["axes"], True)
                record["diagnostics"]["correctness_prepare_metrics"] = prep_metrics
                record["diagnostics"]["correctness_context_reuse_count"] = record["lifecycle"]["observed_reuse_count"]
                record["lifecycle"]["measurement_context_id"] = job["id"] + "-measurement"
                record["metrics"].update(mp)
                if snapshot(w) != weight_snapshot:
                    category = "input_mutation"
                    raise RuntimeError("measurement prepare modified canonical weight")
                buffers = update_inputs(candidate, buffers, fixture.calls[0])
                before = snapshot(w, buffers)
                phase("measurement_first_run")
                category = "run_error"
                first_ms = one_run(candidate, ctx, fixture.task, buffers, y)
                record["metrics"]["first_run"] = measured(first_ms, "ms",
                    {"id": "synchronized_wall", "scope": "fresh measurement context first run"})
                outputs["measurement_first"] = cpu_array(y)
                first_check = compare_output(outputs["measurement_first"], expected[0])
                record["diagnostics"]["measurement_first_output_check"] = first_check
                if snapshot(w, buffers) != before:
                    category = "input_mutation"
                    raise RuntimeError("fresh measurement context modified input")
                if not first_check["passed"]:
                    category = first_check["failure_category"]
                    raise RuntimeError("fresh measurement context failed output spot check")
                phase("measurement")
                category = "measurement_error"
                mm, samples = repeated_runs(candidate, ctx, fixture.task, buffers, y, canonical=w.arrays())
                record["metrics"].update(mm)
                write_json(directory / "samples.json", samples)
                record["lifecycle"]["observed_reuse_count"] = 1 + 5 + 20 * 3
                if snapshot(w, buffers) != before:
                    category = "input_mutation"
                    raise RuntimeError("measurement input immutability check failed")
                outputs["measurement_final"] = cpu_array(y)
                final_check = compare_output(outputs["measurement_final"], expected[0])
                record["diagnostics"]["measurement_final_output_check"] = final_check
                if not final_check["passed"]:
                    category = final_check["failure_category"]
                    raise RuntimeError("measurement input/output spot check failed")
        if ctx is not None:
            record["diagnostics"]["prepared_storage_inventory"] = storage_inventory(ctx)
            record['diagnostics']['canonical_storage_inventory']=storage_inventory(w.arrays())
            memkey = "persistent_extra_device_bytes" if job["device"] == "cuda" else "host_persistent_bytes"
            record["metrics"][memkey] = inventory_metric(ctx, job["device"], canonical=w.arrays())
    except Exception as exc:
        traceback.print_exc()
        if isinstance(exc, InvalidInput):
            category = "invalid_input"
        elif isinstance(exc,UnsupportedBackend):
            category='unsupported_backend'
        elif "out of memory" in str(exc).lower():
            category = "oom"
        fail(category or "run_error", f"{type(exc).__name__}: {exc}")
        if record["correctness"]["status"] == "not_measured":
            record["correctness"]["reason"] = "no complete numerical comparison"
        if category in ("input_mutation", "incorrect_numerical", "incorrect_dtype", "incorrect_shape"):
            record["correctness"]["status"] = "fail"
        if category == "measurement_error" or record["execution"]["last_stage"] == "measurement":
            for key in ("run_wall", "run_gpu_flow", "peak_run_device_live_bytes"):
                record["metrics"][key] = metric(unit=record["metrics"][key]["unit"], status="invalid",
                                               reason="measurement or spot check failed")
    finally:
        record["diagnostics"]["release_attempted"] = candidate is not None
        if candidate is not None:
            saver=getattr(candidate,'save_artifacts',None)
            if callable(saver):
                try:
                    for path in saver(directory):add_artifact(record,path,'compiled_kernel')
                except Exception as exc:
                    record['diagnostics']['compiled_artifact_error']=str(exc)
            diagnostic=getattr(candidate,'diagnostics',None)
            if callable(diagnostic):
                try:record['diagnostics']['candidate_telemetry']=diagnostic()
                except Exception as exc:record['diagnostics']['telemetry_error']=str(exc)
            try:
                candidate.release(ctx)
                synchronize(candidate)
                record["diagnostics"]["release_completed"] = True
            except Exception as exc:
                record["diagnostics"]["release_completed"] = False
                record["diagnostics"]["release_error"] = str(exc)
                if record["execution"]["status"] == "completed":
                    fail("run_error", "release failed")
        if outputs:
            np.savez(directory / "actual_outputs.npz", **outputs)
        add_artifact(record, job["fixture_path"], "inputs_and_independently_verified_expectations")
        for name, role in (("actual_outputs.npz", "actual_candidate_outputs"), ("samples.json", "raw_latency_samples"),
                           ("candidate_source.py", "candidate_source")):
            add_artifact(record, directory / name, role)
        write_json(directory / "result.json", record)
    return record


def main():
    import sys
    job = json.loads(Path(sys.argv[1]).read_text())
    record = execute_job(job)
    print(json.dumps({"status": record["execution"]["status"],
                      "correctness": record["correctness"]["status"],
                      "failure": record["execution"]["failure_category"]}))


if __name__ == "__main__":
    main()
