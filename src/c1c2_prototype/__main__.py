"""Reproducible CPU diagnostics and an opt-in CUDA/measurement procedure."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import traceback
from .fixtures import diagnostic_fixtures, fault_fixtures, group_witness, a8_witness, random_pair
from .runner import verified_expectations, fixture_job, subprocess_job
from .results import write_json, environment, source_hash, new_record, add_artifact
from .spec import CONTRACT, ROOT, digest_bytes, POLICY, MEASUREMENT_PROFILE, InvalidInput
from .summary import gpu_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--suite", choices=["diagnostic", "smoke", "faults"], default="diagnostic")
    parser.add_argument("--candidate", action="append", help="repeatable; defaults to three positive CPU controls")
    parser.add_argument("--measure", action="store_true", help="opt-in exploratory timing; not a speedup baseline")
    parser.add_argument("--output", type=Path, default=Path("artifacts/c1c2_prototype"))
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    root = (args.output / f"{stamp}-{args.suite}-{args.device}").resolve()
    root.mkdir(parents=True)
    package = Path(__file__).parent
    source_files = {}
    snapshot_files = list(package.rglob("*.py")) + list((ROOT / "configs").glob("*.json")) + [CONTRACT]
    for source in snapshot_files:
        relative = source.relative_to(ROOT)
        target = root / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        source_files[str(relative)] = digest_bytes(source.read_bytes())
    contract_before = digest_bytes(CONTRACT.read_bytes())
    manifest = {"mode": "exploratory", "command": [sys.executable, "-m", "c1c2_prototype", *sys.argv[1:]],
                "environment": environment(args.device), "source_sha256": source_hash(),
                "contract_sha256": contract_before, "source_files": source_files,
                "policy": POLICY, "measurement_profile": MEASUREMENT_PROFILE,
                "gpu_workloads_authorized_by_this_record": False if args.device == "cpu" else "caller must authorize invocation"}
    write_json(root / "manifest.json", manifest)
    candidates = args.candidate or (["torch"] if args.device == "cuda" else ["direct", "factorized", "torch"])
    smoke = [group_witness(), a8_witness(), random_pair((2, 3, 256), 0)[1]]
    fixtures = diagnostic_fixtures() if args.suite == "diagnostic" else smoke if args.suite == "smoke" else []
    jobs = [(f, candidate, True) for f in fixtures for candidate in candidates]
    if args.device == "cpu" and args.candidate is None and args.suite in ("diagnostic", "faults"):
        jobs += [(fixture, candidate, expect) for candidate, fixture, expect in fault_fixtures()]
    failures = []
    oracle_errors = []
    records = []
    expectations = {}
    with (root / "results.jsonl").open("w") as output:
        for i, (fixture, candidate, expected_pass) in enumerate(jobs):
            try:
                if fixture.name not in expectations:
                    expectations[fixture.name] = verified_expectations(fixture)
                expected = expectations[fixture.name]
            except Exception:
                exception = sys.exc_info()[1]
                category = "invalid_input" if isinstance(exception, InvalidInput) else "oracle_error"
                details = {"fixture": fixture.name, "failure_category": category,
                           "traceback": traceback.format_exc()}
                oracle_errors.append(details)
                write_json(root / "oracle_errors.json", oracle_errors)
                directory = root / f"{i:03d}-expectation-error-{fixture.name}"
                job = fixture_job(fixture, None, candidate, directory, args.device, args.measure)
                record = new_record(job)
                record["execution"].update(status="failed", last_stage="oracle_validation",
                                           failure_category=category, reason=str(exception))
                record["correctness"].update(status="error", reason="expectations not independently verified")
                (directory / "oracle_error.log").write_text(details["traceback"])
                add_artifact(record, directory / "oracle_error.log", "independent_verification_error")
                add_artifact(record, job["fixture_path"], "input_fixture_without_expected_outputs")
                write_json(directory / "result.json", record)
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                records.append(record)
                print(f"EXPECTATION_ERROR {fixture.name}", flush=True)
                break
            directory = root / f"{i:03d}-{candidate.replace(':', '-')}-{fixture.name}"
            job = fixture_job(fixture, expected, candidate, directory, args.device, args.measure)
            record = subprocess_job(job)
            record["diagnostics"]["expected_control_pass"] = expected_pass
            observed = record["correctness"]["status"] == "pass" and record["execution"]["status"] == "completed"
            # Fault detections require a real correctness rejection, not an unrelated crash.
            detection = record["correctness"]["status"] == "fail" and record["execution"]["failure_category"] in (
                "incorrect_numerical", "input_mutation", "incorrect_shape", "incorrect_dtype")
            matched = observed if expected_pass else detection
            record["diagnostics"]["control_expectation_met"] = matched
            if not matched:
                failures.append({"fixture": fixture.name, "candidate": candidate,
                                 "failure": record["execution"]["failure_category"]})
            write_json(directory / "result.json", record)
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            records.append(record)
            print(f"{i + 1}/{len(jobs)} {candidate} {fixture.name}: {record['correctness']['status']} "
                  f"expected={'pass' if expected_pass else 'reject'} matched={matched}", flush=True)
    summary = {"mode": "exploratory", "artifact_directory": str(root), "records": len(records),
               "correctness_counts": dict(Counter(r["correctness"]["status"] for r in records)),
               "expected_controls_all_met": bool(records) and not failures and not oracle_errors and len(records) == len(jobs),
               "unexpected_failures": failures, "oracle_errors": oracle_errors,
               "contract_unchanged": digest_bytes(CONTRACT.read_bytes()) == contract_before}
    summary.update(gpu_validation(records, device=args.device,
        complete=summary["expected_controls_all_met"] and summary["contract_unchanged"]))
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["expected_controls_all_met"] and summary["contract_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
