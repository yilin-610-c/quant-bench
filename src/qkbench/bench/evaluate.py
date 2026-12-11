import json
import secrets
import subprocess
from datetime import datetime, timezone

from safetensors.torch import load_file, save_file

from .catalog import ROOT, GEMM, SWIGLU, digest
from .checker import check
from .swiglu import output_bounds
from .inputs import DISTRIBUTIONS, Fixtures, validate
from .solution import Runner

# Manifest digest of the reproducible package-baseline output at the pinned revision.
OFFICIAL = {GEMM: "6429f16b3385129912fac44968f8cc71b7ca88f1b90be570a37208ab3edc747b", SWIGLU: "d8a6e04387a4cc9980674d12707896701851dcd19c999b7430b9bb5da5a20b21"}


def evaluate(definition, cases, solution, policy, blobs, output, device, baseline=None, private=False):
    if policy.method == "swiglu-envelope-v1" and definition.name != SWIGLU:
        raise ValueError("SwiGLU policy requires its two named outputs")
    if solution.definition != definition.name:
        raise ValueError("Solution targets another Definition")
    output.parent.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    key = digest(solution.model_dump(mode="json"))
    baseline_rows = {}
    if baseline:
        for line in baseline.read_text().splitlines():
            r = json.loads(line)
            if r["status"] == "passed" and r["performance"] and r["solution_digest"] == OFFICIAL[definition.name]:
                baseline_rows[r["case_digest"]] = r
    fixtures = Fixtures(blobs)
    passed = True
    if output.exists():
        raise FileExistsError(output)
    with Runner(solution, device) as runner, output.open("x") as log:
        phase = "build"
        try:
            env = runner.rpc("build", spec=solution.spec.model_dump(mode="json"), key=key)
            build_error = None
        except Exception as e:
            env = {}
            build_error = str(e)
        if device == "cuda" and env:
            env["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).splitlines()[0]
        for case in cases:
            params = case.model_dump(mode="json", exclude={"tolerance"})
            seed = secrets.randbits(32) if private else case.seed
            row = dict(
                version=1,
                started_utc=datetime.now(timezone.utc).isoformat(),
                task=definition.name,
                definition_digest=digest(definition.model_dump(mode="json")),
                workload=params,
                case_digest=digest([params, seed]),
                effective_seed=seed,
                private=private,
                distribution=DISTRIBUTIONS[case.distribution],
                solution=solution.name,
                solution_digest=key,
                build_spec=solution.spec.model_dump(mode="json"),
                policy=policy.model_dump(exclude_none=True),
                timer_version="default-stream-v1",
                environment=env,
                commit=revision,
                dirty=dirty,
                performance=None,
                sol_score=None,
                checks=[],
            )
            try:
                phase = "build"
                if build_error:
                    raise RuntimeError(build_error)

                def verify(seed):
                    args, gold = fixtures.make(definition, case, seed)
                    shapes = definition.get_input_shapes(case.axes)
                    validate(args, shapes, definition.inputs, "cpu")
                    save_file(
                        dict(zip(definition.inputs, args)), str(runner.directory / "inputs.safetensors")
                    )
                    outputs = [
                        (shape, spec.dtype.value)
                        for shape, spec in zip(
                            definition.get_output_shapes(case.axes).values(),
                            definition.outputs.values(),
                            strict=True,
                        )
                    ]
                    runner.rpc("stage", inputs=list(definition.inputs), outputs=outputs)
                    runner.rpc("verify")

                    bounds = output_bounds(args[0]) if policy.method == "swiglu-envelope-v1" else {}

                    def compare(file):
                        values = load_file(str(runner.directory / file))
                        scores = {
                            k: check(values[str(i)], v, policy, bounds.get(k))
                            for i, (k, v) in enumerate(zip(definition.outputs, gold, strict=True))
                        }
                        row["checks"].append(scores)
                        if not all(s["passed"] for s in scores.values()):
                            raise ValueError("output rejected by policy")

                    compare("result0.safetensors")
                    compare("result1.safetensors")
                    return compare

                phase = "correctness"
                compare = verify(seed)
                if case.purpose == "performance" and device == "cuda":
                    phase = "measurement"
                    perf = runner.rpc("measure")
                    compare("measured-cold_l2.safetensors")
                    compare("measured-warm.safetensors")
                    phase = "input_change"
                    verify(seed + 1)
                    anchor = baseline_rows.get(row["case_digest"])
                    perf["speedup"] = {}
                    perf["baseline_median_us"] = {}
                    if baseline and anchor is None:
                        raise ValueError("missing matching official baseline record")
                    for cache, stats in perf["latency"].items():
                        speed = None
                        if anchor:
                            fields = ("gpu", "sm", "torch", "driver", "cuda")
                            if (
                                anchor["definition_digest"] != row["definition_digest"]
                                or anchor["policy"] != row["policy"]
                                or anchor["timer_version"] != row["timer_version"]
                                or anchor["dirty"]
                                or dirty
                                or anchor["commit"] != revision
                                or any(anchor["environment"].get(k) != env.get(k) for k in fields)
                            ):
                                raise ValueError("baseline protocol/environment mismatch")
                            speed = anchor["performance"]["latency"][cache]["median_us"] / stats["median_us"]
                        perf["baseline_median_us"][cache] = (
                            anchor["performance"]["latency"][cache]["median_us"] if anchor else None
                        )
                        perf["speedup"][cache] = speed
                    perf["baseline_digest"] = anchor["solution_digest"] if anchor else None
                    row["performance"] = perf
                elif case.projection is None:
                    phase = "input_change"
                    verify(seed + 1)
                row["status"] = "passed"
            except Exception as exc:
                row.update(status="failed", stage=phase, error=str(exc))
                passed = False
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
        runner.log.flush()
        runner.log.seek(0)
        output.with_suffix(output.suffix + ".log").write_text(runner.log.read())
    return passed
