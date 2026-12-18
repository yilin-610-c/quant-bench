import json
import secrets
import subprocess
from datetime import datetime, timezone

from safetensors.torch import load_file, save_file

from .catalog import ROOT, GEMM, SWIGLU, KV4, digest
from .checker import check
from . import kv4_joint, kv4_baseline
from .captured import CaptureCase
from .workloads import ProjectionCase
from .swiglu import output_bounds
from .inputs import DISTRIBUTIONS, Fixtures, validate
from .solution import Runner

# Manifest digest of the reproducible package-baseline output at the pinned revision.
OFFICIAL = {GEMM: "6429f16b3385129912fac44968f8cc71b7ca88f1b90be570a37208ab3edc747b", SWIGLU: "d8a6e04387a4cc9980674d12707896701851dcd19c999b7430b9bb5da5a20b21"}


def evaluate(definition, cases, solution, policy, blobs, output, device, baseline=None, private=False,
             projection_dir=None, suite=None):
    decode = definition.name == KV4
    if decode != (policy.method == kv4_joint.METHOD):
        raise ValueError("KV4 requires its joint checker")
    if suite:
        from .suite import VERSION
        if (suite["version"] != VERSION or projection_dir or private or baseline
                or any(c.purpose == "performance" and not getattr(c,"alternate",None) for c in cases)):
            raise ValueError("invalid corpus-2 protocol")
    if decode and not suite and (baseline or any(c.purpose != "correctness" for c in cases)):
        raise ValueError("KV4 timing requires the frozen suite and separate anchors")
    fixed = None
    if projection_dir:
        if private or not decode:
            raise ValueError("fixed projections require non-randomized decode replay")
        from .kv4 import projections
        fixed = projections(*projection_dir)
        template = cases[0]
        cases = [type(template).model_validate(dict(
            **{k: v for k, v in template.model_dump().items() if k not in
               {"uuid","tolerance","axes","histories","activation_source","m_source"}},
            uuid="projection-"+projection_dir[1], axes={"M":4, "P":2}, histories=[1,32,63,64],
            m_source="one sequence per document", activation_source="Llama FP32 to FP16, reconstructed history"
        ))]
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
            env = runner.rpc("build", spec=solution.spec.model_dump(mode="json"), key=key, stateful=decode, **({"settle": True} if suite else {}))
            build_error = None
        except Exception as e:
            env = {}
            build_error = str(e)
        if device == "cuda" and env:
            env["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).splitlines()[0]
        for case in cases:
            captured = isinstance(case, CaptureCase)
            projected = isinstance(case, ProjectionCase)
            if (captured or projected) and (private or (baseline and case.purpose != "performance")):
                raise ValueError("fixed inputs do not support fresh seeds or untimed baselines")
            params = case.model_dump(mode="json", exclude={"tolerance"})
            if fixed:
                params["projection_sources"] = [meta for _,meta in fixed]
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
                distribution={"type": "paired-ffn"} if captured else DISTRIBUTIONS[case.distribution],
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
            if captured or projected:
                row.update(scored=False, split=case.records[0].split if projected else case.meta.split)
            if decode:
                row.update(timer_version=None, scored=False)
                for name, signature in kv4_baseline.DIGESTS.items():
                    if key == signature:
                        row["baseline_adapter"] = name
                if fixed or projected:
                    row["distribution"] = {"type": "fixed pre-RoPE projections with rebuilt history"}
            if suite:
                row.update(suite=suite, split=suite["split"], private=suite["split"]=="holdout",
                           scored=False, timer_version="kv4-reset-v1" if decode else "default-stream-v1",
                           role=case.purpose, origin="hybrid" if captured and case.projection
                           else "model" if captured or projected else "synthetic")
                if projected:
                    params["purpose"] = case.purpose
                    params["alternate"] = case.alternate.model_dump(mode="json", exclude={"tolerance"})
                    row["case_digest"] = digest([params, seed])
                if captured and case.projection:
                    row["distribution"] = {"type":params["transform"]}
            try:
                phase = "build"
                if build_error:
                    raise RuntimeError(build_error)

                def verify(seed, alternate=False):
                    if fixed:
                        from .kv4 import fixture
                        args, gold = fixture(case, seed, [x for x,_ in fixed])
                    elif projected or captured:
                        source = case.alternate if alternate else case
                        args, gold = source.make(fixtures)
                        if captured and case.purpose == "performance":
                            from .inputs import tensor_hash
                            current = tensor_hash(args[0])
                            if alternate and current == row["activation_digest"]:
                                raise ValueError("unchanged captured activation")
                            row["alternate_digest" if alternate else "activation_digest"] = current
                    else:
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
                    if suite and not alternate:
                        row["execution"] = runner.rpc("observe", stateful=decode)
                    else:
                        runner.rpc("verify_decode" if decode else "verify")
                    if decode:
                        import numpy as np
                        for i in range(2):
                            y = load_file(str(runner.directory / f"result{i}.safetensors"))["0"]
                            pages = load_file(str(runner.directory / f"state{i}.safetensors"))["Cache"]
                            report = kv4_joint.judge(args, gold, y, pages, policy)
                            if i == 0:
                                first = (y, pages)
                            elif not all(np.array_equal(a.numpy().view(np.uint8), b.numpy().view(np.uint8))
                                         for a, b in zip(first, (y, pages), strict=True)):
                                raise ValueError("inconsistent KV4 replay")
                            row["checks"].append(dict(seed=seed, replay=i, **report))
                        return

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
                if suite and decode and projected:
                    # Check the replacement first. The worker must still hold the primary,
                    # verified state and answer when it resets the cache for timing.
                    phase = "input_change"
                    verify(case.alternate.seed, alternate=True)
                    replacement, row["checks"] = row["checks"], []
                    phase = "correctness"
                    verify(seed)
                    row["checks"].extend(replacement)
                    if (case.purpose == "performance" and device == "cuda"
                            and passed and kv4_joint.verified(row["checks"])):
                        phase = "measurement"
                        row["performance"] = runner.rpc("probe_decode")
                else:
                    compare = verify(seed)
                if suite and decode:
                    if not projected:
                        phase = "input_change"
                        verify(seed+1)
                elif case.purpose == "performance" and device == "cuda":
                    phase = "measurement"
                    perf = runner.rpc("measure")
                    compare("measured-cold_l2.safetensors")
                    compare("measured-warm.safetensors")
                    phase = "input_change"
                    if captured:
                        verify(seed, alternate=True)
                    else:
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
                elif suite and captured:
                    verify(seed, alternate=True)
                elif not fixed and not projected and not captured and case.projection is None:
                    phase = "input_change"
                    verify(seed + 1)
                if decode:
                    states = {check["status"] for check in row["checks"]}
                    row["status"] = next(k for k in ("failed", "review", "accepted", "matched") if k in states)
                    passed &= row["status"] in kv4_joint.ACCEPT
                else:
                    row["status"] = "passed"
            except Exception as exc:
                row.update(status="failed", stage=phase, error=str(exc))
                passed = False
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
        runner.log.flush()
        runner.log.seek(0)
        output.with_suffix(output.suffix + ".log").write_text(runner.log.read())
    return passed
