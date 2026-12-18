"""Read-only cross-check of corpus-2 Down inputs against the upstream CUDA path."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from qkbench.bench.catalog import CATALOG, GEMM, SWIGLU, TASKS, digest, read_task
from qkbench.bench.captured import CaptureCase
from qkbench.bench.checker import Policy, check
from qkbench.bench.evaluate import OFFICIAL
from qkbench.bench.inputs import Fixtures, tensor_hash, validate
from qkbench.bench.sol.solution import Solution
from qkbench.bench.solution import Runner
from qkbench.bench.suite import select_suite
from qkbench.bench.swiglu import output_bounds


def records(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def raw_input(base, meta):
    # Restart with the raw hook outputs, not the answers saved by either task.
    n = 32 if meta.phase == "decode" else len(meta.positions)
    folder = base / f"llama-3-8B{n}"
    (raw,) = [r for r in records(folder / "manifest.jsonl") if r["source_id"] == meta.source_id]
    for key in (
        "role",
        "model_id",
        "model_revision",
        "backend",
        "layer",
        "positions",
        "split",
        "request_id",
        "document_id",
        "text_sha256",
        "phase",
        "teacher_forced",
    ):
        assert raw[key] == getattr(meta, key), key
    assert raw["tensor_file"] == meta.source_id + ".npz"
    with np.load(folder / raw["tensor_file"], allow_pickle=False) as data:
        gate, up, actual = [torch.from_numpy(data[k]) for k in ("gate", "up", "x")]
    assert all(
        t.dtype == torch.float32 and t.shape == (len(meta.positions), 14336) and torch.isfinite(t).all()
        for t in (gate, up, actual)
    )
    calc = torch.nn.functional.silu(gate) * up
    torch.testing.assert_close(calc, actual, rtol=1.3e-6, atol=1e-5)
    return torch.cat([gate.half(), up.half()], dim=1), (calc - actual).abs().max().item()


def pairs(base, fixtures):
    docs = {}
    for split in ("dev", "holdout"):

        def selected(task):
            _, templates = read_task(CATALOG / TASKS[task])
            return select_suite(base / "data", task, split, templates)[0]

        t1, t2 = selected(GEMM), selected(SWIGLU)
        recorded = records(base / "anchors" / f"gemm-official-{split}.jsonl")
        for i, m in enumerate((1, 32, 256)):
            for alt, kind in enumerate(("main", "alternate")):
                down, scored = t1[13 + i], t2[9 + i]
                if alt:
                    down, scored = down.alternate, scored.alternate
                a = down.meta
                assert a.compatible_down and down.projection == "down_proj" and a.split == split
                assert a.positions == ([32] if m == 1 else list(range(m)))
                assert (a.phase, a.teacher_forced) == (("decode", True) if m == 1 else ("prefill", False))
                assert scored.meta.layer == (0, 16, 31)[i]
                assert (scored.meta.source_id == a.source_id) == (m == 1)
                assert (
                    scored.meta.model_revision == a.model_revision
                    and scored.meta.positions == a.positions
                )
                assert scored.meta.text_sha256 == a.text_sha256
                assert docs.setdefault((split, kind), a.text_sha256) == a.text_sha256
                act = scored if m == 1 else CaptureCase(down.root, a, 0, m, SWIGLU)
                x, error = raw_input(base, a)
                (x2,), t2_cpu = act.make(fixtures)
                assert torch.equal(x, x2) and tensor_hash(x) == a.sha256
                args, _ = down.make(fixtures)
                assert (
                    tensor_hash(args[0])
                    == recorded[13 + i]["alternate_digest" if alt else "activation_digest"]
                )
                target = [args[0], args[-1]]
                assert all(torch.equal(t, u) for t, u in zip(target, t2_cpu, strict=True))
                assert target[0].dtype == torch.int8 and target[1].dtype == torch.float16
                assert target[0].shape == (m, 14336) and target[1].shape == (m,)
                row = dict(
                    split=split,
                    variant=kind,
                    m=m,
                    phase=a.phase,
                    t1=f"T1-{13 + i}",
                    t2="T2-09" if m == 1 else "validation only",
                    original_t2_layer=scored.meta.layer,
                    raw_max_abs=error,
                    raw_matches=True,
                    packed_input_exact=True,
                    t1_archived_codes_exact=True,
                    common_generator_exact=True,
                )
                yield row, act, x, target, down
    assert len(set(docs.values())) == 4


def downstream(fixtures, down, cpu, cuda):
    # Only those rows can change. Compare two different inputs to the same
    # CPU down projection. Never grade an implementation using the other input.
    changed = (cpu[0] != cuda[0]).any(1) | (cpu[1] != cuda[1])
    result = dict(rows=int(changed.sum()), changed_outputs=0, max_abs=0.0)
    if changed.any():
        packed, w = fixtures.real(down)

        def project(pair):
            _, (y,) = fixtures.gemm(pair[0][changed], pair[1][changed], packed, w)
            return y

        a, b = project(cpu), project(cuda)
        result.update(
            changed_outputs=int((a != b).sum()),
            changed_rows=int((a != b).any(1).sum()),
            max_abs=(a.float() - b.float()).abs().max().item(),
        )
    else:
        result["changed_rows"] = 0
    return result


def upstream(runner, definition, policy, case, x, target, fixtures, down):
    validate([x], definition.get_input_shapes(case.axes), definition.inputs, "cpu")
    save_file(
        dict(zip(definition.inputs, [x], strict=True)), str(runner.directory / "inputs.safetensors")
    )
    shapes = definition.get_output_shapes(case.axes)
    specs = [(shapes[k], spec.dtype.value) for k, spec in definition.outputs.items()]
    runner.rpc("stage", inputs=list(definition.inputs), outputs=specs)
    runner.rpc("verify")
    runs = [load_file(str(runner.directory / f"result{i}.safetensors")) for i in range(2)]
    assert all(torch.equal(runs[0][k], runs[1][k]) for k in ("0", "1"))
    # The worker checks CUDA buffer alignment at stage time. A CPU mmap may
    # start mid-page after the safetensors header, so own its storage here.
    values = [runs[0][k].clone() for k in ("0", "1")]
    validate(values, shapes, definition.outputs, "cpu")
    bounds = output_bounds(x)
    scores = {
        k: check(values[j], t, policy, bounds[k])
        for j, (k, t) in enumerate(zip(definition.outputs, target, strict=True))
    }
    return dict(
        **scores,
        passed=all(s["passed"] for s in scores.values()),
        exact=all(s["different"] == 0 for s in scores.values()),
        different_rows=int(((values[0] != target[0]).any(1) | (values[1] != target[1])).sum()),
        repeat_exact=True,
        down_effect=downstream(fixtures, down, target, values),
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the consistency checks execute")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    base = args.corpus
    task = CATALOG / TASKS[SWIGLU]
    definition, _ = read_task(task)
    policy = Policy.model_validate_json((task / "policy.json").read_text())
    package = Solution.model_validate_json((base / "solutions/swiglu-official.json").read_text())
    key = digest(package.model_dump(mode="json"))
    assert key == OFFICIAL[SWIGLU] and policy.method == "swiglu-envelope-v1"
    fixtures = Fixtures(args.weights)
    inputs = list(pairs(base, fixtures))
    assert len(inputs) == 12
    report = dict(
        suite="corpus-2",
        model="Llama-3-8B",
        layer=0,
        width=14336,
        documents=4,
        policy=policy.method,
        upstream=package.description,
        cuda=None,
        rows=[],
    )
    if args.cuda:
        with Runner(package, "cuda") as runner:
            env = runner.rpc("build", spec=package.spec.model_dump(mode="json"), key=key, settle=True)
            report["cuda"] = {k: env[k] for k in ("gpu", "torch", "cuda", "nvcc", "python")}
            for row, case, x, target, down in inputs:
                row["upstream"] = upstream(runner, definition, policy, case, x, target, fixtures, down)
                print(row["split"], row["variant"], row["m"], row["upstream"]["passed"], flush=True)
    report["rows"] = [item[0] for item in inputs]
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    print("Verified", len(inputs), "source pairs")
    if args.cuda and not all(row["upstream"]["passed"] for row in report["rows"]):
        raise SystemExit("At least one upstream output outside the existing bounds")


if __name__ == "__main__":
    main()
