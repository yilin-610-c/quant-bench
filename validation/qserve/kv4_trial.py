"""Diagnostic replay of frozen KV4 submissions. No effect on evaluate() or scores."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from qkbench.bench.catalog import CATALOG, ROOT, digest, read_task
from qkbench.bench.inputs import validate
from qkbench.bench.kv4 import compare, fixture
from qkbench.bench.solution import Runner, Solution
from qkbench.bench.workloads import select


def sensitivity(y, gold):
    # Inspect only the floating output. Cache and readback are separate checks.
    y = y.numpy().astype(np.float64)
    delta = np.abs(y - gold)
    bounds = {}
    for a in (.001, .002, .003):
        outside = ~(delta <= a + .001 * np.abs(gold))
        bounds[str(a)] = dict(elements=int(outside.sum()), requests=int(outside.any((1, 2)).sum()))
    return bounds


def checked_state(report):
    return (report["status"] != "failed" and report["readback"]["max_abs"] == 0
            and not any(report[k] for k in ("codes", "scales", "zeros", "missing_heads",
                                             "invalid_metadata", "other_bytes")))


def cases(d, templates, corpus, fresh):
    for label, offsets in (("public", [c.seed for c in templates]), ("fresh", fresh)):
        for case, start in zip(templates, offsets, strict=True):
            for seed in (start, start+1):
                yield label, case, seed, fixture(case, seed)
    for split in ("dev", "holdout"):
        for case in select(corpus, d.name, split, templates[0]):
            yield case.records[0].kind + "-" + split, case, case.seed, case.make(None)


def study_cases(d, templates, root, split):
    from qkbench.bench.suite import select_suite
    for kind in ("qserve-native","qserve-cpu-v2","llama-qkv"):
        batch, _ = select_suite(root, d.name, split, templates, kind)
        for case in batch:
            if hasattr(case, "records"):
                yield kind, case, case.seed, case.make(None)
            elif kind == "qserve-native":
                for seed in (case.seed, case.seed+1):
                    yield "synthetic", case, seed, fixture(case, seed)


def replay(runner, d, axes, args, gold):
    validate(args, d.get_input_shapes(axes), d.inputs, "cpu")
    save_file(dict(zip(d.inputs, args, strict=True)), str(runner.directory / "inputs.safetensors"))
    outputs = [(shape, spec.dtype.value) for shape, spec in zip(
        d.get_output_shapes(axes).values(), d.outputs.values(), strict=True)]
    runner.rpc("stage", inputs=list(d.inputs), outputs=outputs)
    runner.rpc("verify_decode")
    pairs = []
    for i in range(2):
        y = load_file(str(runner.directory / f"result{i}.safetensors"))["0"]
        pages = load_file(str(runner.directory / f"state{i}.safetensors"))["Cache"]
        pairs.append((y, pages))
    if not all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
               for a, b in zip(*pairs, strict=True)):
        raise ValueError("reset did not reproduce the result and the cache")
    y, pages = pairs[0]
    report = compare(args, gold, y, pages)
    return dict(report=report, state_equal=checked_state(report) and np.array_equal(pages.numpy().view(np.uint8), gold.pages), reset_equal=True,
                output_elements=y.numel(), outside=sensitivity(y, gold.y))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("solution", "corpus", "seeds", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--probe-reset", action="store_true", help="native dev batch on H100, outside pilot")
    cli.add_argument("--study", choices=("calibration","validation"))
    a = cli.parse_args()
    if a.study and (a.probe_reset or a.seeds.resolve() != (a.corpus/"suite.json").resolve()):
        cli.error("study uses only its suite.json and no timing")
    d, templates = read_task(CATALOG / "qserve_kv4")
    solution = Solution.model_validate_json(a.solution.read_text())
    if solution.definition != d.name:
        cli.error("wrong definition")
    key = digest(solution.model_dump(mode="json"))
    seeds = json.loads(a.seeds.read_text())
    meta = dict(started=datetime.now(timezone.utc).isoformat(), scored=False, task=d.name,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                solution=solution.name, solution_digest=key, rtol=.001)
    with Runner(solution, "cuda") as runner, a.out.open("x") as log:
        meta["environment"] = runner.rpc("build", spec=solution.spec.model_dump(mode="json"),
                                         key=key, stateful=True)
        source = study_cases(d, templates, a.corpus, a.study) if a.study else cases(d, templates, a.corpus, seeds)
        if a.study:
            meta.update(split=a.study, protocol=digest(seeds))
        for label, case, seed, (args, gold) in source:
            row = dict(meta, source=label, seed=seed, requests=len(case.histories),
                       workload=case.model_dump(mode="json", exclude={"tolerance"}))
            row.update(replay(runner, d, case.axes, args, gold))
            # Probe reproducibility only. No provisional tolerance grants a pass.
            if a.probe_reset and label == "qserve-native-dev" and row["state_equal"]:
                row["probe"] = runner.rpc("probe_decode")
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
        runner.log.flush()
        runner.log.seek(0)
        a.out.with_suffix(".worker.log").write_text(runner.log.read())


if __name__ == "__main__":
    main()
