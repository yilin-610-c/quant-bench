"""Read-only corpus-2 replay for the KV4 acceptance study. No timing or scoring."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from qkbench.bench.catalog import CATALOG, ROOT, digest, read_task
from qkbench.bench.inputs import validate
from qkbench.bench.kv4 import fixture, compare
from qkbench.bench.solution import Runner, Solution
from qkbench.bench.suite import select_suite
from qkbench.harness.gpu_state import idle, inventory

FROZEN = "f0e298aca5eb54ddce5bfe8fbf0ac3a8f2144e06"
D, T = read_task(CATALOG / "qserve_kv4")


def get(path):
    return json.loads(path.read_text())


def put(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def source(path):
    sol = Solution.model_validate_json(path.read_text())
    return sol, digest(sol.model_dump(mode="json"))


def prepare(archive, out):
    """Use the original lock, never open unseen private data for non-selected programs."""
    programs, skipped = {}, []
    store = out / "programs"
    store.mkdir()
    for label, name in (("official", "official"), ("prior1", "s1"), ("prior2", "s2")):
        path = archive / f"solutions/kv4-{name}.json"
        _, key = source(path)
        groups = ["calibration", "validation"]
        if label != "prior1":
            groups += ["dev", "holdout"]
        programs[label] = dict(key=key, groups=groups + ["fresh"])
        shutil.copyfile(path, store / f"{label}.json")
    for r in (1, 2, 3):
        run = archive / f"kv4-run{r}"
        lock = get(run / "selection.json")
        for stage in range(1, lock["attempts"] + 1):
            folder = run / f"s{stage}"
            label = f"r{r}s{stage}"
            _, key = source(folder / "solution.json")
            records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
            if len(records) != 10 or any(row["solution_digest"] != key for row in records):
                raise ValueError("incomplete campaign records")
            if not any(row["checks"] for row in records):
                skipped.append(label)
                continue
            groups = ["dev"]
            if stage == lock["best"]:
                if key != lock["solution"] or key != source(run / "private/solution.json")[1]:
                    raise ValueError("private lock mismatch")
                groups.append("holdout")
            programs[label] = dict(key=key, groups=groups + ["fresh"])
            shutil.copyfile(folder / "solution.json", store / f"{label}.json")
    if len(programs) != 14 or skipped != ["r3s2"]:
        raise ValueError("unexpected corpus-2 submissions")
    put(
        out / "study.json",
        dict(
            protocol=digest(get(archive / "data/suite.json")),
            programs=programs,
            skipped=skipped,
            fresh=[secrets.randbits(62) for _ in range(12)],
            bounds=[0.001, 0.002, 0.003],
            rtol=0.001,
            primary=0.002,
            metadata_atol=0.002,
            metadata_rtol=0.001,
        ),
    )


def inputs(archive, plan, groups, trace=False):
    data = archive / "data"
    if digest(get(data / "suite.json")) != plan["protocol"]:
        raise ValueError("wrong frozen corpus")

    def emit(split, i, variant, case, seed, kind):
        projected = hasattr(case, "records")
        args, gold = case.make(None) if projected else fixture(case, seed)
        validate(args, D.get_input_shapes(case.axes), D.inputs, "cpu")
        h = hashlib.sha256()
        for x in args:
            h.update(x.numpy().tobytes())
        return (
            dict(
                id=f"{split}-{i:02}-{variant}",
                split=split,
                seed=int(seed),
                origin=kind,
                histories=case.histories,
                inputs=h.hexdigest(),
            ),
            args,
            gold,
        )

    for split in groups:
        if split == "fresh":
            for j, seed in enumerate(plan["fresh"]):
                yield emit(split, j, 0, T[j % len(T)], seed, "synthetic")
        elif split in ("dev", "holdout"):
            cases, _ = select_suite(data, D.name, split, T)
            for i, c in enumerate(cases):
                for v in (0, 1):
                    yield emit(
                        split,
                        i,
                        v,
                        c.alternate if v and hasattr(c, "records") else c,
                        c.seed + v,
                        "qserve-native" if hasattr(c, "records") else "synthetic",
                    )
        else:
            i = 0
            for kind in ("qserve-native", "qserve-cpu-v2", "llama-qkv"):
                cases, _ = select_suite(data, D.name, split, T, kind)
                for c in cases:
                    model = hasattr(c, "records")
                    if not model and kind != "qserve-native":
                        continue
                    for v in range(1 if model else 2):
                        if not trace or (split, i) in (("calibration", 23), ("validation", 22)):
                            yield emit(split, i, 0, c, c.seed + v, kind if model else "synthetic")
                        i += 1


def choose_card():
    xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=10)
    cards = ET.fromstring(xml).findall("gpu")
    choices = [
        i
        for i, x in enumerate(inventory(xml))
        if "H100" in cards[i].findtext("product_name", "") and idle(x)
    ]
    if not choices:
        raise SystemExit(75)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(choices[-1])


def run_one(runner, args, gold):
    path = runner.directory
    save_file(dict(zip(D.inputs, args, strict=True)), str(path / "inputs.safetensors"))
    runner.rpc("stage", inputs=list(D.inputs), outputs=[(list(gold.y.shape), "float16")])
    runner.rpc("verify_decode")

    def read(index):
        y = load_file(str(path / f"result{index}.safetensors"))["0"]
        state = load_file(str(path / f"state{index}.safetensors"))["Cache"]
        return y, state

    y, state = read(0)
    if not all(
        torch.equal(left.view(torch.uint8), right.view(torch.uint8))
        for left, right in zip((y, state), read(1))
    ):
        raise ValueError("non-reproducible candidate")
    report = compare(args, gold, y, state)
    cache = state.numpy().view(np.uint8)
    return report, y.numpy(), cache


def collect(archive, out, name, trace=False):
    plan = get(out / "study.json")
    entry = plan["programs"][name]
    sol, key = source(out / "programs" / (name + ".json"))
    if entry["key"] != key:
        raise ValueError("wrong source")
    groups = entry["groups"]
    label = name
    if trace:
        if name != "official":
            raise ValueError("trace only the official source")
        from kv4_trace import instrument

        sol = instrument(sol)
        groups = ["calibration", "validation"]
        label = "trace"
    build = digest(sol.model_dump(mode="json"))
    target = out / "raw" / label
    target.mkdir(exist_ok=True)
    if (target / "complete.json").exists():
        raise FileExistsError("replay already finished")
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if commit != FROZEN or subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]):
        raise ValueError("use clean frozen harness")
    choose_card()
    records = []
    with Runner(sol, "cuda", timeout=300) as runner:
        env = runner.rpc("build", spec=sol.spec.model_dump(mode="json"), key=build, stateful=True)
        for meta, args, gold in inputs(archive, plan, groups, trace):
            mark = os.fstat(runner.log.fileno()).st_size
            report, y, cache = run_one(runner, args, gold)
            item = meta["id"]
            arrays = dict(y=y, slots=cache[gold.writable])
            if report["other_bytes"]:
                arrays["full"] = cache
            np.savez_compressed(target / (item + ".npz"), **arrays)
            if trace:
                from kv4_trace import capture

                capture(runner, mark, target, item)
            records.append(dict(**meta, report=report))
            if report["codes"] + report["zeros"] + report["scales"] or trace:
                print(label, item, report, flush=True)
    put(
        target / "complete.json",
        dict(
            name=label,
            key=key,
            build=build,
            harness=commit,
            protocol=plan["protocol"],
            env={k: env[k] for k in ("gpu", "torch", "cuda", "triton", "nvcc")},
            records=records,
        ),
    )
    print(label, len(records), "inputs verified twice", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--program")
    modes.add_argument("--trace", action="store_true")
    opts = ap.parse_args()
    if opts.prepare:
        prepare(opts.archive, opts.out)
    else:
        collect(opts.archive, opts.out, opts.program or "official", opts.trace)
