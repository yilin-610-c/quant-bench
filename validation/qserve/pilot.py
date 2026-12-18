"""Operator CLI for a small manual pilot. No API client or credentials needed."""

import argparse
import json
from pathlib import Path

import torch

from qkbench.bench.catalog import ROOT, CATALOG, read_task
from qkbench.bench.checker import Policy
from qkbench.bench.evaluate import evaluate
from qkbench.bench.sol.solution import Solution


def select(cases, phase, config):
    if phase == "performance":
        return [c for c in cases if c.purpose == "performance" and c.axes["M"] in config["performance_M"]]
    if phase == "private":
        return [c for c in cases if c.purpose == "correctness"]
    return [c for c in cases if c.purpose == "correctness" and not c.projection]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("task")
    cli.add_argument("phase", choices=["dev", "private", "performance"])
    cli.add_argument("--solution", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--weights", type=Path, default=Path("artifacts/weights"))
    cli.add_argument("--baseline-records", type=Path)
    cli.add_argument("--list", action="store_true", help="inspect selection without running a candidate")
    args = cli.parse_args()
    config = json.loads((ROOT / "configs/pilots/qserve_first_pair.json").read_text())
    if args.task not in config["tasks"]:
        cli.error("task outside this pilot")
    task = CATALOG / args.task
    definition, cases = read_task(task)
    cases = select(cases, args.phase, config)
    if args.list:
        print(json.dumps([dict(id=c.uuid, axes=c.axes, purpose=c.purpose) for c in cases]))
        return
    if not args.solution or not args.out:
        cli.error("evaluation requires --solution and a new --out path")
    torch.set_num_threads(4)
    ok = evaluate(
        definition,
        cases,
        Solution.model_validate_json(args.solution.read_text()),
        Policy.model_validate_json((task / "policy.json").read_text()),
        args.weights,
        args.out,
        "cuda",
        args.baseline_records,
        private=args.phase == "private",
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
