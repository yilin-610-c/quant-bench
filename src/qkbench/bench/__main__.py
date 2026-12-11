import argparse
from pathlib import Path
import sys
import torch

from .builder import build
from .catalog import read_task
from .checker import Policy
from .evaluate import evaluate
from .inputs import prepare_checkpoint
from .solution import Solution, official_solution


def main():
    cli = argparse.ArgumentParser(description="Quantization kernel benchmark")
    cmds = cli.add_subparsers(dest="command", required=True)
    for cmd in ("build-problem", "evaluate"):
        p = cmds.add_parser(cmd)
        p.add_argument(
            "--task", type=Path, required=True, help="directory containing definition.json and workload.jsonl"
        )
        p.add_argument("--out", type=Path, required=True)
        if cmd == "evaluate":
            p.add_argument("--solution", type=Path, required=True)
            p.add_argument("--policy", type=Path)
            p.add_argument("--weights", type=Path, default=Path("artifacts/weights"))
            p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            p.add_argument(
                "--set", choices=["all", "synthetic", "real", "correctness", "performance"], default="all"
            )
            p.add_argument("--baseline-records", type=Path)
            p.add_argument("--fresh-seeds", action="store_true")
    p = cmds.add_parser("prepare-weights")
    p.add_argument("r1_layer", type=Path)
    p.add_argument("out", type=Path)
    p = cmds.add_parser("package-baseline")
    p.add_argument("--task", choices=["gemm","swiglu"], default="gemm")
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p = cmds.add_parser("package-python")
    p.add_argument("task", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--triton", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.command == "prepare-weights":
        prepare_checkpoint(args.r1_layer, args.out)
        return
    if args.command == "package-baseline":
        sol = official_solution(args.source, args.task)
        args.out.write_text(sol.model_dump_json(indent=2))
        return
    definition, cases = read_task(args.task)
    if args.command == "package-python":
        f = args.source
        sol = Solution(
            name=f.stem,
            definition=definition.name,
            author="qkbench",
            spec=dict(
                languages=["triton" if args.triton else "pytorch"],
                target_hardware=["LOCAL"],
                entry_point=f.name + "::run",
            ),
            sources=[dict(path=f.name, content=f.read_text())],
        )
        args.out.write_text(sol.model_dump_json(indent=2))
    elif args.command == "build-problem":
        build(args.task, args.out, definition, cases)
    else:
        cases = [
            c
            for c in cases
            if args.set == "all"
            or args.set == c.purpose
            or (args.set == "real" and c.projection)
            or (args.set == "synthetic" and not c.projection)
        ]
        if not cases:
            cli.error("empty workload selection")
        sol = Solution.model_validate_json(args.solution.read_text())
        policy = Policy.model_validate_json((args.policy or args.task / "policy.json").read_text())
        if not evaluate(
            definition,
            cases,
            sol,
            policy,
            args.weights,
            args.out,
            args.device,
            args.baseline_records,
            args.fresh_seeds,
        ):
            sys.exit(1)


if __name__ == "__main__":
    main()
