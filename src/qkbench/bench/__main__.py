import argparse
import json
from pathlib import Path
import sys
import torch

from .builder import build
from .catalog import read_task
from .checker import Policy
from .evaluate import evaluate
from .inputs import prepare_checkpoint
from .solution import Solution, official_solution
from .kv4_baseline import DEFAULT_ADAPTER, DIGESTS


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
            candidate = p.add_mutually_exclusive_group(required=True)
            candidate.add_argument("--solution", type=Path)
            candidate.add_argument("--check-reference", action="store_true",
                                   help="CPU self-check with the public reference on a fixed corpus")
            p.add_argument("--policy", type=Path)
            p.add_argument("--weights", type=Path, default=Path("artifacts/weights"))
            p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            p.add_argument(
                "--set", choices=["all", "synthetic", "real", "correctness", "performance"], default="all"
            )
            p.add_argument("--baseline-records", type=Path)
            p.add_argument("--workloads", type=Path, help="input-only corpus from build-workloads")
            p.add_argument("--suite", choices=["corpus-2"], help="use frozen scenarios and held-out split")
            p.add_argument("--captures", type=Path, help="paired FFN manifest for correctness replay only")
            p.add_argument("--kv4-projections", type=Path, help="replay four layer-0 QKV records in one split")
            p.add_argument("--split", choices=["dev", "holdout"])
            p.add_argument("--hybrid-down", action="store_true", help="pair Llama layer 0 with G128 down weights")
            p.add_argument("--fresh-seeds", action="store_true")
    p = cmds.add_parser("build-workloads", help="validate and combine local capture directories")
    p.add_argument("--source", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--freeze-suite", action="store_true")
    p = cmds.add_parser("list-workloads", help="compare development and private coverage without exporting inputs")
    p.add_argument("--workloads", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = cmds.add_parser("prepare-weights")
    p.add_argument("r1_layer", type=Path)
    p.add_argument("out", type=Path)
    p = cmds.add_parser("package-baseline")
    p.add_argument("--adapter", choices=tuple(DIGESTS),
                   help=f"KV4 only. Default {DEFAULT_ADAPTER}. Use original for historical replay.")
    p.add_argument("--task", choices=["gemm","swiglu","kv4"], default="gemm")
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p = cmds.add_parser("package-python")
    p.add_argument("task", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--triton", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.command == "list-workloads":
        from .inventory import export_inventory
        print(json.dumps(export_inventory(args.workloads, args.out), indent=2))
        return
    if args.command == "build-workloads":
        from .workloads import build_workloads
        print(json.dumps(build_workloads(args.source, args.out), indent=2))
        if args.freeze_suite:
            from .suite import freeze
            freeze(args.out)
        return
    if args.command == "prepare-weights":
        prepare_checkpoint(args.r1_layer, args.out)
        return
    if args.command == "package-baseline":
        if args.adapter and args.task != "kv4":
            cli.error("--adapter requires --task kv4")
        sol = official_solution(args.source, args.task, adapter=args.adapter)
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
        suite = None
        if args.suite:
            from .suite import select_suite
            if (not args.workloads or not args.split or args.hybrid_down or args.set != "all"
                    or args.policy or args.captures or args.fresh_seeds or args.kv4_projections or args.baseline_records):
                cli.error("use --suite corpus-2 with --workloads, --split and the unmodified policy")
            cases, suite = select_suite(args.workloads, definition.name, args.split, cases)
        elif args.workloads:
            from .workloads import select
            timing = args.set == "performance"
            if (args.captures or args.kv4_projections or not args.split or args.fresh_seeds
                    or args.set not in ("all", "correctness", "performance")
                    or (args.baseline_records and not timing) or (timing and args.device != "cuda")):
                cli.error("--workloads needs one fixed --split; optional performance requires --device cuda")
            cases = select(args.workloads, definition.name, args.split, cases[0], args.hybrid_down, timing)
        else:
            cases = [
                c
                for c in cases
                if args.set == "all"
                or args.set == c.purpose
                or (args.set == "real" and c.projection)
                or (args.set == "synthetic" and not c.projection)
            ]
        if args.kv4_projections:
            from .catalog import KV4
            if (args.captures or args.task is None or definition.name != KV4 or not args.split
                    or args.hybrid_down or args.fresh_seeds or args.set != "all"):
                cli.error("select one fixed KV4 projection split without other input options")
        elif args.captures:
            from .captured import read_captures
            if args.set != "all" or args.baseline_records or args.fresh_seeds or not args.split:
                cli.error("captures require --split and cannot use --set, --baseline-records or --fresh-seeds")
            cases = read_captures(args.captures, definition.name, args.split, args.hybrid_down)
        elif not args.workloads and (args.split or args.hybrid_down):
            cli.error("--split and --hybrid-down require --captures or --workloads")
        if not cases:
            cli.error("empty workload selection")
        if args.check_reference:
            if not args.workloads or args.device != "cpu" or args.policy:
                cli.error("--check-reference uses CPU, --workloads and the task's original policy")
            sol = Solution(name="reference", definition=definition.name, author="qkbench",
                           spec=dict(languages=["pytorch"], target_hardware=["LOCAL"],
                                     entry_point="reference.py::run", destination_passing_style=False),
                           sources=[dict(path="reference.py", content=definition.reference)])
        else:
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
            (args.kv4_projections, args.split) if args.kv4_projections else None,
            suite=suite,
        ):
            sys.exit(1)


if __name__ == "__main__":
    main()
