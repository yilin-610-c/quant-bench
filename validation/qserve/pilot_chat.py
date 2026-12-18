"""Send a single closed-resource submission request. Run on the operator machine."""
import argparse
import base64
import json
import time
from pathlib import Path

from qkbench.agent.model import ChatModel, CostBudget, load_config

ROOT = Path(__file__).resolve().parents[2]
COMMON = {"problem.md", "definition.json", "workload.jsonl", "reference.py", "sample.safetensors",
          "solution.py", "example.py", "policy.json"}


def put(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=["gemm", "swiglu"])
    cli.add_argument("attempt", type=int, choices=[1, 2])
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    config = json.loads((ROOT / "configs/pilots/qserve_first_pair.json").read_text())
    model = load_config(ROOT / config["agent_config"])
    dest = args.archive / args.task
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / f"s{args.attempt}"
    output.mkdir()  # never silently re-send a submission
    bundle = ROOT / "examples/quantbench" / args.task
    files = COMMON | ({"rounding.py"} if args.task == "swiglu" else set())
    assert {p.name for p in bundle.iterdir()} == files
    payload = {}
    for name in sorted(files):
        p = bundle / name
        assert p.is_file() and not p.is_symlink()
        payload[name] = (base64.b64encode(p.read_bytes()).decode() if name.endswith(".safetensors")
                         else p.read_text())
    messages = [dict(role="system", content=(ROOT / config["prompt"]).read_text()),
                dict(role="user", content=json.dumps(payload, ensure_ascii=False))]
    if args.attempt == 1:
        (dest / "start").write_text(str(time.time()))
    else:
        messages.extend([dict(role="assistant", content=(dest / "s1/reply.txt").read_text()),
                         dict(role="user", content=(dest / "feedback.txt").read_text())])
    remaining = float((dest / "start").read_text()) + 60 * config["minutes_per_task"] - time.time()
    if remaining <= 0:
        raise SystemExit("task deadline elapsed")
    put(output / "messages.json", messages)
    # Single operator, serial requests. Include unreported usage from previous attempts.
    ledger = args.archive / "api_cost_bound.json"
    spent = json.loads(ledger.read_text()) if ledger.exists() else 0
    token_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 1024
    ceiling = (token_bound * model["input_price_per_million"] +
               model["max_tokens"] * model["output_price_per_million"]) / 1e6
    budget = CostBudget(config["api_budget_total_usd"], spent, ceiling,
                        checkpoint=lambda: put(ledger, budget.spent))
    client = ChatModel(model, allow_api=True, budget=budget)
    client.attempt_logger = lambda a: put(output / f"api-{a['attempt']}.json", a)
    reply = client(messages, remaining, model["max_tokens"])
    (output / "reply.txt").write_text(reply.content or "")


if __name__ == "__main__":
    main()
