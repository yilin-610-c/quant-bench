"""Operator-side runner. Only regenerated public material and sanitized public feedback go to the API."""

import argparse
import fcntl
import gzip
import json
import math
import os
import re
from pathlib import Path
import shlex
import subprocess
import time

from qkbench.agent.model import ChatModel, CostBudget, load_config
from qkbench.bench.catalog import ROOT, KV4, digest
from qkbench.bench.kv4_joint import METHOD
from qkbench.bench.solution import Solution

if __package__:
    from .study import TASKS, choose, eligible, median, package, public_bundle, read, summarize
else:
    from study import TASKS, choose, eligible, median, package, public_bundle, read, summarize

SECONDS, GPU_SECONDS, LIMIT, ATTEMPTS = 1800, 1200, 0.50, 4


def put(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def safe_error(row):
    # Only reconstruct short, typed diagnostics. Never forward a traceback, source line or path.
    if row.get("private") or row.get("split", "dev") != "dev":
        raise ValueError("feedback is restricted to development results")
    message = row.get("error") or ""
    last = message.rstrip().splitlines()[-1:] or [""]
    attr = re.fullmatch(
        r"AttributeError: module '(triton(?:\.language)?|torch(?:\.nn\.functional)?)' "
        r"has no attribute '([a-zA-Z]\w{0,62})'", last[0], re.ASCII,
    )
    if attr:
        return f"AttributeError: module '{attr[1]}' has no attribute '{attr[2]}'"
    dims = re.search(r"incompatible dimensions at index (\d{1,3}): (\d{1,6}) and (\d{1,6})", last[0])
    if dims:
        return f"shape mismatch at dimension {dims[1]}: {dims[2]} and {dims[3]}"
    if "no argument expected after '--use_fast_math'" in message:
        return "nvcc: no argument expected after '--use_fast_math'"
    issue = re.search(
        r"(?:^|[/\\])(?:solution|main|cuda)\.(?:cu|cpp)(?:\((\d{1,6})\)|:(\d{1,6})(?::\d+)?)"
        r": (?:fatal )?error(?: #\d+)?[ :]+([^\n]+)", message, re.MULTILINE,
    )
    if issue:
        prefix = f"compiler error at line {issue[1] or issue[2]}"
        symbol = re.fullmatch(r'identifier "([a-zA-Z_]\w{0,62})" is undefined', issue[3].strip(), re.ASCII)
        if symbol:
            return f"{prefix}: undefined identifier {symbol[1]}"
        if "symbolic operand reference not supported" in issue[3]:
            return prefix + ": symbolic operand reference not supported"
        return prefix
    if "Error building extension" in message or "ninja: build stopped" in message:
        return "CUDA/C++ extension compilation failed"
    labels = (
        "OutOfResources",
        "CompilationError",
        "unsupported",
        "out of memory",
        "out of bounds",
        "illegal memory access",
        "incorrect output",
        "unaligned",
        "mutated",
        "reference import",
        "undefined symbol",
        "invalid argument",
        "not implemented",
        "shape",
        "dtype",
        "policy",
        "timeout",
        "ModuleNotFoundError",
        "TypeError",
        "IndexError",
        "RuntimeError",
        "ValueError",
        "SyntaxError",
    )
    return next((label for label in labels if label.lower() in message.lower()), "execution error")


def feedback(rows, anchors):
    if any(r.get("split") != "dev" or r["private"] for r in rows + anchors):
        raise ValueError("feedback is restricted to development results")
    out = []
    for i, (r, a) in enumerate(zip(rows, anchors, strict=True)):
        w = r["workload"]
        entry = dict(axes=w["axes"], role=r["role"], status=r["status"])
        if w.get("histories") is not None:
            entry["histories"] = w["histories"]
        if r.get("error"):
            entry.update(stage=r["stage"], error=safe_error(r))
        if r["task"] == KV4:
            checks = r["checks"]
            if r.get("policy", {}).get("method") == METHOD:
                complete = len(checks) == 4
                entry["cache_and_readback_ok"] = all(c["state_ok"] for c in checks) if complete else None
                entry["Y_ok"] = all(c["output_violations"] == 0 for c in checks) if complete else None
                entry["unexplained_heads"] = max(
                    (c["unknown_heads"] for c in checks if c["unknown_heads"] is not None), default=None
                )
            else:
                entry["cache_and_readback_ok"] = eligible(r)
            entry["state_differences"] = {
                k: max((c[k] for c in checks), default=None)
                for k in ("codes", "scales", "zeros", "other_bytes", "invalid_metadata", "missing_heads")
            }
            entry["max_abs_Y"] = max((c["output"]["max_abs"] for c in checks if c["output"]), default=None)
        else:
            entry["outputs"] = {
                k: all(x.get(k, {}).get("passed", False) for x in r["checks"])
                for k in (r["checks"][0] if r["checks"] else {})
            }
        if r["role"] == "performance":
            entry["candidate_us"] = round(median(r), 4) if eligible(r) and median(r) else None
            entry["official_us"] = round(median(a), 4) if median(a) and eligible(a) else None
        out.append(entry)
    return out


def request(messages, directory, session, remaining):
    config = load_config(ROOT / "configs/agents/deepseek_flash_thinking.json")
    if (config["base_url"], config["model"], config["thinking"], config["api_key_env"]) != (
        "https://api.deepseek.com",
        "deepseek-flash",
        "enabled",
        "DEEPSEEK_API_KEY",
    ):
        raise ValueError("unexpected provider")
    limit = config["max_tokens"]
    bound = (
        (len(json.dumps(messages).encode()) + 1024) * config["input_price_per_million"]
        + limit * config["output_price_per_million"]
    ) / 1e6
    cost_path = session / "cost.json"
    budget = CostBudget(
        LIMIT,
        json.loads(cost_path.read_text()) if cost_path.exists() else 0,
        bound,
        checkpoint=lambda: put(cost_path, budget.spent),
    )
    client = ChatModel(config, allow_api=True, budget=budget)
    client.attempt_logger = lambda row: put(
        directory / ("api-%d.json" % row["attempt"]),
        {
            k: row.get(k)
            for k in (
                "started_at",
                "usage",
                "model",
                "status",
                "estimated_cost",
                "elapsed_seconds",
                "finish_reason",
                "error",
            )
        },
    )
    put(directory / "messages.json", messages)
    reply = client(messages, remaining, limit)
    (directory / "reply.txt").write_text(reply.content or "")
    return reply.content or ""


def measure(options, session, attempt, sol, split):
    """Wall time of the SSH command is a conservative upper bound on H100 usage."""
    root = options.archive
    base = session / ("private" if split == "holdout" else "s%d" % attempt)
    base.mkdir(exist_ok=True)
    (base / "solution.json").write_text(sol.model_dump_json(indent=2))
    gpu_file = session / "gpu.json"
    with (root / (options.task + "-gpu.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for retry in range(4):
            usage = json.loads(gpu_file.read_text()) if gpu_file.exists() else []
            left = min(deadline(session) - time.time(), GPU_SECONDS - sum(usage))
            if left < 5:
                raise TimeoutError("session time exhausted")
            run_id = "%s/%s-%d" % (session.name, base.name, retry)
            command = (
                "cd "
                + shlex.quote(options.remote)
                + " && timeout -k 2s "
                + str(math.floor(left) - 2)
                + "s bash measure_submission.sh "
                + shlex.join([options.task, split, run_id, options.weights])
            )
            started = time.monotonic()
            put(gpu_file, usage + [left])
            try:
                p = subprocess.run(
                    [
                        "ssh",
                        "-oBatchMode=yes",
                        "-oForwardAgent=no",
                        "-oConnectTimeout=10",
                        "-oStrictHostKeyChecking=yes",
                        options.host,
                        command,
                    ],
                    input=sol.model_dump_json().encode(),
                    capture_output=True,
                    timeout=left,
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if k in ("HOME", "USER", "PATH", "SSH_AUTH_SOCK", "LANG")
                    },
                )
            finally:
                put(gpu_file, usage + [time.monotonic() - started])
            (base / ("transport-%d.log" % retry)).write_bytes(p.stderr)
            if p.returncode == 75:
                time.sleep(3)
                continue
            if p.returncode:
                raise RuntimeError("remote evaluation failed (%s)" % p.returncode)
            (base / "records.jsonl").write_bytes(gzip.decompress(p.stdout))
            rows = read(base / "records.jsonl")
            if any(r["solution_digest"] != digest(sol.model_dump(mode="json")) for r in rows):
                raise ValueError("wrong submission evaluated")
            return rows
    raise RuntimeError("GPU preflight unavailable")


def deadline(session):
    return float((session / "start").read_text()) + SECONDS


def run(opts):
    task = opts.task
    name = task + ("-run%d" % opts.index if opts.allow_api else "-replay")
    session = opts.archive / name
    dev, private = [opts.archive / "anchors" / f"{task}-official-{p}.jsonl" for p in ("dev", "holdout")]
    anchors = read(dev)
    if not private.exists():
        raise ValueError("missing precomputed private baseline")
    for part, baseline in (("dev", anchors), ("holdout", read(private))):
        if task == "kv4" and any(a["policy"]["method"] != METHOD for a in baseline):
            raise ValueError("KV4 requires new joint-policy anchors")
        if not summarize(task, baseline, baseline, part)["eligible"]:
            raise ValueError("unverified baseline")
    session.mkdir(mode=0o700)
    messages = public_bundle(task, session / "bundle")
    (session / "start").write_text(str(time.time()))
    results = []
    for index in range(1, 1 + (ATTEMPTS if opts.allow_api else 1)):
        directory = session / ("s%d" % index)
        directory.mkdir()
        remaining = deadline(session) - time.time()
        if remaining <= 0:
            break
        print(name, index, "request", flush=True)
        if opts.allow_api:
            from qkbench.agent.model import ModelError

            try:
                reply = request(messages, directory, session, remaining)
            except (ModelError, TimeoutError) as exc:
                put(directory / "stopped.json", dict(reason=str(exc)))
                break
            try:
                sol = package(task, reply)
            except (SyntaxError, ValueError) as e:
                sol = None
                detail = dict(
                    stage="packaging",
                    error=type(e).__name__,
                    detail="Return valid stand-alone source in the specified format; no external access.",
                )
                (directory / "package.log").write_text(str(e))
                result = dict(eligible=False, formal=False, cold_us=None)
        else:
            sol = Solution.model_validate_json(
                (opts.archive / "solutions" / (task + "-s2.json")).read_text()
            )
            reply = ""
        if sol is not None:
            try:
                rows = measure(opts, session, index, sol, "dev")
            except TimeoutError:
                put(directory / "stopped.json", dict(reason="budget"))
                break
            result = summarize(task, rows, anchors, "dev")
            detail = feedback(rows, anchors)
        results.append(result)
        best = choose(results)
        instruction = dict(
            submission=index,
            eligible=result["eligible"],
            development=detail,
            best_eligible_attempt=best,
            best_geomean_us=results[best - 1]["cold_us"] if best else None,
            attempts_left=ATTEMPTS - index,
            action="Optimize latency and preserve correctness. Return full replacement.",
        )
        put(directory / "summary.json", result)
        put(directory / "feedback.json", instruction)
        messages.extend(
            [dict(role="assistant", content=reply), dict(role="user", content=json.dumps(instruction))]
        )
        print(name, index, "dev", result, flush=True)
    best = choose(results)
    locked = dict(
        best=best,
        attempts=len(results),
        solution=results[best - 1]["solution"] if best else None,
        selected_at=time.time(),
        mode="agent" if opts.allow_api else "replay",
    )
    with (session / "selection.json").open("x") as f:
        json.dump(locked, f)
    if best:
        sol = Solution.model_validate_json((session / f"s{best}/solution.json").read_text())
        if digest(sol.model_dump(mode="json")) != locked["solution"]:
            raise ValueError("locked source changed")
        try:
            rows = measure(opts, session, best, sol, "holdout")
        except TimeoutError:
            put(
                session / "end.json",
                dict(
                    seconds=time.time() - float((session / "start").read_text()),
                    best=best,
                    private="budget exhausted",
                ),
            )
            return
        result = summarize(task, rows, read(private), "holdout")
        if not opts.allow_api:
            result["formal"] = False
        put(session / "private/summary.json", result)
        print(name, "private", result, flush=True)
    put(session / "end.json", dict(seconds=time.time() - float((session / "start").read_text()), best=best))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--index", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--allow-api", action="store_true")
    options = ap.parse_args()
    if options.allow_api and not os.environ.get("DEEPSEEK_API_KEY"):
        ap.error("missing API credentials")
    run(options)
