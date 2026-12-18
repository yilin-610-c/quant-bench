"""Recompute locks, eligibility and per-scenario timing from the frozen H100 records."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median as sample_median

from qkbench.bench.catalog import digest
from qkbench.bench.solution import Solution

if __package__:
    from .study import TASKS, choose, read, summarize, eligible, median, package
else:
    from study import TASKS, choose, read, summarize, eligible, median, package


def get(path):
    return json.loads(path.read_text())


def describe(task, row):
    w = row["workload"]
    axes = w["axes"]
    if task == "kv4":
        return ",".join(map(str, w["histories"]))
    if task == "swiglu":
        return f"I{axes['I']} · M{axes['M']}"
    name = w.get("projection") or f"N{axes['N']} K{axes['K']}"
    return f"{name.removesuffix('_proj')} · M{axes['M']}"


def implementation(solution, rows):
    """Distinguish declared language from observed launches; review ambiguous paths manually."""
    text = "\n".join(f.content for f in solution.sources)
    traces = [r["execution"] for r in rows if "execution" in r]
    if not traces:
        return "未完成执行"
    launches = [set(t["calls"]) for t in traces]
    if any("triton.run" in s for s in launches):
        return "Triton" if all("triton.run" in s for s in launches) else "Triton 与回退"
    if "_fallback(" in text and all("torch.double" in s for s in launches):
        return "PyTorch 回退"
    if "__global__" in text and ("load_inline" in text or traces[0]["entry"] == "torch-binding"):
        return "CUDA C++"
    return "PyTorch" if "triton" not in text else "需复核"


def check_timing(row):
    timing = row.get("performance") or row.get("diagnostic_timing")
    if timing is None:
        return
    if (
        row["dirty"]
        or timing["warmup"] != 10
        or timing["repeats"] != 100
        or row["role"] != "performance"
        or len(timing["latency"]) != 2
        or not row["environment"]["gpu"].startswith("NVIDIA H100")
    ):
        raise ValueError("timing provenance missing")
    for mode, v in timing["latency"].items():
        values = [q["gpu_us"] for q in v["samples"]]
        if (
            len(values) != 100
            or not all(math.isfinite(z) and z > 0 for z in values)
            or not math.isclose(sample_median(values), v["median_us"], rel_tol=1e-8)
        ):
            raise ValueError("invalid samples: " + mode)


def error_kind(rows):
    fails = [r for r in rows if not eligible(r)]
    if not fails:
        return None
    first = fails[0]
    text = first.get("error", "").lower()
    if "illegal memory access" in text:
        return "GPU 访存异常"
    if "ninja: build stopped" in text or "compilationerror" in text or first.get("stage") == "build":
        return "编译或加载失败"
    if "rejected by policy" in text:
        return "数值检查未通过"
    if any(c.get("output_violations") for c in first["checks"]):
        return "当前注意力输出超限"
    if first["status"] == "review":
        return "缓存或读回差异"
    return "执行或接口异常"


def analyze(root, task, folder, split):
    rows = read(folder / "records.jsonl")
    anchors = read(root / "anchors" / f"{task}-official-{split}.jsonl")
    result = summarize(task, rows, anchors, split)
    sol = Solution.model_validate_json((folder / "solution.json").read_text())
    if digest(sol.model_dump(mode="json")) != result["solution"]:
        raise ValueError("wrong source")
    result.update(
        backend=implementation(sol, rows),
        issue=error_kind(rows),
        states=Counter(r["status"] for r in rows),
        timing=[],
    )
    for r, base in zip(rows, anchors, strict=True):
        check_timing(r)
        check_timing(base)
        if r["role"] != "performance":
            continue
        p = r.get("performance") or r.get("diagnostic_timing")
        result["timing"].append(
            dict(
                scene=describe(task, r),
                origin=r["origin"],
                status=r["status"],
                cold_us=median(r),
                warm_us=p["latency"].get("warm", p["latency"].get("no_eviction"))["median_us"]
                if p
                else None,
                baseline_us=median(base),
                comparable=eligible(r) and bool(median(r)),
            )
        )
    if task == "kv4":
        if rows[0]["policy"]["method"] == "kv4-joint-v1":
            result["joint_policy"] = True
        checks = [c for r in rows for c in r["checks"]]
        result.update(
            state_changes=sum(not c["cache_equal"] for c in checks),
            max_abs=max([c["output"]["max_abs"] for c in checks if c["output"]], default=None),
        )
    return result


def setup_replay(root, task, reply):
    """Only attribute a rejected submission to packaging when the exact source passed replay."""
    audit = root / "setup-check/audit.json"
    if not audit.is_file():
        return False
    try:
        source = digest(package(task, reply).model_dump(mode="json"))
    except (SyntaxError, ValueError):
        return False
    outcome = get(audit)
    return (
        outcome["solution"] == source and outcome["eligible"] and outcome["checked"] == outcome["total"] > 0
    )


def annotate(root, rec):
    # Diagnose the exact archived submission, without altering how the original lock was chosen.
    norm = root / "normalization-2.json"
    offset = root / "offset-check.json"
    if norm.is_file():
        diagnostic = get(norm)
        runs = [c for pair in diagnostic["checks"] for c in pair]
        if (
            rec.get("solution") == diagnostic["solution"]
            and runs
            and all(c["direct"] == 0 and c["repeated"] == c["elements"] > 0 for c in runs)
        ):
            rec.update(issue="分母重复求和", confirmed_error=True, evidence=norm.name)
    if offset.is_file():
        diagnostic = get(offset)
        cases = diagnostic["cases"]
        if (
            rec.get("solution") == diagnostic["solution"]
            and cases
            and all(
                c["runs"]
                and all(r["contract_matches"] < r["predicted_matches"] == r["elements"] for r in c["runs"])
                for c in cases
            )
        ):
            rec.update(issue="偏移多加 128", confirmed_error=True, evidence=offset.name)


def session(root, task, index):
    run = root / f"{task}-run{index}"
    end = get(run / "end.json")
    selection = get(run / "selection.json")
    candidates = []
    for num in range(1, selection["attempts"] + 1):
        folder = run / f"s{num}"
        if (folder / "records.jsonl").exists():
            rec = analyze(root, task, folder, "dev")
            reply = (folder / "reply.txt").read_text()
            if digest(package(task, reply).model_dump(mode="json")) != rec["solution"]:
                raise ValueError("measured source differs from the agent reply")
            annotate(root, rec)
        else:
            empty = not (folder / "reply.txt").read_text().strip()
            issue = (
                "生成额度耗尽"
                if empty and get(folder / "api-1.json")["finish_reason"] == "length"
                else "打包拦截"
            )
            if empty and issue == "打包拦截":
                issue = "无代码回复"
            if not empty and setup_replay(root, task, (folder / "reply.txt").read_text()):
                issue = "打包误拒"
            rec = dict(eligible=False, cold_us=None, issue=issue, backend=None, ratio=None, timing=[])
        candidates.append(rec)
    best = choose(candidates)
    if selection["best"] != best or selection["attempts"] > 4 or end["best"] != best:
        raise ValueError("selection differs from the public rule")
    private = None
    if bool(best) != (run / "private/records.jsonl").is_file() and not end.get("private"):
        raise ValueError("private evaluation missing or unexpected")
    if best and (run / "private/records.jsonl").exists():
        private = analyze(root, task, run / "private", "holdout")
        if (
            private["solution"] != selection["solution"]
            or private["solution"] != candidates[best - 1]["solution"]
        ):
            raise ValueError("private solution changed")
    history = get(run / "s1/messages.json")
    if [m["role"] for m in history] != ["system", "user"]:
        raise ValueError("wrong start")
    for i in range(1, len(candidates) + 1):
        folder = run / f"s{i}"
        if get(folder / "messages.json") != history:
            raise ValueError("reply or public feedback mismatch")
        history.extend(
            [
                dict(role="assistant", content=(folder / "reply.txt").read_text()),
                dict(role="user", content=json.dumps(get(folder / "feedback.json"))),
            ]
        )
    gpu = sum(get(run / "gpu.json")) if (run / "gpu.json").exists() else 0
    costs = get(run / "cost.json")
    api = [get(p) for p in run.glob("s*/api-*.json")]
    if not math.isclose(costs, sum(a["estimated_cost"] for a in api), rel_tol=1e-7):
        raise ValueError("request and session costs differ")
    if gpu > 1200 or costs > 0.50 + 1e-8 or end["seconds"] > 1801:
        raise ValueError("budget exceeded")
    flags = [r["issue"] for r in candidates if r["issue"] == "打包误拒"]
    if private and flags:
        private.update(formal=False, screening_affected=True)
    if private and best and candidates[best - 1].get("confirmed_error"):
        private.update(issue=candidates[best - 1]["issue"], confirmed_error=True)
    return dict(
        task=task,
        run=index,
        attempts=candidates,
        best=best,
        private=private,
        clean=not flags,
        seconds=end["seconds"],
        gpu_seconds=gpu,
        cost_usd=costs,
        requests=len(api),
        prompt_tokens=sum((a["usage"] or {}).get("prompt_tokens", 0) for a in api),
        completion_tokens=sum((a["usage"] or {}).get("completion_tokens", 0) for a in api),
    )


def calibration(root):
    result = []
    for f in sorted((root / "analysis").glob("*.jsonl")):
        rows = read(f)
        if len(rows) != 26:
            raise ValueError("partial calibration")
        result.append(
            dict(
                label=f.stem,
                commit=rows[0]["commit"],
                batches=len(rows),
                state_equal=sum(r["state_equal"] for r in rows),
                native_equal=sum(r["state_equal"] for r in rows if r["source"] == "qserve-native"),
                native_batches=sum(r["source"] == "qserve-native" for r in rows),
                max_abs=max(r["report"]["output"]["max_abs"] for r in rows),
                outside={
                    k: sum(r["outside"][k]["elements"] for r in rows) for k in ("0.001", "0.002", "0.003")
                },
            )
        )
    return result


def report(root, partial=False):
    base = read(root / "anchors/gemm-official-dev.jsonl")[0]
    runs = []
    for t in TASKS:
        for i in range(1, 4):
            if partial and not (root / f"{t}-run{i}/end.json").exists():
                continue
            runs.append(session(root, t, i))
    return dict(
        protocol=base["suite"]["protocol"],
        commit=base["commit"],
        environment={
            k: base["environment"][k] for k in ("gpu", "cuda", "driver", "torch", "triton", "python")
        },
        timing="Default-stream CUDA events, cold L2, 10 warmups, 100 samples per scenario, geometric mean of medians",
        sources=get(root / "data/summary.json"),
        calibration=calibration(root),
        sessions=runs,
        model="deepseek-flash",
        requests=sum(r["requests"] for r in runs),
        cost_usd=sum(r["cost_usd"] for r in runs),
        gpu_seconds=sum(r["gpu_seconds"] for r in runs),
    )


def export(data, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    with (output / "timings.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "task",
                "session",
                "split",
                "attempt",
                "selected",
                "mode",
                "backend",
                "protocol_eligible",
                "issue",
                "scene",
                "source",
                "status",
                "cold_us",
                "no_eviction_us",
                "official_us",
                "timing_available_and_eligible",
                "commit",
                "gpu",
                "torch",
                "cuda",
                "triton",
                "driver",
                "timer",
            ]
        )
        for r in data["sessions"]:
            mode = "pilot" if r["clean"] else "screening-affected"
            if r["task"] == "kv4" and not any(
                a and a.get("joint_policy") for a in r["attempts"]
            ):
                mode = "diagnostic"
            for i, a in enumerate(r["attempts"] + [r["private"]], 1):
                if not a:
                    continue
                private = i > len(r["attempts"])
                for t in a["timing"]:
                    writer.writerow(
                        [
                            r["task"],
                            r["run"],
                            "private" if private else "dev",
                            r["best"] if private else i,
                            private or r["best"] == i,
                            mode,
                            a["backend"],
                            a["eligible"],
                            a.get("issue"),
                            *t.values(),
                            data["commit"],
                            *(data["environment"][k] for k in ("gpu", "torch", "cuda", "triton", "driver")),
                            data["timing"],
                        ]
                    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--partial", action="store_true")
    opts = ap.parse_args()
    data = report(opts.archive, opts.partial)
    export(data, opts.out)
    print(len(data["sessions"]), "sessions verified")
