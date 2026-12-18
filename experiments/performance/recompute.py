"""Recompute per-workload comparisons using the benchmark's original lock and timing checks.
Run in the qserve-r4 Python environment. Inputs are read-only, and no GPU or API is used.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np
from qkbench.agent.qserve.study import ARCHIVE_BASES as BASES, TASKS, compatible, eligible, read, summarize_archive as summarize
from validation.qserve.study_report import check_timing, session

TASK = {"gemm": "T1", "swiglu": "T2", "kv4": "T3"}
CASES = {"T1": (16, 9), "T2": (12, 9), "T3": (10, 5)}
ORDERS = ("0123", "2301", "3012")
DIMS = ("gpu", "cuda", "torch", "triton", "driver", "sm", "python")


def csvout(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def measure(r):
    check_timing(r)
    t = r["performance"]
    if not t:
        return {}
    assert all(t[k]["status"] == "ok" and t[k]["other_compute_processes"] == 0 for k in ("pre", "post"))
    for mode, v in t["latency"].items():
        q = [x["gpu_us"] for x in v["samples"]]
        pct = np.percentile(q, [10, 50, 90])
        assert np.allclose(pct, [v[k] for k in ("p10_us", "median_us", "p90_us")], rtol=1e-9, atol=1e-10)
    return {k: t["latency"]["cold_l2"][k] for k in ("p10_us", "median_us", "p90_us")}


def check_suite(task, rows, anchor, scenario, source_id, rev):
    code = TASK[task]
    assert len(rows) == len(anchor) == CASES[code][0]
    assert len({r["case_digest"] for r in rows}) == len(rows)
    assert sum(r["role"] == "performance" for r in rows) == CASES[code][1]
    for index, (r, a) in enumerate(zip(rows, anchor, strict=True)):
        label = f"{code}-{index:02d}"
        chart = scenario[label]
        assert r["role"] == chart["purpose"] and r["task"] == TASKS[task]
        assert r["suite"]["version"] == "corpus-2" and r["split"] == "holdout" and r["private"]
        assert r["solution_digest"] == source_id and r["commit"] == rev and not r["dirty"]
        assert all(
            r.get(k) == a.get(k)
            for k in (
                "activation_digest",
                "alternate_digest",
                "origin",
                "case_digest",
                "workload",
                "effective_seed",
            )
        )
        assert compatible(r, a), label
        if code == "T3":
            assert r["policy"]["method"] == "kv4-joint-v1" and r["timer_version"] == "kv4-reset-v1"
            assert tuple(r["workload"]["histories"]) == tuple(map(int, chart["history"].split()))
        if r["role"] == "performance":
            axes = {k: int(x) for k, x in (v.split("=") for v in chart["axes"].split())}
            assert axes == r["workload"]["axes"] and r["origin"] == chart["source"]
            w = r["workload"]
            sources = w["projection_sources"] if code == "T3" else [w["source"]]
            assert sources and all(
                source["model_id"] == chart["model"]
                and str(source["layer"]) == chart["layer"]
                and source["split"] == "holdout"
                for source in sources
            )
            if code == "T1":
                assert r["workload"]["projection"] == chart["input"]
        if r.get("performance"):
            assert r["role"] == "performance" and eligible(r)
            measure(r)
    return summarize(task, rows, anchor, "holdout")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path, help="workload-lab directory with corpus-2 and performance-p0")
    p.add_argument("output", type=Path)
    p.add_argument("--archive-only", action="store_true", help="validate T1 and T2 before T3 completes")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    root = args.archive / "corpus-2"
    replay = args.archive / "performance-p0"
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with (replay / "scenarios.csv").open(encoding="utf-8-sig") as f:
        scenarios = {r["scenario"]: r for r in csv.DictReader(f)}
    assert len(scenarios) == 38
    pairs, rounds, audit, excluded, meta = [], [], [], [], {}
    for t, code in TASK.items():
        if args.archive_only and t == "kv4":
            continue
        prior = read(root / f"anchors/{t}-official-holdout.jsonl")
        locked = {n: session(root, t, n) for n in (1, 2, 3)}
        rev = (replay / "rev").read_text().strip() if t == "kv4" else prior[0]["commit"]
        assert [n for n, r in locked.items() if not r["clean"]] == ([1] if t == "swiglu" else [])
        for lap in range(1, 4 if t == "kv4" else 2):
            if t == "kv4":
                attempt = (replay / f"round-{lap}.ok").read_text().strip()
                assert attempt.startswith(f"r{lap}-try")
                loc = replay / "sessions" / attempt
                assert all(
                    (loc / str(n) / "card").read_text() == (replay / "card").read_text() for n in range(4)
                )
                batch = {n: read(loc / str(n) / "records.jsonl") for n in range(4)}
                actual = sorted(batch, key=lambda i: batch[i][0]["started_utc"])
                assert "".join(map(str, actual)) == ORDERS[lap - 1]
                assert [r["case_digest"] for r in batch[0]] == [r["case_digest"] for r in prior]
                assert all(x["suite"] == y["suite"] for x, y in zip(prior, batch[0], strict=True))
                source = f"performance-p0/sessions/{attempt}"
            else:
                batch = {0: prior, **{n: read(root / f"{t}-run{n}/private/records.jsonl") for n in locked}}
                source = "corpus-2"
            base = batch[0]
            env = base[0]["environment"]
            setup = dict(
                commit=rev,
                checker=base[0]["policy"]["method"],
                timer=base[0]["timer_version"],
                suite=base[0]["suite"],
                environment={k: env[k] for k in DIMS},
                primary="cold_l2",
                event="CUDA default stream",
                warmups=10,
                measured=100,
                unit="us",
            )
            assert meta.setdefault(code, setup) == setup
            for n, rows in batch.items():
                rec = locked[n] if n else None
                if t == "kv4" and n:
                    previous = read(root / f"kv4-run{n}/private/records.jsonl")
                    assert all(
                        x["case_digest"] == y["case_digest"]
                        and x["solution_digest"] == y["solution_digest"]
                        and x["suite"] == y["suite"]
                        for x, y in zip(previous, rows, strict=True)
                    )
                label = f"R{n}-S{rec['best']}" if n else "QServe"
                sol = rec["private"]["solution"] if n else BASES[TASKS[t]]
                stats = check_suite(t, rows, base, scenarios, sol, rev)
                if n == 0:
                    assert stats["formal"] and stats["ratio"] == 1
                if t == "kv4" and n:
                    assert rec["best"] == 4
                if t != "kv4" and n:
                    assert math.isclose(rec["private"]["ratio"], stats["ratio"], rel_tol=1e-10)
                in_main = stats["formal"] and (n == 0 or rec["clean"])
                counts = Counter(r["status"] for r in rows)
                file = (
                    f"{source}/{n}/records.jsonl"
                    if t == "kv4"
                    else f"corpus-2/{t}-run{n}/private/records.jsonl"
                    if n
                    else f"corpus-2/anchors/{t}-official-holdout.jsonl"
                )
                audit.append(
                    dict(
                        task=code,
                        round=lap,
                        program=label,
                        in_main=in_main,
                        checked=stats["checked"],
                        total=stats["total"],
                        timed=sum(bool(r["performance"]) for r in rows),
                        statuses=json.dumps(counts, sort_keys=True),
                        commit=rev,
                        solution_id=sol,
                        source=file,
                    )
                )
                if not n:
                    continue
                if not in_main:
                    excluded.append(
                        dict(
                            task=code,
                            program=label,
                            round=lap,
                            reason="screening_affected" if not rec["clean"] else "not_eligible",
                            source=file,
                        )
                    )
                    continue
                trials = []
                for index, (r, a) in enumerate(zip(rows, base, strict=True)):
                    if r["role"] != "performance":
                        continue
                    sid = f"{code}-{index:02d}"
                    chart = scenarios[sid]
                    cand, ref = measure(r), measure(a)
                    speed = ref["median_us"] / cand["median_us"]
                    trials.append(speed)
                    pairs.append(
                        dict(
                            task=code,
                            scenario=sid,
                            program=label,
                            round=lap,
                            backend=rec["private"]["backend"],
                            axes=chart["axes"],
                            input=chart["input"],
                            history=chart["history"],
                            model=chart["model"],
                            layer=chart["layer"],
                            source=chart["source"],
                            **cand,
                            **{"base_" + k: v for k, v in ref.items()},
                            speedup=speed,
                            status=r["status"],
                            case_id=r["case_digest"],
                            evidence=file,
                        )
                    )
                assert math.isclose(stats["ratio"], geometric_mean(trials), rel_tol=1e-10)
                rounds.append(
                    dict(
                        task=code,
                        program=label,
                        round=lap,
                        passed=stats["checked"],
                        timed=len(trials),
                        faster=sum(x > 1 for x in trials),
                        geo_us=stats["cold_us"],
                        base_geo_us=stats["baseline_us"],
                        speedup=stats["ratio"],
                    )
                )
    # Round-level ratios stay paired; never pool samples across cases or select the fastest trial.
    grouped = defaultdict(list)
    for row in rounds:
        grouped[row["task"], row["program"]].append(row)
    summary = []
    for (task, program), rows in sorted(grouped.items()):
        vals = [r["speedup"] for r in rows]
        assert len(vals) == (3 if task == "T3" else 1)
        summary.append(
            dict(
                task=task,
                program=program,
                rounds=len(rows),
                passed=rows[0]["passed"],
                timed=rows[0]["timed"],
                min_faster=min(r["faster"] for r in rows),
                max_faster=max(r["faster"] for r in rows),
                median_speedup=median(vals),
                low_speedup=min(vals),
                high_speedup=max(vals),
            )
        )
    scenes = defaultdict(lambda: defaultdict(dict))
    for p in pairs:
        scenes[p["scenario"]][p["round"]][p["program"]] = p
    compact = []
    for sid, laps in sorted(scenes.items()):
        s = scenarios[sid]
        ids = sorted(next(iter(laps.values())))
        assert all(sorted(progs) == ids for progs in laps.values())
        for lap in laps.values():
            assert len({r["base_median_us"] for r in lap.values()}) == 1
        leaders = []
        for lap in laps.values():
            best = min(r["median_us"] for r in lap.values())
            leaders.append(
                " & ".join(p for p, r in lap.items() if math.isclose(r["median_us"], best, rel_tol=1e-9))
            )
        compact.append(
            dict(
                scenario=sid,
                axes=s["axes"],
                input=s["input"],
                history=s["history"],
                model=s["model"],
                layer=s["layer"],
                qserve_us=median(lap[ids[0]]["base_median_us"] for lap in laps.values()),
                **{
                    f"run{n}_us": next(
                        (
                            median(lap[k]["median_us"] for lap in laps.values())
                            for k in ids
                            if k.startswith(f"R{n}-")
                        ),
                        None,
                    )
                    for n in (1, 2, 3)
                },
                leaders_by_round=" / ".join(leaders),
                same_leader=len(set(leaders)) == 1 if len(leaders) > 1 else None,
            )
        )
    assert len(compact) == (18 if args.archive_only else 23)
    for name, rows in (
        ("summary", summary),
        ("rounds", rounds),
        ("workloads", compact),
        ("paired", pairs),
        ("checks", audit),
        ("excluded", excluded),
    ):
        csvout(out / (name + ".csv"), rows)
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(len(summary), "candidates,", len(compact), "scenarios,", len(pairs), "paired comparisons")
    for r in summary:
        print(
            r["task"],
            r["program"],
            "%.4f [%.4f, %.4f]" % (r["median_speedup"], r["low_speedup"], r["high_speedup"]),
        )
    for x in compact:
        print(
            x["scenario"],
            x["leaders_by_round"],
            *[f"{v:.3f}" if isinstance(v, float) else "-" for k, v in x.items() if k.endswith("_us")],
        )


if __name__ == "__main__":
    main()
