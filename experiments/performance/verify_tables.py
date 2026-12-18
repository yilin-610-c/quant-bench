import csv
import json
import statistics
import math
import pathlib

P = pathlib.Path


def read(f):
    return list(csv.DictReader((P("final") / f).open(encoding="utf-8-sig")))


def read_json(file):
    return [json.loads(line) for line in (P("..") / file).read_text().splitlines()]


checks = read("checks.csv")
main = [r for r in checks if r["in_main"] == "True"]
assert len(checks) == 20 and len(main) == 19
pairs = read("paired.csv")
assert len(pairs) == 90
sums = read("summary.csv")
assert len(sums) == 8
work = read("workloads.csv")
assert len(work) == 23
assert len({r["scenario"] for r in pairs}) == 23
assert len(read("excluded.csv")) == 1 and read("excluded.csv")[0]["task"] == "T2"
meta = json.loads(P("final/environment.json").read_text())
rounds = read("rounds.csv")
for x in rounds:
    task = x["task"]
    sub = [r for r in main if r["task"] == task and r["round"] == x["round"]]
    raw = {r["program"]: read_json(r["source"]) for r in sub}
    test = raw[x["program"]]
    base = raw["QServe"]
    values = []
    for i, (a, b) in enumerate(zip(base, test, strict=True)):
        if a["role"] != "performance":
            continue
        assert a["case_digest"] == b["case_digest"]
        assert a["commit"] == b["commit"] == meta[task]["commit"]

        def med(r):
            data = r["performance"]["latency"]["cold_l2"]["samples"]
            return statistics.median(v["gpu_us"] for v in data)

        v = med(a) / med(b)
        values.append(v)
        (row,) = [
            z
            for z in pairs
            if z["task"] == task
            and z["case_id"] == a["case_digest"]
            and z["program"] == x["program"]
            and z["round"] == x["round"]
        ]
        assert abs(float(row["speedup"]) - v) < 1e-9
    assert abs(math.prod(values) ** (1 / len(values)) - float(x["speedup"])) < 1e-9
for s in sums:
    values = [float(x["speedup"]) for x in rounds if x["program"] == s["program"] and x["task"] == s["task"]]
    assert abs(statistics.median(values) - float(s["median_speedup"])) < 1e-9
    print(s["task"], s["program"], [round(v, 3) for v in values])
print("All 90 matched rows, 23 workloads, 8 eligible submissions and round summaries checked.")
print("KV4 history distribution comparison. 8x64 relative to 4x128, percent latency change by round")
for p in ["R1-S4", "R2-S4", "R3-S4"]:
    print(
        p,
        [
            round(
                100
                * (
                    float(
                        next(
                            z
                            for z in pairs
                            if z["scenario"] == "T3-09" and z["program"] == p and z["round"] == lap
                        )["median_us"]
                    )
                    / float(
                        next(
                            z
                            for z in pairs
                            if z["scenario"] == "T3-07" and z["program"] == p and z["round"] == lap
                        )["median_us"]
                    )
                    - 1
                ),
                2,
            )
            for lap in ["1", "2", "3"]
        ],
    )
