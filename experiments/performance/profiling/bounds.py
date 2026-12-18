"""Apply two transparent, exploratory roofline diagnostics to the existing H100 sample medians.
No scoring or qualification changes. Only T1 has an explicit dense integer-dot ceiling.
"""

from pathlib import Path
import math
import json
import statistics
import csv
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
P = ROOT.parent / "performance-p0" / "final"
profile = json.loads((ROOT / "devices.json").read_text())["NVIDIA H100 80GB HBM3"]
spec = json.loads((P / "environment.json").read_text())
BPS = profile["bandwidth_bytes_s"]
INT8 = profile["dense_int8_ops_s"]


def price(task, d, h):
    m = d["M"]
    if task == "T1":
        n, k = d["N"], d["K"]
        assert k % 128 == 0
        reads = m * k + n * k // 2 + 2 * n * (k // 128) + 2 * m + 2 * n
        writes = 2 * m * n
        # T1 paper task, all integers reconstructed in registers. See R2.
        ops = 2 * m * n * k
        return reads, writes, ops, INT8, "dense_int8_dot_plus_external_bytes"
    if task == "T2":
        return 4 * m * d["I"], m * d["I"] + 2 * m, None, None, "logical_io_only"
    assert task == "T3" and len(h) == m and all(0 <= v + 1 < 64 * d["P"] for v in h)
    # 64 bytes of codes and two fp16 per K/V head, shared across four Q heads.
    per_token = 2 * 8 * (64 + 2 + 2)
    assert per_token == 1088
    reads = 2 * m * 6144 + 4 * m + 8 * sum(v // 64 + 1 for v in h) + per_token * sum(h)
    writes = 2 * m * 4096 + per_token * m
    # Just QK^T and AV as dense fp16, no claim the actual kernels use Tensor Cores.
    ops = 4 * 32 * 128 * (sum(h) + m)
    return reads, writes, ops, 989.5e12, "logical_io_and_optimistic_fp16_dot"


def write(filename, rows):
    with (ROOT / filename).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def s(t, b, tmin):
    assert b > tmin and t >= tmin
    return (b - tmin) / (t + b - 2 * tmin)


def main():
    assert BPS == 3.35e12 and INT8 == 1.979e15
    assert s(3, 3, 1) == 0.5 and s(1, 3, 1) == 1
    assert sum(price("T3", {"M": 4, "P": 3}, [128] * 4)[:2]) == 643440
    assert sum(price("T2", {"M": 256, "I": 14336}, [])[:2]) == 18350592
    assert sum(price("T1", {"M": 1, "K": 4096, "N": 4096}, [])[:2]) == 8671234
    rows = []
    with (P / "paired.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t = r["task"]
            assert spec[t]["environment"]["gpu"] == "NVIDIA H100 80GB HBM3"
            axes = {k: int(v) for k, v in (p.split("=") for p in r["axes"].split())}
            h = list(map(int, r["history"].split()))
            a, b, ops, peak, method = price(t, axes, h)
            mem = (a + b) * 1e6 / BPS
            mac = ops * 1e6 / peak if peak else None
            floor = max(mem, mac or 0)
            candidate = float(r["median_us"])
            base = float(r["base_median_us"])
            assert math.isclose(base / candidate, float(r["speedup"]))
            rows.append(
                dict(
                    task=t,
                    scenario=r["scenario"],
                    program=r["program"],
                    round=r["round"],
                    model=method,
                    read_bytes=a,
                    write_bytes=b,
                    io_us=mem,
                    main_ops=ops,
                    dot_us=mac,
                    optimistic_us=floor,
                    official_us=base,
                    candidate_us=candidate,
                    speedup=base / candidate,
                    official_ratio=floor / base,
                    candidate_ratio=floor / candidate,
                    illustrative_v1_eq2=s(candidate, base, floor),
                    case_id=r["case_id"],
                    commit=spec[t]["commit"],
                )
            )
    assert len(rows) == 90 and len({r["scenario"] for r in rows}) == 23
    assert all(r["io_us"] == r["optimistic_us"] for r in rows if r["task"] != "T1")
    assert all(r["dot_us"] > r["io_us"] for r in rows if r["scenario"] == "T1-15")
    write("bounds.csv", rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["program"], r["round"]].append(r)
    summaries = []
    for (t, prog, lap), rr in groups.items():
        assert len(rr) == (5 if t == "T3" else 9)

        def geo(k):
            return statistics.geometric_mean(x[k] for x in rr)

        aggs = dict(
            task=t,
            program=prog,
            round=lap,
            n=len(rr),
            speedup=geo("speedup"),
            min_time_geo_us=geo("optimistic_us"),
            official_geo_ratio=geo("official_ratio"),
            candidate_geo_ratio=geo("candidate_ratio"),
            illustrative_only_mean_eq2=statistics.mean(x["illustrative_v1_eq2"] for x in rr),
        )
        summaries.append(aggs)
        assert math.isclose(aggs["candidate_geo_ratio"] / aggs["official_geo_ratio"], aggs["speedup"])
        print(t, prog, lap, *[round(x, 6) for x in list(aggs.values())[4:]])
    write("bounds_summary.csv", summaries)
    for row in rows:
        if (
            row["scenario"] in ("T1-15", "T2-11", "T3-05", "T3-07")
            and row["program"] in ("R3-S1", "R3-S4", "R2-S4")
            and (row["round"] == "1" or row["program"] == "R2-S4")
        ):
            print(
                row["scenario"],
                row["program"],
                row["round"],
                *[
                    round(row[k], 6)
                    for k in (
                        "optimistic_us",
                        "official_us",
                        "candidate_us",
                        "speedup",
                        "official_ratio",
                        "candidate_ratio",
                        "illustrative_v1_eq2",
                    )
                ],
            )


if __name__ == "__main__":
    main()
