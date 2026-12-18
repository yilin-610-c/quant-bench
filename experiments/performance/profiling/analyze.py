"""Summarize call-correlated diagnostic trace events. Never mix instrumented and uninstrumented latencies."""

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).parent
prev = root.parent / "performance-p0"
p0 = list(csv.DictReader((prev / "final/workloads.csv").open(encoding="utf-8-sig")))
ids = json.loads((prev / "expected.json").read_text())
env = json.loads((prev / "final/environment.json").read_text())["T3"]
med = statistics.median
result = []
for n in sys.argv[1:]:
    record = json.loads((root / f"profile-{n}.json").read_text())
    assert record["key"] == ids[n] and len(record["checks"]) == 10
    assert record["rev"] == env["commit"]
    assert set(record["checks"]) <= {"accepted", "matched"}
    for k in ("torch", "cuda", "triton", "gpu", "sm", "python"):
        assert record["environment"][k] == env["environment"][k]
    for index in range(5, 10):
        runs = [r for r in record["calls"] if r["index"] == index]
        assert len(runs) == 100 and {r["rep"] for r in runs} == set(range(100))
        scene = f"T3-{index:02d}"
        old = next(row for row in p0 if row["scenario"] == scene)
        old_time = float(old["qserve_us"] if n == "0" else old[f"run{n}_us"])
        names = Counter(tuple(g["name"] for g in r["gpu"]) for r in runs)
        mainnames = {
            g["name"]
            for r in runs
            for g in r["gpu"]
            if "grid" in g
            and (
                "attention" in g["name"].lower()
                or "kv4" in g["name"].lower()
                or "masked" in g["name"].lower()
            )
        }
        assert len(mainnames) == 1, names
        (opname,) = mainnames

        def getmain(r):
            (kernel,) = [g for g in r["gpu"] if g["name"] == opname]
            return kernel

        assert all(len({g["stream"] for g in r["gpu"]}) == 1 for r in runs)
        for call in runs:
            assert all(
                a["start_us"] + a["duration_us"] <= b["start_us"] + 0.01
                for a, b in zip(call["gpu"], call["gpu"][1:])
            )
        counts = Counter(sum("grid" in g for g in r["gpu"]) for r in runs)
        assert len(counts) == 1
        km = med(getmain(r)["duration_us"] for r in runs)
        dtoh = sum(any(g["name"] == "copy2" and g["size"] == 4 for g in r["gpu"]) for r in runs)
        sync = sum(any(k == "cudaStreamSynchronize" for k, start, t in r["api"]) for r in runs)

        def gpu_span(r):
            return max(g["start_us"] + g["duration_us"] for g in r["gpu"]) - min(
                g["start_us"] for g in r["gpu"]
            )

        def active(r):
            return sum(g["duration_us"] for g in r["gpu"])

        result.append(
            dict(
                scenario=scene,
                code="QServe+adapter" if n == "0" else "R" + n,
                case_id=record["cases"][index - 5],
                original_full_call_us=old_time,
                trace_only_main_kernel_us=km,
                trace_only_main_name=opname,
                trace_only_all_op_spans_us=med(gpu_span(r) for r in runs),
                trace_only_gpu_active_us=med(active(r) for r in runs),
                trace_only_before_main_us=med(getmain(r)["start_us"] - r["gpu"][0]["start_us"] for r in runs),
                trace_only_call_us=med(r["gpu_us"] for r in runs),
                launches=next(iter(counts)),
                gpu_to_cpu_4B=dtoh,
                stream_sync_calls=sync,
                calls=len(runs),
                grid="x".join(map(str, getmain(runs[0])["grid"])),
                threads_x=getmain(runs[0])["threads_x"],
            )
        )
        print(
            scene,
            n,
            round(old_time, 3),
            round(km, 3),
            round(result[-1]["trace_only_call_us"], 2),
            round(result[-1]["trace_only_gpu_active_us"], 2),
            next(iter(counts)),
            dtoh,
            sync,
            opname[:48],
        )
if len(sys.argv) == 5:
    assert len(result) == 20
    with (root / "kv4_trace.csv").open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=result[0].keys())
        wr.writeheader()
        wr.writerows(result)
