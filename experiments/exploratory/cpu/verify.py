"""Check report counts and reconstruct the four selected H100 ratios from archive."""
import csv
import os
from pathlib import Path
from statistics import geometric_mean, mean

root = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


data = read(root / "paired.csv")
assert len(data) == 32 and len({(r["seed"], r["mode"]) for r in data}) == 32
assert sum(int(r["consumer_ref_crosscheck"]) for r in data) == 4
assert all((r["n_codes"], r["n_down"], r["probe_rejected"], r["down_rejected"])
           == ("458752", "131072", "1", "1") for r in data)
expect = {"gaussian": (16.19, 418.125, 115938), "outlier-rich": (88.48, 39, 62688),
          "shifted": (88.32, 37.5, 60426), "aligned": (99.52, 10.25, 30195)}
for mode, target in expect.items():
    part = [r for r in data if r["mode"] == mode]
    assert len(part) == 8
    assert tuple(round(mean(float(r[col]) for r in part), n)
                 for col, n in zip(("zero_pct", "probe_changed", "down_changed"), (2, 3, 0))) == target
gaps = [sum(float(r["zero_pct"]) * (1 if r["mode"] == "aligned" else -1)
            for r in data if r["mode"] in {"aligned", "shifted"} and r["seed"] == seed)
        for seed in set(r["seed"] for r in data)]
assert [round(f(gaps), 2) for f in (min, mean, max)] == [8.79, 11.20, 12.96]
print("32 producer trials and 8 paired differences verified.")
rows = read(root / "attention.csv")
assert len(rows) == 24 and all(int(r["outside"]) == 0 for r in rows)
assert all(int(r["reorder_outside"]) == 0 for r in rows)
assert all(int(r["page_outside"]) > 0 and int(r["padding_outside"]) > 0 for r in rows)
assert {r["bits"] for r in rows} == {"4", "8"}
pairs = {(r["seed"], r["length_a"], r["length_b"]) for r in rows}
assert len(pairs) == 12
for key in pairs:
    assert {r["bits"] for r in rows if (r["seed"], r["length_a"], r["length_b"]) == key} == {"4", "8"}
assert all(int(r["swapped_k_outside"]) > 0 for r in rows if r["bits"] == "4")
print("24 attention batches, 24 equivalent permutations and 60 intentional errors verified.")
if "R4" in os.environ:
    times = read(Path(os.environ["R4"]) / "reports/quantbench/r4/timing.csv")
    for task, sub, n, expected in (("gemm", "s1", 6, [0.360, 0.353]),
                                   ("swiglu", "s2", 4, [1.285, 1.198])):
        ratios = []
        for cache in ("cold_l2", "warm"):
            part = [float(r["official_median_us"]) / float(r["median_us"]) for r in times
                    if (r["task"], r["submission"], r["cache"]) == (task, sub, cache)]
            assert len(part) == n
            ratios.append(round(geometric_mean(part), 3))
        assert ratios == expected
        print(task, sub, ratios)
else:
    print("Set R4 to also verify the archived H100 numbers.")
