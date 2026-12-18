"""Check the three reports, collapse repeated runs and export one record per source pair."""
from pathlib import Path
from itertools import product
import csv
import json
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
cpu, first, repeat = (json.loads((root / fn).read_text(encoding="utf8"))
                       for fn in ("final-cpu.json", "h100.json", "effect.json"))
assert cpu["cuda"] is None and first["cuda"] == repeat["cuda"] and "H100" in first["cuda"]["gpu"]
for key in ("model", "layer", "policy", "upstream", "documents", "suite", "width"):
    assert cpu[key] == first[key] == repeat[key]
rows = []
for c, h, r in zip(cpu['rows'], first['rows'], repeat['rows'], strict=True):
    u = r["upstream"]
    effect = u.pop("down_effect")
    if "down_effect" in h["upstream"]:
        assert h["upstream"].pop("down_effect") == effect
    assert h == r and {k:v for k,v in r.items() if k != "upstream"} == c
    assert all(c[k] for k in ("raw_matches","packed_input_exact","t1_archived_codes_exact","common_generator_exact"))
    assert u["repeat_exact"] and u["codes"]["elements"] == c["m"]*cpu["width"]
    assert u["scales"]["elements"] == c["m"]
    assert u["exact"] == (u["codes"]["different"] == u["scales"]["different"] == 0)
    assert u["passed"] == (u["codes"]["outside"] == u["scales"]["outside"] == 0)
    assert effect["rows"] == u["different_rows"] and effect["changed_rows"] <= effect["rows"]
    assert 0 <= effect["changed_outputs"] <= 4096 * effect["changed_rows"]
    rows.append(dict(**c, gpu_exact=u["exact"], gpu_passed=u["passed"], repeats_exact=u["repeat_exact"],
                     codes=u["codes"]["elements"], different_codes=u["codes"]["different"],
                     max_code_difference=u["codes"]["max_abs"], outside_codes=u["codes"]["outside"],
                     scales=u["scales"]["elements"], different_scales=u["scales"]["different"],
                     outside_scales=u["scales"]["outside"], differing_input_rows=u["different_rows"],
                     differing_down_rows=effect["changed_rows"], differing_down_values=effect["changed_outputs"],
                     down_max_abs=effect["max_abs"]))
assert len(rows) == 12 and {(r["split"],r["variant"],r["m"]) for r in rows} == set(
    product(("dev", "holdout"), ("main", "alternate"), (1,32,256)))
with (root/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
groups=[]
for m in (1,32,256,None):
    v=[r for r in rows if m is None or r["m"]==m]
    totals={k:sum(r[k] for r in v) for k in ("gpu_exact","gpu_passed","codes","different_codes",
            "outside_codes","scales","different_scales","outside_scales","differing_input_rows",
            "differing_down_rows","differing_down_values")}
    groups.append(dict(m=m, pairs=len(v), **totals, down_max_abs=max(r["down_max_abs"] for r in v),
                       raw_max_abs=max(r["raw_max_abs"] for r in v),
                       max_code_difference=max(r["max_code_difference"] for r in v)))
(root/"summary.json").write_bytes((json.dumps(groups,indent=2)+"\n").encode("utf8"))
print(groups[-1])
