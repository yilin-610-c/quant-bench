"""Extract CUDA operations launched inside each original call. Keep only timing and operation fields."""

from pathlib import Path
import bisect
import json
import sqlite3
import sys
import collections

for n in sys.argv[1:]:
    p = Path(f"diag-{n}.sqlite")
    p.chmod(0o600)
    db = sqlite3.connect("file:" + str(p) + "?mode=ro", uri=True)
    q = db.execute
    strings = dict(q("SELECT id,value FROM StringIds"))
    windows = list(
        q("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text LIKE 'call-%' ORDER BY start")
    )
    assert len(windows) == 550
    starts = [x[0] for x in windows]
    records = json.load(open(f"calls-{n}.json"))
    by_name = {f"call-{r['index']}-{r['rep']}": r for r in records["calls"]}
    assert len(by_name) == 500
    hit = {}
    for a, b, name, tid in windows:
        if name not in by_name:
            continue
        r = by_name[name]
        r.update(host_range_us=(b - a) / 1e3, api=[], gpu=[])
    for x, y, tid, corr, k in q(
        "SELECT start,end,globalTid,correlationId,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start"
    ):
        i = bisect.bisect_right(starts, x) - 1
        if i < 0:
            continue
        a, b, name, t = windows[i]
        if x >= b or t != tid or name not in by_name:
            continue
        by_name[name]["api"].append([strings[k].rsplit("_v", 1)[0], (x - a) / 1e3, (y - x) / 1e3])
        assert corr not in hit
        hit[corr] = (a, name)

    def push(corr, x, y, what, **etc):
        if corr in hit:
            start, name = hit[corr]
            by_name[name]["gpu"].append(
                dict(name=what, start_us=(x - start) / 1e3, duration_us=(y - x) / 1e3, **etc)
            )

    for c, start, end, sym, x, y, z, b, stream in q(
        "SELECT correlationId,start,end,shortName,gridX,gridY,gridZ,blockX,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        push(c, start, end, strings[sym], grid=[x, y, z], threads_x=b, stream=stream)
    for c, start, end, k, size, stream in q(
        "SELECT correlationId,start,end,copyKind,bytes,streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY"
    ):
        push(c, start, end, "copy" + str(k), size=size, stream=stream)
    for c, start, end, size, stream in q(
        "SELECT correlationId,start,end,bytes,streamId FROM CUPTI_ACTIVITY_KIND_MEMSET"
    ):
        push(c, start, end, "memset", size=size, stream=stream)
    for r in by_name.values():
        r["gpu"].sort(key=lambda a: a["start_us"])
        assert len(r["gpu"]) > 0
        launches = sum(k.startswith(("cudaLaunchKernel", "cuLaunchKernel")) for k, x, t in r["api"])
        assert launches == sum("grid" in a for a in r["gpu"]), (r["index"], r["rep"], launches, r["gpu"])
    for i in range(5, 10):
        rr = [k for k in by_name.values() if k["index"] == i]
        counts = collections.Counter(tuple(g["name"] for g in r["gpu"]) for r in rr)
        print(n, i, str(counts)[:160])
    print(n, by_name["call-7-22"])
    Path(f"profile-{n}.json").write_text(json.dumps(records))
