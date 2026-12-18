"""Check a single design decision: can the existing Gaussian source stand in for this capture?"""
import csv
import hashlib
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from workloads import tensors,read_jsonl
from adapters import task2
from qkbench.bench.inputs import floats


def metrics(y):
    return {"zero_pct":float(100*np.mean(y["codes"]==0)),
            "median_scale":float(np.median(y["scales"].astype(np.float64)))}


def compare(folder):
    """Keep phase, model and layer with each result. No fitting or output intervention."""
    inputs=read_jsonl(folder/"sources"/"manifest.jsonl")
    meta={x["source_id"]:x for x in inputs}
    records=read_jsonl(folder/"workloads.jsonl")
    for r in records:
        if r["task"]!="t2" or r["status"]!="ready":
            continue
        m=meta[r["source_id"]]
        if m.get("model_type")!="llama" or m.get("phase") not in ("prefill","decode"):
            continue
        x=tensors(folder/"inputs",r["tensor_file"])["X"]
        if list(x.shape)!=[m["shape"][0],2*m["shape"][1]]:
            raise ValueError("Capture disagrees with T2 interface")
        y=tensors(folder/"answers",r["tensor_file"])
        key=f'gaussian-1/{m["request_id"]}/{m["layer"]}/{m["phase"]}'
        seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
        v=floats(np.random.default_rng(seed),x.shape,"gaussian").numpy().astype(np.float32)
        g,u=np.split(v,2,axis=1)
        _,z,_=task2(m,{"gate":g,"up":u})
        yield {**{k:m[k] for k in ("source_id","model_id","request_id","layer","phase","split")},
               "rows":x.shape[0],"width":x.shape[1]//2,"gaussian_seed":seed,
               **{"model_"+k:a for k,a in metrics(y).items()},
               **{"gaussian_"+k:a for k,a in metrics(z).items()}}


def summarize(rows):
    # No pooling of independent requests with correlated token positions.
    for split in ("dev","holdout"):
        for phase in ("prefill","decode"):
            part=[r for r in rows if r["split"]==split and r["phase"]==phase]
            for layer in sorted({r["layer"] for r in part}):
                group=[r for r in part if r["layer"]==layer]
                if len({r["request_id"] for r in group})!=len(group):
                    raise ValueError("One fragment per request, layer and phase is required")
                yield dict(split=split,phase=phase,layer=layer,articles=len(group),
                    **{k:float(np.median([r[k] for r in group])) for k in
                    ["model_zero_pct","gaussian_zero_pct","model_median_scale","gaussian_median_scale"]},
                    higher_zero_count=sum(r["model_zero_pct"]>r["gaussian_zero_pct"] for r in group),
                    higher_scale_count=sum(r["model_median_scale"]>r["gaussian_median_scale"] for r in group))


def save(path,rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    rows=list(compare(args.folder))
    expected={(split,phase,k) for split in ("dev","holdout")
              for phase in ("prefill","decode") for k in (0,12,23)}
    stats=list(summarize(rows))
    if ({(r["split"],r["phase"],r["layer"]) for r in stats}!=expected
        or not all(r["articles"]==4 for r in stats)
        or len({r["request_id"] for r in rows})!=8
        or len({r["model_id"] for r in rows})!=1):
        raise RuntimeError("Incomplete or mixed pilot")
    save(args.output/"matched_inputs.csv",rows)
    save(args.output/"by_layer.csv",stats)
    print("Validated",len(rows),"paired records,",len(stats),"layer and phase summaries.")
