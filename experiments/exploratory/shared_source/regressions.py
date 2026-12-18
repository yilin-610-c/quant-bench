"""Recover two pairs of historical inputs from their generators. Do not execute agent code."""
import argparse
import os
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from adapters import FIXTURES, c2_step, output_bounds, r4_source, task2
from other_cases.check_c2 import ROOT, RUN, COMMIT


def c2_pair():
    # Indices 8 and 9 are neighboring timed calls without an additional exact subcheck.
    key="20261104T165904.433276Z"
    record=json.loads((ROOT/"h100"/RUN/"evaluations"/key/"result.json").read_text())
    workload=next(w for w in record["workloads"] if w["verification"]["shape"]==[64,4096,4096])
    seed=workload["verification"]["seed"]
    rng=np.random.default_rng(seed+1)
    for i in range(10):
        x=rng.normal(0,2,(64,4096)).astype(np.float16)
        if i<8:
            continue
        saved=workload["checks"][i]
        assert "exact_check" not in saved or not saved["exact_check"]
        data,_,probe=c2_step({},{"x":x.astype(np.float32)})
        assert data["X"].tobytes()==x.tobytes()
        assert saved["passed"]==(probe["changed_codes"]==0)
        yield dict(task="C2",version=COMMIT,session=RUN,round=2,evaluation=key,
                   axes=[64,4096,4096],weight_seed=seed,input_stream_seed=seed+1,call=i,
                   historical_pass=saved["passed"],historical_bad_outputs=saved["error_locations"]["count"],
                   cpu_diagnostic=probe)


def t2_pair():
    with Path(os.environ.get("QBENCH_R4_OBSERVATIONS", BASE/"agent_evidence"/"observations.csv")).open() as f:
        logs=[r for r in csv.DictReader(f) if r["phase"]=="performance" and r["task"]=="swiglu"
              and r["version"]=="s2" and r["M"]=="256" and r["I_or_N"]=="14336"]
    assert [int(r["seed"]) for r in logs]==[1208,1209]
    for j,r in enumerate(logs):
        m,a=r4_source(1208,rows=256,seed_offset=j)
        x,_,_=task2(m,a)
        bounds=output_bounds(torch.from_numpy(x["X"]))["codes"]
        ambiguous=int((bounds[0]!=bounds[1]).sum())
        assert (m["seed"],m["distribution"],ambiguous)==(int(r["seed"]),r["distribution"],int(r["ambiguous"]))
        yield dict(task="T2",version="a9f1970e64667448c43b36ef77891f427ed46612",
                   submission="s2",source_id=m["source_id"],axes=m["shape"],seed=m["seed"],
                   log_line=int(r["line"]),historical_pass=bool(int(r["r4_pass"])),
                   exact_would_pass=bool(int(r["exact_pass"])),code_differences=int(r["different"]),
                   cpu_ambiguous_codes=ambiguous)


def capture_witness(bundle):
    from workloads import tensors,read_jsonl
    rows=read_jsonl(bundle/"workloads.jsonl")
    for r in rows:
        if r["task"]!="c2_a8" or r["status"]!="ready" or not r["metrics"]["changed_codes"]:
            continue
        x=tensors(bundle/"inputs",r["tensor_file"])["X"].astype(np.float32)
        y=tensors(bundle/"answers",r["tensor_file"])
        peak=abs(x).max(axis=1)
        approx=np.where(peak>0,peak*np.float32(1/127),np.float32(1))
        rounded=np.rint(x/approx[:,None])
        diff=np.argwhere(rounded!=y["codes"])
        assert len(diff)==r["metrics"]["changed_codes"]
        i,j=map(int,diff[0])
        yield dict(source_id=r["source_id"],row=i,column=j,fp16_input=float(x[i,j]),
                   peak=float(peak[i]),direct_quotient=float(x[i,j]/y["scales"][i]),
                   reciprocal_quotient=float(x[i,j]/approx[i]),direct_code=int(y["codes"][i,j]),
                   reciprocal_code=int(rounded[i,j]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions on")
    print(json.dumps({"historical_inputs":[*c2_pair(),*t2_pair()],
                      "cpu_only_examples":list(capture_witness(args.bundle))},indent=2))
