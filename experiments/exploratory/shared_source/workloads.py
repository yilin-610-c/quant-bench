"""Offline workload construction and replay. No agent code or timing."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from adapters import (ROOT, FIELDS, ADAPTERS, OutsideDomain, Unsupported, down_weights,
                      r4_source, torch)

VERSION = "ffn-1"
PIN = "e107994df8124ff96b7fcaa34822dff189a7e8e5"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_jsonl(path, rows):
    with path.open("x",encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row,sort_keys=True,allow_nan=False),file=f)


def safe_file(base,filename):
    path = (base/filename).resolve()
    if path.parent != base.resolve() or path.suffix != ".npz":
        raise ValueError("Expected a local NPZ file within the dataset")
    return path


def tensors(folder,filename):
    with np.load(safe_file(folder,filename),allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def validate_meta(records):
    seen,groups = set(),{}
    for r in records:
        key = r["source_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,110}",key) or key in seen:
            raise ValueError("Invalid or repeated source_id")
        seen.add(key)
        if r["split"] not in ("dev","holdout") or r["role"]!="ffn_output_projection_input":
            raise ValueError("Wrong split or tensor role")
        for k in ("model_id","model_revision","document_id","request_id","phase"):
            if not isinstance(r[k],str) or not r[k]:
                raise ValueError("Missing source field "+k)
        if len(r["shape"])!=2 or min(r["shape"])<=0 or r["layer"]<0:
            raise ValueError("Invalid layer or dimensions")
        positions = r["positions"]
        if len(positions)!=r["shape"][0] or positions!=sorted(set(positions)) or min(positions)<0:
            raise ValueError("Position mismatch")
        ids = [(k,r[k]) for k in ("document_id","request_id","text_sha256") if k in r]
        if r.get("token_ids"):
            if len(r["token_ids"])<=max(positions):
                raise ValueError("Missing token provenance")
            ids.append(("prefix",r["model_id"],r.get("tokenizer_revision"),tuple(r["token_ids"])))
        for item in ids:
            if groups.setdefault(item,r["split"])!=r["split"]:
                raise ValueError("The same source crosses splits")


def validate_arrays(r, arrays):
    if set(arrays) not in ({"x"},{"gate","up","x"}):
        raise ValueError("FFN input or its paired projections are incomplete")
    for a in arrays.values():
        if list(a.shape)!=r["shape"] or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError("Source shape, finiteness or dtype mismatch")
    if "gate" in arrays:
        if r.get("model_type") in ("opt","mpnet"):
            raise ValueError("Backbone has no gated feed-forward projection")
        if r.get("model_type") in ("llama","qwen2"):
            gate,up=[torch.from_numpy(arrays[k]) for k in ("gate","up")]
            observed=torch.from_numpy(arrays["x"])
            # Validate the link at native collection precision before applying T2 rounding.
            torch.testing.assert_close(torch.nn.functional.silu(gate)*up,observed)
    if "projection" in r and r["model_id"]!="R4-synthetic":
        raise ValueError("No native QServe capture is registered in this adapter version")


def sources(directories,include_public):
    records=[]
    if include_public:
        meta,values=r4_source()
        records.append((meta,values))
    for source_dir in directories:
        for meta in read_jsonl(source_dir/"manifest.jsonl"):
            records.append((meta,source_dir))
    if not records:
        raise ValueError("Supply a capture folder or --public")
    validate_meta([r for r,_ in records])
    for r,folder in records:
        arrays=folder if isinstance(folder,dict) else tensors(folder,r["tensor_file"])
        validate_arrays(r,arrays)
        yield r,arrays


def derive(r,src,task):
    """Return inputs and expected results separately. A skip never counts as a rejection."""
    rec=dict(source_id=r["source_id"],split=r["split"],task=task,
             input_id=f"{r['source_id']}-{task}-{VERSION}",version=VERSION)
    try:
        data,answer,info=ADAPTERS[task](r,src)
    except (Unsupported,OutsideDomain) as e:
        rec.update(status="incompatible" if isinstance(e,Unsupported) else "outside_domain",
                   reason=str(e))
        return rec,None,None
    rec.update(status="ready",metrics=info,tensor_file=rec["input_id"]+".npz")
    return rec,data,answer


def load_inputs(folder,rec):
    """Materialize the task ABI from saved inputs alone, resolving shared weights if needed."""
    if rec["status"]!="ready" or rec["version"]!=VERSION:
        raise ValueError("Cannot replay this record")
    data=tensors(folder/"inputs",rec["tensor_file"])
    if rec["task"]=="t1_down":
        # R4 checks the checkpoint identity before resolving the shared immutable parameters.
        packed,_=down_weights()
        data.update({k:v.numpy().copy() for k,v in zip(FIELDS,packed,strict=True)})
    return data


def same_bytes(a,b):
    return a.keys()==b.keys() and all(x.dtype==b[k].dtype and x.shape==b[k].shape and
                                    x.tobytes()==b[k].tobytes() for k,x in a.items())


def build(output,items,tasks):
    if not tasks or len(set(tasks))!=len(tasks) or not set(tasks)<=ADAPTERS.keys():
        raise ValueError("Invalid or repeated adapter")
    output.mkdir(parents=True,exist_ok=False)
    for name in ("sources","inputs","answers"):
        (output/name).mkdir()
    meta,manifest=[],[]
    for r,arr in items:
        name=r["source_id"]+".npz"
        np.savez(output/"sources"/name,**arr)
        meta.append(dict(r,tensor_file=name))
        for k in tasks:
            record,x,y=derive(r,arr,k)
            manifest.append(record)
            if x is not None:
                np.savez(output/"inputs"/record["tensor_file"],**x)
                np.savez(output/"answers"/record["tensor_file"],**y)
    write_jsonl(output/"sources"/"manifest.jsonl",meta)
    write_jsonl(output/"workloads.jsonl",manifest)
    (output/"configuration.json").write_text(json.dumps(dict(
        r4=PIN,version=VERSION,tasks=tasks,numpy=np.__version__,torch=torch.__version__),indent=2))


def replay(output):
    config=json.loads((output/"configuration.json").read_text())
    if (config["r4"],config["version"])!=(PIN,VERSION):
        raise ValueError("Incompatible dataset version")
    records=read_jsonl(output/"workloads.jsonl")
    indexed={(r["source_id"],r["task"]):r for r in records}
    stats=[]
    for r,src in sources([output/"sources"],False):
        xy={}
        for task in config["tasks"]:
            k=r["source_id"],task
            rec,x,y=derive(r,src,task)
            if rec!=indexed.pop(k,None):
                raise ValueError(f"Unmatched manifest row {k}")
            row={h:r[h] for h in ("source_id","model_id","request_id","split","phase","layer")}
            row.update(rows=r["shape"][0],width=r["shape"][1],task=task,status=rec["status"])
            if x is not None:
                restored=load_inputs(output,rec)
                saved_y=tensors(output/"answers",rec["tensor_file"])
                if not same_bytes(x,{a:restored[a] for a in x}) or not same_bytes(y,saved_y):
                    raise ValueError(f"Replay mismatch {k}")
                xy[task]=(restored,saved_y)
                row.update(rec["metrics"])
            else:
                row.update(reason=rec["reason"])
            stats.append(row)
        if {"t2","t1_down"} <= xy.keys():
            a,b=xy["t2"][1],xy["t1_down"][0]
            if not same_bytes(a,{"codes":b["A"],"scales":b["ascales"]}):
                raise ValueError("Upstream and downstream bytes do not match")
    if indexed or len(stats)!=len(records):
        raise ValueError("Unexpected extra or duplicate workloads")
    return stats


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=["build","replay"])
    cli.add_argument("folder",type=Path)
    cli.add_argument("--public",action="store_true")
    cli.add_argument("--capture",action="append",type=Path,default=[])
    cli.add_argument("--tasks",nargs="+",choices=list(ADAPTERS),default=list(ADAPTERS))
    cli.add_argument("--summary",type=Path)
    args=cli.parse_args()
    sha=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    if sha!=PIN:
        raise RuntimeError("This version requires the audited R4 checkout")
    if args.mode=="build":
        build(args.folder,sources(args.capture,args.public),args.tasks)
    elif args.capture or args.public:
        cli.error("Replay uses saved sources")
    stats=replay(args.folder)
    if args.summary:
        with args.summary.open("x",encoding="utf-8",newline="") as f:
            out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in stats for key in row)))
            out.writeheader()
            out.writerows(stats)
    for task in sorted({r["task"] for r in stats}):
        print(task,{key:sum(r["task"]==task and r["status"]==key for r in stats)
                    for key in ["ready","incompatible","outside_domain"]})


if __name__=="__main__":
    main()
