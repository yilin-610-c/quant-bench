"""Check the diagnostic implementation against R4 for each bound, with a direct-cast sensitivity check."""
import sys, os, json, argparse, csv
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(os.environ["R4"])/"src"))
from task2_audit import envelope
from qkbench.bench.swiglu import output_bounds

def compare(root):
    cases=root/"cases"
    for line in (cases/"manifest.jsonl").read_text().splitlines():
        case=json.loads(line)
        name=case["id"]
        with np.load(cases/case["path"],allow_pickle=False) as data:
            x=data["X"]
        g,u=np.split(x,2,axis=1)
        r4=output_bounds(torch.from_numpy(x))
        copy=envelope(g,u)
        direct=envelope(g,u,via_float32=False)
        result=dict(id=name,kind=case["source"]["kind"])
        for key,ab,other in zip(["codes","scales"],copy,direct):
            for x1,x2 in zip(r4[key],ab):
                if not np.array_equal(x1.numpy(),x2):
                    raise ValueError(f"Unexplained bound differences in {name}, {key}")
            result[key+"_interval_changes"]=int(((other[0]!=ab[0])|(other[1]!=ab[1])).sum())
            result[key+"_r4_ambiguous"]=int((ab[0]!=ab[1]).sum())
            result[key+"_direct_ambiguous"]=int((other[0]!=other[1]).sum())
        for impl in ("official","s1","s2"):
            with np.load(root/"outputs"/impl/(name+".npz"),allow_pickle=False) as out:
                def accepts(bounds):
                    return all(np.all((lo<=out[k]) & (out[k]<=hi)) for k,(lo,hi) in zip(["codes","scales"],bounds))
                result[impl+"_decision_changes"]=int(accepts(copy)!=accepts(direct))
        yield result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    records=list(compare(a.root))
    with a.out.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print("Checked all R4 interval endpoints on",len(records),"inputs.")
    for k in ("archive","llama","synthetic"):
        rows=[r for r in records if r["kind"]==k]
        print(k,{key:sum(r[key] for r in rows) for key in list(rows[0])[2:]})
