"""Extract two unmodified, representative disagreements from the completed replay."""
from pathlib import Path
import argparse,csv,json,sys,hashlib
from decimal import Decimal as D, localcontext
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from task2_audit import staged,numpy_point,envelope


def inspect(root,name,row,col):
    records=[json.loads(x) for x in (root/"cases/manifest.jsonl").read_text().splitlines()]
    src=next(r["source"] for r in records if r["id"]==name)
    with np.load(root/"cases/inputs"/(name+".npz")) as f:
        data=f["X"]
    if hashlib.sha256(data.tobytes()).hexdigest()!=src["x_sha256"]:
        raise RuntimeError("Not the archived input")
    g,up=np.split(data[row:row+1],2,axis=1)
    (q,s),(h,v,peak,d,z)=staged(g,up)
    (qc,sc),(hc,vc,pc)=numpy_point(g,up)
    observed={}
    for key in ("official","s1","s2"):
        with np.load(root/"outputs"/key/(name+".npz")) as y:
            observed[key]=dict(code=int(y["codes"][row,col]),scale=float(y["scales"][row]),
                      row_differences=int(np.count_nonzero(y["codes"][row]!=qc[0])))
    with localcontext() as context:
        context.prec=90
        gate=D.from_float(float(g[0,col]))
        value=gate/(1+(-gate).exp())
        a=D.from_float(float(h[0,col]))
        b=D.from_float(float(hc[0,col]))
        gap=None if a==b else str(value-(a+b)/2)
    return dict(id=name,row=row,col=col,seed=src.get("seed"),observed=observed,
        gate=float(gate),up=float(up[0,col]),silu_90digits=str(value),midpoint_delta=gap,
        numpy_h=float(hc[0,col]),staged_h=float(h[0,col]),
        numpy_v=float(vc[0,col]),staged_v=float(v[0,col]),
        numpy_peak=float(pc[0]),staged_peak=float(peak[0]),numpy_code=int(qc[0,col]),
        staged_multiplier=float(d[0]),staged_product=float(z[0,col]),staged_code=int(q[0,col]),
        allowed=[int(v[0,col]) for v in envelope(g,up)[0]])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    args=ap.parse_args()
    cases=[inspect(args.root,"synthetic-wt103-val-429-p431-L31-P32",0,5086),
           inspect(args.root,"llama-wt103-val-470-p472-L16-P00",26,888)]
    print(json.dumps(cases,indent=2))
