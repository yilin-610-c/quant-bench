"""Derive one T2 input per original call. Reference data never enter the replay folder."""
from pathlib import Path
from collections import Counter
import hashlib
import sys
import json
import argparse
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"shared_source"))
from workloads import sources,read_jsonl,write_jsonl,derive,same_bytes
from adapters import CATALOG, FIXTURES, read_task
from qkbench.bench.inputs import floats

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(ok,why):
    if not ok:
        raise ValueError(why)

def emit(root, entries, name, x, **info):
    require(x.shape[1]==2*14336 and x.dtype==np.float16 and np.isfinite(x).all(),"Invalid X")
    path=f"inputs/{name}.npz"
    with (root/path).open("xb") as f:
        np.savez(f,X=x)
    entries.append(dict(id=name,path=path,source=dict(**info,rows=len(x),width=14336,
                                                       x_sha256=sha(x.tobytes()))))

def prepare(source,requests,dest):
    identity=json.loads((source/"identity.json").read_text())
    expected="local-sha256-"+sha(json.dumps(identity["file_sha256"],sort_keys=True,separators=(",",":")).encode())
    require(expected==identity["model_revision"],"Unknown model snapshot")
    docs={x["request_id"]:x for x in read_jsonl(requests)}
    require(len(docs)==8 and len({x["document_id"] for x in docs.values()})==8,"Expected eight articles")
    dest.mkdir(exist_ok=False)
    (dest/"inputs").mkdir()
    records=[]
    task,cases=read_task(CATALOG/"qserve_swiglu")
    catalog={c.axes["M"]:c for c in cases if c.purpose=="performance" and c.axes["I"]==14336}
    anchor=[]
    for m in [1,256]:
        case=catalog[m]
        for seed in [case.seed,case.seed+1]:
            (x,),_=FIXTURES.make(task,case,seed)
            emit(dest,anchor,f"archive-{m}-{seed}",x.numpy(),kind="archive",distribution=case.distribution,
                seed=seed,split="archive",request_id="archive",phase="archive",layer=-1)
    heads={}
    matched=Counter()
    seeds=set()
    for m,arr in sources([source/"captures"],False):
        req=m["request_id"]
        doc=docs[req]
        k=m["layer"]
        phase=m["phase"]
        require(m["model_revision"]==expected and m["tokenizer_revision"]==expected and
                m["model_id"]==identity["model_id"] and m["model_type"]=="llama" and m["dtype"]=="float32" and
                m["hook"]=="mlp.down_proj" and set(arr)=={"x","gate","up"} and m["shape"][1]==14336 and
                m["text_sha256"]==sha(doc["text"].encode()) and m["split"]==doc["split"] and
                m["document_id"]==doc["document_id"] and m["corpus_revision"]==doc["corpus_revision"],
                "Model, tensor or text provenance mismatch")
        pre=phase=="prefill"
        require(phase in ("prefill","decode") and m["positions"]==(list(range(32)) if pre else list(range(32,36)))
                and len(m["token_ids"])==(32 if pre else 36) and m["teacher_forced"]==(not pre),"Invalid phase")
        require(heads.setdefault(req,m["token_ids"][:32])==m["token_ids"][:32],"Prefix mismatch")
        matched[(req,k,phase)]+=1
        rec,x,y=derive(m,arr,"t2")
        require(rec["status"]=="ready",str(rec))
        parts=[]
        for i in ([0] if pre else range(4)):
            sl=slice(0,32) if pre else slice(i,i+1)
            pos=m["positions"][sl]
            sub=dict(m,shape=[len(pos),14336],positions=pos,token_ids=m["token_ids"][:pos[-1]+1],
                     source_id=m["source_id"]+"-p"+str(pos[0]))
            item,xp,yp=derive(sub,{key:v[sl] for key,v in arr.items()},"t2")
            require(item["status"]=="ready",str(item))
            parts.append(dict(**xp,**yp))
            x1=xp["X"]
            key=f'{req}-L{k:02}-P{pos[0]:02}'
            pair=dict(pair=key,request_id=req,split=m["split"],layer=k,phase=phase,positions=pos)
            emit(dest,records,"llama-"+key,x1,kind="llama",parent_source_id=m["source_id"],
                 source_id=sub["source_id"],model_revision=expected,**pair)
            seed=int(sha(("paired-r4-v1/"+key).encode())[:16],16)
            require(seed not in seeds and seed>1210,"Seed collision")
            seeds.add(seed)
            dist=catalog[len(x1)].distribution
            control=floats(np.random.default_rng(seed),x1.shape,dist).numpy()
            emit(dest,records,"synthetic-"+key,control,kind="synthetic",seed=seed,distribution=dist,**pair)
        require(same_bytes({**x,**y},{key:np.concatenate([p[key] for p in parts]) for key in parts[0]}),
                "Splitting changed a T2 input, code or scale")
    require(matched==Counter((r,k,p) for r in docs for k in (0,16,31) for p in ("prefill","decode")),"Coverage")
    require(len({tuple(x) for x in heads.values()})==8 and len(seeds)==120, "Unexpected prefixes or pairs")
    hashes={r["source"]["x_sha256"] for r in anchor+records}
    print("Input count",len(records)+len(anchor),"unique input tensors",len(hashes))
    write_jsonl(dest/"manifest.jsonl",anchor+records)
    print("Verified 48 sources, 24 prefill and 96 individual decode inputs, 120 matched controls, 4 archive inputs.")
    print("Recombined decode inputs, codes and scales are byte identical to their unsplit equivalents.")
    print("Manifest SHA256",sha((dest/"manifest.jsonl").read_bytes()))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("source","requests","dest"):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    prepare(a.source,a.requests,a.dest)
