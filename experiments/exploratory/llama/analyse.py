"""Audit a frozen replay. Keep original decisions distinct from numerical diagnostics."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,csv,hashlib,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"inspect"))
from task2_audit import audit


def expect(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(path):
    return [json.loads(r) for r in path.read_text().splitlines() if r]


def csvfile(dest,name,rows):
    with (dest/name).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(records,columns):
    grouped=defaultdict(list)
    for r in records:
        grouped[tuple(r[x] for x in columns)].append(r)
    for key,rr in sorted(grouped.items()):
        out=dict(zip(columns,key))
        out.update(calls=len(rr),requests=len({x["request_id"] for x in rr if x["kind"]!="archive"}),
                   affected_requests=len({x["request_id"] for x in rr if not x["exact"] and x["kind"]!="archive"}))
        for k in ["rows","r4","exact","staged_exact","code_count","vs_numpy","vs_staged",
                  "numpy_vs_staged","scale_vs_numpy","scale_vs_staged","outside","ambiguous"]:
            out[k]=sum(r[k] for r in rr)
        yield out


def compare(root,dest,implementations):
    cases=root/"cases"
    manifest=cases/"manifest.jsonl"
    entries=read(manifest)
    expect(len(entries)==244 and len({r["id"] for r in entries})==244,"Wrong input count")
    with (HERE.parent/"agent_evidence/observations.csv").open() as f:
        archive={(r["version"],int(r["M"]),int(r["seed"])):r for r in csv.DictReader(f)
                 if r["task"]=="swiglu" and r["phase"]=="performance" and r["I_or_N"]=="14336"}
    result=[]
    details=[]
    provenance={}
    per_input=defaultdict(dict)
    for impl in implementations:
        path=root/"outputs"/impl
        logs=read(path/"checks.jsonl")
        info=json.loads((path/"run.json").read_text())
        expect(info["submission"]==impl and info["completed"]==len(logs)==244 and
               info["manifest_sha256"]==digest(manifest.read_bytes()) and
               info["replay_sha256"]==digest((HERE/"replay/replay.py").read_bytes()),"Incomplete run")
        provenance[impl]=info
        for r,case in zip(logs,entries,strict=True):
            name=case["id"]
            source=case["source"]
            xfile=cases/case["path"]
            with np.load(xfile,allow_pickle=False) as src:
                expect(r["case"]==case and r["X_sha256"]==source["x_sha256"]==
                    digest(src["X"].tobytes()),"Changed input "+name)
            yfile=path/(name+".npz")
            expect(r["repeat_equal"] and r["checks"][0]==r["checks"][1],"Nonrepeatable "+name)
            with np.load(yfile,allow_pickle=False) as y, np.load(path/"repeat"/yfile.name,allow_pickle=False) as z:
                hashes=[]
                for k in ["codes","scales"]:
                    expect(y[k].tobytes()==z[k].tobytes(),"Writeback changed "+name)
                    hashes.append(digest(y[k].tobytes()))
                per_input[name][impl]=tuple(hashes)
            v=audit(xfile,yfile,limit=5000)
            expect(v["status"]=="ok",str(v.get("reason")))
            c,s=v["codes"],v["scales"]
            check=r["checks"][0]["outputs"]
            for stats,field in [(c,"codes"),(s,"scales")]:
                expect(all(stats[key]==check[field][key] for key in ("elements","outside","ambiguous"))
                  and stats["vs_numpy"]==check[field]["different"] and stats["numpy_outside"]==0,
                  "Offline reconstruction disagrees with saved result "+name+" "+field)
            if source["kind"]=="archive":
                old=archive[impl,source["rows"],source["seed"]]
                for key,n in [("r4_pass",r["r4_pass"]),("exact_pass",r["exact_pass"]),
                              ("different",c["vs_numpy"]),("ambiguous",c["ambiguous"]),
                              ("scale_different",s["vs_numpy"])]:
                    expect(int(old[key])==n,f"Historical mismatch {impl} {key} {name}")
            result.append(dict(impl=impl,id=name,kind=source["kind"],request_id=source["request_id"],
                 split=source["split"],layer=source["layer"],phase=source["phase"],rows=source["rows"],
                 pair=source.get("pair",""),r4=int(r["r4_pass"]),exact=int(r["exact_pass"]),
                 staged_exact=int(not (c["vs_staged"] or s["vs_staged"])),code_count=c["elements"],
                 vs_numpy=c["vs_numpy"],vs_staged=c["vs_staged"],numpy_vs_staged=c["numpy_vs_staged"],
                 scale_vs_numpy=s["vs_numpy"],scale_vs_staged=s["vs_staged"],
                 outside=c["outside"]+s["outside"],ambiguous=c["ambiguous"]))
            expect(len(v["examples"])<5000,"Increase the example limit")
            details.extend(dict(impl=impl,id=name,kind=source["kind"],**e) for e in v["examples"])
        print(impl,len(logs),"records fully checked",flush=True)
    for r in result:
        r["same_as_official"]=int(per_input[r["id"]][r["impl"]]==per_input[r["id"]]["official"])
    dest.mkdir(exist_ok=False)
    csvfile(dest,"calls.csv",result)
    csvfile(dest,"summary.csv",list(summarize(result,["impl","kind"])))
    csvfile(dest,"phase.csv",list(summarize(result,["impl","kind","phase"])))
    csvfile(dest,"detail.csv",list(summarize(result,["impl","kind","split","phase","layer"])))
    csvfile(dest,"positions.csv",details)
    (dest/"runs.json").write_text(json.dumps(provenance,indent=2))
    for name in implementations:
        different=Counter(r["kind"] for r in result if r["impl"]==name and not r["same_as_official"])
        print(name,"calls differing from the official output",dict(different))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("dest",type=Path)
    a=ap.parse_args()
    compare(a.root,a.dest,["official","s1","s2"])
