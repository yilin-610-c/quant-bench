"""Cross-check the pilot inputs against the original captures. No candidate or generator runs."""
import csv
from pathlib import Path
import argparse
import sys
from collections import Counter
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from workloads import tensors, read_jsonl, validate_meta, same_bytes


def verify(data):
    sources=[]
    articles={}
    decisions=[]
    for raw, folder, table in [
        (data/"mpnet-dev", data/"baseline", "results/routes.csv"),
        (data/"smol/captures", data/"smol/bundle", "results/smol/routes.csv")
    ]:
        src=read_jsonl(folder/"sources/manifest.jsonl")
        sources.extend(src)
        records=read_jsonl(folder/"workloads.jsonl")
        with (BASE/table).open() as f:
            summary=list(csv.DictReader(f))
        assert [(r["source_id"],r["task"],r["status"]) for r in records]==[
            (r["source_id"],r["task"],r["status"]) for r in summary]
        decisions.extend(summary)
        captured={m["source_id"]:m for m in read_jsonl(raw/"manifest.jsonl")}
        for r in src:
            if r["model_id"]=="R4-synthetic":
                continue
            m=captured.pop(r["source_id"])
            assert r==dict(m,tensor_file=r["tensor_file"])
            a=tensors(raw,m["tensor_file"])
            assert same_bytes(a,tensors(folder/"sources",r["tensor_file"]))
            label=(m["document_id"],m["text_sha256"],m["corpus_revision"],m["split"])
            assert articles.setdefault(m["request_id"],label)==label
            tasks={t["task"]:t for t in records if t["source_id"]==m["source_id"] and t["status"]=="ready"}
            assert set(tasks)==({"c2_a8","fp8","t2"} if "gate" in a else {"c2_a8","fp8"})
            for k,t in tasks.items():
                x=tensors(folder/"inputs",t["tensor_file"])["X"]
                if k=="t2":
                    assert np.array_equal(x,np.hstack([a["gate"],a["up"]]).astype(np.float16))
                if k=="c2_a8":
                    assert np.array_equal(x,a["x"].astype(np.float16))
                if k=="fp8":
                    # Independent nearest-even BF16 conversion of finite FP32 inputs.
                    bits=a["x"].view(np.uint32)
                    rounded=(bits+0x7fff+((bits>>16)&1)) & np.uint32(0xffff0000)
                    assert np.array_equal(x.view(np.uint32),rounded)
        assert not captured
    validate_meta(sources)
    assert len(articles)==len({x[0] for x in articles.values()})==len({x[1] for x in articles.values()})==8
    assert Counter(v[3] for v in articles.values())=={"dev":4,"holdout":4}
    for key,label in articles.items():
        entries=[m for m in sources if m["request_id"]==key]
        smol=[m for m in entries if m.get("model_type")=="llama"]
        mp=[m for m in entries if m.get("model_type")=="mpnet"]
        assert {r["layer"] for r in mp}==({0,6,11} if label[3]=="dev" else set())
        assert len(smol)==6 and len(mp)==(3 if label[3]=="dev" else 0)
        for i in (0,12,23):
            ph={r["phase"]:r for r in smol if r["layer"]==i}
            a,b=ph["prefill"],ph["decode"]
            assert a["positions"]==list(range(32)) and b["positions"]==list(range(32,36))
            assert a["token_ids"]==b["token_ids"][:32] and len(b["token_ids"])==36
    print("Verified 8 article IDs and text hashes, 4 dev and 4 pilot holdout.")
    print("Checked 60 raw model records against stored bundles and all derived input casts.")
    print(len(sources),"sources,",len(decisions),"decisions",dict(Counter(r["status"] for r in decisions)))
    for model in sorted({r["model_id"] for r in decisions}):
        rows=[r for r in decisions if r["task"]=="c2_a8" and r["model_id"]==model]
        print(model,{k:sum(int(r[k]) for r in rows) for k in ["rows","scale_rows","code_rows","changed_codes"]})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    verify(p.parse_args().data)
