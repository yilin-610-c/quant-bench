"""Check the task-level evidence without invoking any model or using feedback on holdout."""
from pathlib import Path
from collections import Counter
import json
import os
import csv

import torch
from qkbench.bench.catalog import CATALOG, GEMM, SWIGLU, KV4, read_task, TASKS
from qkbench.bench.inputs import Fixtures
from qkbench.bench.suite import select_suite
from qkbench.agent.qserve.study import eligible, read, summarize_archive as summarize
from qkbench.agent.qserve.experiment import feedback, safe_error

p0 = Path(os.environ["p0"])
base = Path(os.environ["next"])
h100 = {}
for item in ("terra", "deepseek", "luna","sol"):
    data=read(p0/f"h100/{item}.jsonl")
    assert len(data)==10
    ok=sum(eligible(r) for r in data)
    times=sum(bool(r["performance"]) for r in data)
    assert (ok,times)==((10,5) if item=="terra" else (0,0))
    h100[item]=dict(scenarios=len(data),eligible=ok,timed=times)
    if item=='terra':
        try:feedback(data,data)
        except ValueError:pass
        else:raise AssertionError("private feedback")
        assert sum(c["fp32_heads"] for r in data for c in r["checks"])==2
        continue
    detail=feedback(data,read(base/"anchors/kv4-official-dev.jsonl"))
    if item=='deepseek':
        assert all(x["cache_and_readback_ok"] and x["Y_ok"] is False for x in detail)
    else:
        assert all(x["Y_ok"] is None for x in detail)
        msgs=set(x["error"] for x in detail)
        assert len(msgs)==1
        text=msgs.pop()
        assert "round" in text if item=='luna' else ("192" in text and "CUDART_INF" in text)
        assert not any(s in text for s in ('/tmp/','inputs','traceback','rint'))
        h100[item]['message']=text
ref={}
shared=0
fixtures=Fixtures(Path("artifacts/weights"))
for split in ('dev','holdout'):
    groups={}
    for t,name in (('gemm',GEMM),('swiglu',SWIGLU),('kv4',KV4)):
        rs=read(p0/f"ref/{t}-{split}.jsonl")
        anchors=read(base/f'anchors/{t}-official-{split}.jsonl')
        assert [r["case_digest"] for r in rs]==[r["case_digest"] for r in anchors]
        assert all(r["status"] in ("passed","matched") for r in rs)
        ref[f'{t}-{split}']=len(rs)
        if name!=KV4:
            _,templates=read_task(CATALOG/TASKS[name])
            groups[t]=select_suite(base/'data',name,split,templates)[0]
    x,y=groups["gemm"][13],groups["swiglu"][9]
    for down,act in ((x,y),(x.alternate,y.alternate)):
        assert down.meta.source_id==act.meta.source_id
        args,_=down.make(fixtures)
        _,(codes,scale)=act.make(fixtures)
        assert torch.equal(args[0],codes) and torch.equal(args[-1],scale)
        shared+=1
    old=read(base/f"anchors/kv4-official-{split}.jsonl")
    assert not summarize("kv4",old,old,split)["formal"]
print("Shared pairs verified",shared)
payload=dict(reference=ref,shared_pairs=shared,smoke=h100)
(p0/'verified.json').write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
