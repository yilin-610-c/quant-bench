"""Replay frozen records only. Explain differences without changing the scoring path."""
from pathlib import Path
import json
import sys

import numpy as np
from safetensors.torch import save_file, load_file

from qkbench.bench.catalog import CATALOG, read_task, digest, DecodeCase
from qkbench.bench.kv4 import fixture, compare, projections
from qkbench.bench.kv4_oracle import history
from qkbench.bench.solution import Solution, Runner


def intermediate_rounding(row, tables, pages, n, cast_rope):
    # Alternative arithmetic, never used for qualification or feedback.
    x = row.reshape(48, 128).astype(np.float64)
    phase = n / np.power(500000., np.arange(64)/64)
    complex_x = x[:40, :64] + 1j*x[:40, 64:]
    r = complex_x * np.exp(1j*phase)
    rotated = np.hstack((r.real,r.imag))
    if cast_rope:
        rotated = rotated.astype(np.float32)
    rotated = rotated.astype(np.float16)
    q = rotated[:32].astype(np.float64).reshape(8,4,128)
    full=[]
    for table, vec in zip(tables, (rotated[32:], x[40:])):
        old = history(pages, table, n)
        full.append(np.concatenate([old,vec[:,None]],axis=1).astype(np.float64))
    logits = q @ full[0].transpose(0,2,1) / np.sqrt(128.)
    weights = np.exp(logits - np.max(logits,axis=-1,keepdims=True))
    weights /= weights.sum(axis=-1,keepdims=True)+1e-6
    return (weights@full[1]).reshape(32,128)


def main():
    cpu = sys.argv[1] == "--cpu"
    src, dest, projection_dir, *logs = map(Path, sys.argv[2:] if cpu else sys.argv[1:])
    d, cases = read_task(CATALOG / "qserve_kv4")
    solution = Solution.model_validate_json(src.read_text())
    key = digest(solution.model_dump(mode="json"))
    rows = [(log.stem,json.loads(line)) for log in logs for line in log.read_text().splitlines()]
    assert rows and all(r["solution_digest"]==key for _,r in rows)
    results=[]
    with Runner(solution, "cpu" if cpu else "cuda") as runner:
        runner.rpc("build",spec=solution.spec.model_dump(mode="json"), key=key, stateful=True)
        for label, row in rows:
            meta = dict(row["workload"])
            sources = meta.pop("projection_sources", None)
            seqs = None
            projected = None
            if sources and sources[0].get("version") == "pre-rope-v1":
                from qkbench.bench.workloads import select
                groups = select(projection_dir, d.name, sources[0]["split"], cases[0])
                projected, = [g for g in groups if g.model_dump(mode="json", exclude={"tolerance"}) == row["workload"]]
                meta = projected.case.model_dump(exclude={"tolerance"})
            elif sources:
                records = projections(projection_dir, sources[0]["split"])
                assert [r for _,r in records] == sources
                seqs = [x for x,_ in records]
            case = DecodeCase.model_validate(meta)
            assert row["definition_digest"] == digest(d.model_dump(mode="json"))
            assert row["case_digest"] == digest([row["workload"],row["effective_seed"]])
            for draw in range(1 if sources else 2):
                seed = row["effective_seed"] + draw
                args, gold = projected.make(None) if projected else fixture(case,seed,seqs)
                save_file(dict(zip(d.inputs,args)), str(runner.directory/"inputs.safetensors"))
                runner.rpc("stage",inputs=list(d.inputs),outputs=[([case.axes["M"],32,128],"float16")])
                runner.rpc("verify_decode")
                y=load_file(str(runner.directory/"result0.safetensors"))["0"]
                cache=load_file(str(runner.directory/"state0.safetensors"))["Cache"]
                observed=compare(args,gold,y,cache)
                logged=row["checks"][2*draw]
                assert all(logged[k]==v for k,v in observed.items())
                x,ids,ns,pages=[a.numpy() for a in args]
                matches={}
                for rotate32 in (False,True):
                    full=np.stack([intermediate_rounding(a,b,pages.view(np.uint8),n,rotate32)
                                   for a,b,n in zip(x,ids,ns,strict=True)])
                    for output32 in (False,True):
                        alt=(full.astype(np.float32) if output32 else full).astype(np.float16)
                        if not rotate32 and not output32:
                            assert np.array_equal(alt,gold.y.astype(np.float16))
                        name=("via32" if rotate32 else "direct")+"_"+("via32" if output32 else "direct")
                        matches[name]=int(np.count_nonzero(alt!=y.numpy()))
                results.append(dict(group=label, source=case.activation_source, request_lengths=case.histories, draw=draw, elements=y.numel(), differences=matches))
    with dest.open("x") as f:
        json.dump(dict(solution_digest=key,draws=results),f,indent=2)


if __name__=="__main__":
    main()
