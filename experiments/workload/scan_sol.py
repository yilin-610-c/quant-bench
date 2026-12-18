"""Summarise the SOL Quant snapshot. Read metadata only, never execute the task sources."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parents[2] / "audit-cache"
REV = "63699402f003496acc3af4eb534a5304a8ac1ea9"
EXPECTED = "aa30e9a66ac2292499eacb1cc73ad789ddc7c5f5808ddb10d9dc211e94560036"


def scan(file, out):
    import duckdb

    if hashlib.sha256(file.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Use the pinned Quant.parquet from " + REV)
    with duckdb.connect(":memory:") as db:
        data = db.execute("select name, hf_id, custom_inputs_entrypoint, outputs, workloads "
                          "from read_parquet(?) order by name", [str(file)]).fetchall()

    tasks = []
    tolerances, input_types, output_types = Counter(), Counter(), Counter()
    for name, model, fn, spec, wl in data:
        outputs = json.loads(spec)
        workloads = json.loads(wl)
        custom = 0
        slots = set()
        for w in workloads:
            types = {v["type"] for v in w["inputs"].values()}
            slots |= types
            custom += int("custom" in types)
            input_types.update(v["type"] for v in w["inputs"].values())
            tolerances.update([json.dumps(w["tolerance"], sort_keys=True)])
        output_types.update(t["dtype"] for t in outputs.values())
        tasks.append(dict(task=name, model=model, workloads=len(workloads),
                          custom_input_function=fn or "", workloads_using_custom=custom,
                          input_kinds=" / ".join(sorted(slots)),
                          outputs=" / ".join(f"{k} ({v['dtype']})" for k,v in outputs.items())))
    summary = dict(
        revision=REV, tasks=len(tasks), workloads=sum(r["workloads"] for r in tasks),
        with_custom=sum(bool(r["custom_input_function"]) for r in tasks),
        workloads_using_custom=sum(r["workloads_using_custom"] for r in tasks),
        input_field_counts=input_types, output_field_counts=output_types,
        policies=[dict(policy=json.loads(p), workloads=n) for p,n in tolerances.items()],
        exception_to_16=[r["task"] for r in tasks if r["workloads"] != 16],
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sol-quant.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(tasks[0]))
        writer.writeheader()
        writer.writerows(tasks)
    (out / "sol-summary.json").write_bytes((json.dumps(summary, indent=2)+"\n").encode("utf8"))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=CACHE/"Quant.parquet")
    parser.add_argument("--out", type=Path, default=ROOT)
    args=parser.parse_args()
    if (CACHE/"lib").exists():
        sys.path.append(str(CACHE/"lib"))
    scan(args.file, args.out)
