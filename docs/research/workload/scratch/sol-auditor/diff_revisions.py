#!/usr/bin/env python3
"""Compare HF dataset rev 7b9ba992 (2026-03-18) vs rev 63699402 (2026-04-15) in memory,
and check Mixed precision tasks."""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("/tmp/quant-audit.LIOiLYhx/d/data")
REV_OLD = "7b9ba992844ebecf6d2807e6e6c728bcc09bc638"


def load_remote_parquet(rev: str, subset: str):
    url = f"https://huggingface.co/datasets/nvidia/SOL-ExecBench/resolve/{rev}/data/{subset}.parquet"
    with urllib.request.urlopen(url, timeout=30) as resp:
        buf = resp.read()
    return pq.read_table(io.BytesIO(buf)).to_pylist()


def main() -> None:
    for sub in ["L1", "L2"]:
        new_rows = {r["name"]: r for r in pq.read_table(DATA_DIR / f"{sub}.parquet").to_pylist()}
        old_rows = {r["name"]: r for r in load_remote_parquet(REV_OLD, sub)}
        print(f"\n=== DIFF {sub}: old({REV_OLD[:8]})={len(old_rows)} vs new(63699402)={len(new_rows)} ===")
        added = sorted(set(new_rows) - set(old_rows))
        removed = sorted(set(old_rows) - set(new_rows))
        print(f"  added={added}, removed={removed}")

        old_ep = sum(1 for r in old_rows.values() if r.get("custom_inputs_entrypoint"))
        new_ep = sum(1 for r in new_rows.values() if r.get("custom_inputs_entrypoint"))
        old_cwl = sum(1 for r in old_rows.values() if any(any(v.get("type")=="custom" for v in w["inputs"].values()) for w in json.loads(r["workloads"])))
        new_cwl = sum(1 for r in new_rows.values() if any(any(v.get("type")=="custom" for v in w["inputs"].values()) for w in json.loads(r["workloads"])))
        old_wl = sum(len(json.loads(r["workloads"])) for r in old_rows.values())
        new_wl = sum(len(json.loads(r["workloads"])) for r in new_rows.values())
        print(f"  workloads: old={old_wl} -> new={new_wl} (delta={new_wl - old_wl})")
        print(f"  entrypoint: old={old_ep} -> new={new_ep}; custom_wl: old={old_cwl} -> new={new_cwl}")

        for name in sorted(set(old_rows) & set(new_rows)):
            o, n = old_rows[name], new_rows[name]
            diffs = []
            if o.get("custom_inputs_entrypoint") != n.get("custom_inputs_entrypoint"):
                diffs.append(f"ep: {o.get('custom_inputs_entrypoint')} -> {n.get('custom_inputs_entrypoint')}")
            ow, nw = json.loads(o["workloads"]), json.loads(n["workloads"])
            if len(ow) != len(nw):
                diffs.append(f"n_wl: {len(ow)} -> {len(nw)}")
            elif ow != nw:
                ow_types = {v["type"] for w in ow for v in w["inputs"].values()}
                nw_types = {v["type"] for w in nw for v in w["inputs"].values()}
                diffs.append(f"wl_changed(types: {sorted(ow_types)}->{sorted(nw_types)})")
            if o["reference"] != n["reference"]:
                diffs.append("reference_changed")
            if o["inputs"] != n["inputs"] or o["outputs"] != n["outputs"]:
                diffs.append("io_changed")
            if diffs:
                print(f"  CHANGED {name}: {', '.join(diffs)}")

    # Find multimodal position index task (possible 3rd Mixed precision task)
    print("\n=== Candidate 3rd Mixed precision tasks (int-heavy in L1/L2) ===")
    for sub in ["L1", "L2"]:
        for r in pq.read_table(DATA_DIR / f"{sub}.parquet").to_pylist():
            ins = json.loads(r["inputs"])
            outs = json.loads(r["outputs"])
            in_t = [v["dtype"] for v in ins.values() if v.get("shape") is not None]
            out_t = [v["dtype"] for v in outs.values() if v.get("shape") is not None]
            if any("int" in d or d == "bool" for d in out_t) or "position" in r["name"].lower() or "index" in r["name"].lower():
                print(f"  {sub}/{r['name']}: in={[(k, v['dtype']) for k, v in ins.items()]} out={[(k, v['dtype']) for k, v in outs.items()]}")


if __name__ == "__main__":
    main()
