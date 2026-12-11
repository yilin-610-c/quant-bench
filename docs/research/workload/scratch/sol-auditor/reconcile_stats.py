#!/usr/bin/env python3
"""Deep dataset reconciliation and full custom-task extractor for SOL-ExecBench rev 63699402."""

from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("/tmp/quant-audit.LIOiLYhx/d/data")
OUT_DIR = Path("/home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor")
SUBSETS = ["L1", "L2", "Quant", "FlashInfer-Bench"]


def classify_precision(inputs: dict, outputs: dict, subset: str, name: str) -> str:
    in_dtypes = {v["dtype"] for v in inputs.values() if v.get("shape") is not None}
    out_dtypes = {v["dtype"] for v in outputs.values() if v.get("shape") is not None}
    all_dtypes = in_dtypes | out_dtypes
    lname = name.lower()
    if "nvfp4" in lname or "float4_e2m1fn_x2" in all_dtypes or "float4_e2m1" in all_dtypes:
        return "NVFP4"
    if "fp8" in lname or "float8_e4m3fn" in all_dtypes or "float8_e5m2" in all_dtypes:
        return "FP8"
    float_dtypes = [d for d in all_dtypes if d in ("bfloat16", "float16", "float32", "float64")]
    if not float_dtypes:
        return "Mixed (int/bool only)"
    # Check primary compute tensor dtype
    if "bfloat16" in in_dtypes or "bfloat16" in out_dtypes:
        if "float16" in in_dtypes:
            return "BF16+FP16"
        return "BF16"
    if "float16" in in_dtypes or "float16" in out_dtypes:
        return "FP16"
    if "float32" in in_dtypes or "float32" in out_dtypes:
        return "FP32"
    return f"Other({sorted(all_dtypes)})"


def is_backward(name: str, desc: str) -> bool:
    ln = name.lower()
    ld = (desc or "").lower()
    if "backward" in ln or "_bwd" in ln or ln.endswith("_grad"):
        return True
    if "backward pass" in ld or "gradients with respect to" in ld or "gradient with respect to" in ld:
        return True
    return False


def main() -> None:
    all_rows = []
    stats = {
        "subset_counts": {},
        "workload_counts": {},
        "forward_backward": defaultdict(lambda: Counter()),
        "precision_by_subset": defaultdict(lambda: Counter()),
        "precision_total": Counter(),
        "unique_hf_ids_all": set(),
        "unique_hf_ids_by_subset": {},
        "scalar_only_tasks": [],
        "fib_safetensors_details": [],
        "non_16_workload_tasks": [],
        "precision_edge_cases": [],
    }

    for sub in SUBSETS:
        rows = pq.read_table(DATA_DIR / f"{sub}.parquet").to_pylist()
        stats["subset_counts"][sub] = len(rows)
        sub_wl = 0
        sub_hf = set()
        for r in rows:
            name = r["name"]
            desc = r.get("description") or ""
            hf_id = r.get("hf_id") or None
            inputs = json.loads(r["inputs"])
            outputs = json.loads(r["outputs"])
            workloads = json.loads(r["workloads"])
            ep = r.get("custom_inputs_entrypoint")
            ref = r["reference"]

            sub_wl += len(workloads)
            if hf_id:
                sub_hf.add(hf_id)
                stats["unique_hf_ids_all"].add(hf_id)

            bwd = is_backward(name, desc)
            stats["forward_backward"][sub]["backward" if bwd else "forward"] += 1

            prec = classify_precision(inputs, outputs, sub, name)
            stats["precision_by_subset"][sub][prec] += 1
            stats["precision_total"][prec] += 1

            in_dtypes = {k: v["dtype"] for k, v in inputs.items()}
            out_dtypes = {k: v["dtype"] for k, v in outputs.items()}
            # Check if integer/bool dominated
            non_scalar_in = [v["dtype"] for v in inputs.values() if v.get("shape") is not None]
            non_scalar_out = [v["dtype"] for v in outputs.values() if v.get("shape") is not None]
            if not any(d.startswith("float") or d == "bfloat16" for d in non_scalar_in + non_scalar_out):
                stats["precision_edge_cases"].append((sub, name, in_dtypes, out_dtypes))
            elif len({d for d in non_scalar_in + non_scalar_out if d.startswith("float") or d == "bfloat16"}) > 1 and sub in ("L1", "L2"):
                stats["precision_edge_cases"].append((sub, name, in_dtypes, out_dtypes))

            w_types = set()
            st_keys = defaultdict(set)
            for w in workloads:
                for k, v in w["inputs"].items():
                    w_types.add(v["type"])
                    if v["type"] == "safetensors":
                        st_keys[k].add(v["tensor_key"])

            if w_types == {"scalar"}:
                stats["scalar_only_tasks"].append({
                    "subset": sub, "name": name, "hf_id": hf_id,
                    "inputs": inputs, "outputs": outputs, "description": desc
                })

            if sub == "FlashInfer-Bench" and st_keys:
                w0_inputs = {k: v["type"] for k, v in workloads[0]["inputs"].items()}
                stats["fib_safetensors_details"].append({
                    "name": name,
                    "num_workloads": len(workloads),
                    "input_types_w0": w0_inputs,
                    "safetensors_inputs": {k: sorted(v) for k, v in st_keys.items()},
                })

            if sub != "FlashInfer-Bench" and len(workloads) != 16:
                stats["non_16_workload_tasks"].append((sub, name, len(workloads)))

            all_rows.append((sub, r))

        stats["workload_counts"][sub] = sub_wl
        stats["unique_hf_ids_by_subset"][sub] = len(sub_hf)

    print("=== SUBSET & WORKLOAD COUNTS ===")
    print("Tasks:", stats["subset_counts"], "Total:", sum(stats["subset_counts"].values()))
    print("Workloads:", stats["workload_counts"], "Total:", sum(stats["workload_counts"].values()))
    print("\n=== FORWARD / BACKWARD ===")
    tot_f = tot_b = 0
    for sub in SUBSETS:
        f = stats["forward_backward"][sub]["forward"]
        b = stats["forward_backward"][sub]["backward"]
        tot_f += f; tot_b += b
        print(f"  {sub}: forward={f}, backward={b}")
    print(f"  TOTAL: forward={tot_f}, backward={tot_b}")

    print("\n=== PRECISION BY SUBSET ===")
    for sub in SUBSETS:
        print(f"  {sub}: {dict(stats['precision_by_subset'][sub])}")
    print(f"  TOTAL: {dict(stats['precision_total'])}")

    print("\n=== UNIQUE hf_id ===")
    print("  By subset:", stats["unique_hf_ids_by_subset"])
    print("  Total unique hf_id across all subsets:", len(stats["unique_hf_ids_all"]))

    print("\n=== NON-16 WORKLOAD TASKS (excl. FIB) ===")
    for x in stats["non_16_workload_tasks"]:
        print(" ", x)

    print("\n=== SCALAR-ONLY TASKS ===")
    for x in stats["scalar_only_tasks"]:
        print(" ", x["subset"], x["name"], "inputs=", x["inputs"], "outputs=", x["outputs"])

    print("\n=== FIB SAFETENSORS DETAILS ===")
    for x in stats["fib_safetensors_details"]:
        print(" ", x["name"], "wls=", x["num_workloads"], "w0=", x["input_types_w0"])

    print("\n=== INTEGER/BOOL OR MIXED-FLOAT PRECISION EDGE CASES ===")
    for sub, name, ind, outd in stats["precision_edge_cases"]:
        if not any(d.startswith("float") or d == "bfloat16" for d in list(ind.values()) + list(outd.values())):
            print("  INT/BOOL ONLY:", sub, name, "in=", ind, "out=", outd)
    # Count L1/L2 tasks that have both bf16 and fp32 tensors
    bf16_fp32 = [x for x in stats["precision_edge_cases"] if any(d.startswith("float") or d == "bfloat16" for d in list(x[2].values()) + list(x[3].values()))]
    print(f"  Tasks with multiple float dtypes in L1/L2: {len(bf16_fp32)}")


if __name__ == "__main__":
    main()
