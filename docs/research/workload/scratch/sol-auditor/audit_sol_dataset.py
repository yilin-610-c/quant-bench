#!/usr/bin/env python3
"""Read-only audit script for SOL-ExecBench pinned dataset (rev 63699402f003496acc3af4eb534a5304a8ac1ea9)."""

from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("/tmp/quant-audit.LIOiLYhx/d/data")
DECODED_DIR = Path("/tmp/quant-audit.LIOiLYhx/d/decoded")
OUT_DIR = Path("/home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor")
SUBSETS = ["L1", "L2", "Quant", "FlashInfer-Bench"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_ast_funcs(src: str) -> list[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ["<SYNTAX_ERROR>"]
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]


def extract_func_source(src: str, func_name: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            start = node.lineno - 1
            if node.decorator_list:
                start = min(d.lineno - 1 for d in node.decorator_list)
            end = node.end_lineno
            return "\n".join(lines[start:end])
    return None


def main() -> None:
    summary = {
        "parquet_hashes": {},
        "subsets": {},
        "all_tasks_count": 0,
        "anomalies": [],
        "custom_or_entrypoint_tasks": [],
        "fib_input_summary": [],
    }

    for sub in SUBSETS:
        pq_path = DATA_DIR / f"{sub}.parquet"
        summary["parquet_hashes"][sub] = {
            "path": str(pq_path),
            "size_bytes": pq_path.stat().st_size,
            "sha256": sha256_file(pq_path),
        }
        table = pq.read_table(pq_path)
        rows = table.to_pylist()
        summary["all_tasks_count"] += len(rows)

        sub_stats = {
            "num_tasks": len(rows),
            "columns": table.column_names,
            "total_workloads": 0,
            "workloads_per_task_dist": Counter(),
            "has_entrypoint_count": 0,
            "has_custom_workload_count": 0,
            "has_both_entrypoint_and_custom_wl": 0,
            "has_entrypoint_but_no_custom_wl": [],
            "has_custom_wl_but_no_entrypoint": [],
            "has_get_inputs_def_but_no_entrypoint": [],
            "mixed_custom_noncustom_within_workload": [],
            "mixed_custom_noncustom_across_workloads": [],
            "workload_input_type_combos": Counter(),
            "task_input_type_combos": Counter(),
            "input_dtypes_counter": Counter(),
            "output_dtypes_counter": Counter(),
            "backward_name_or_desc_count": 0,
            "hf_id_present_count": 0,
            "hf_id_empty_or_null": [],
            "unique_hf_ids": set(),
            "entrypoint_names": Counter(),
        }

        for r in rows:
            name = r["name"]
            desc = r.get("description") or ""
            hf_id = r.get("hf_id")
            ep = r.get("custom_inputs_entrypoint")
            inputs = json.loads(r["inputs"])
            outputs = json.loads(r["outputs"])
            axes = json.loads(r["axes"])
            workloads = json.loads(r["workloads"])
            ref = r["reference"]

            funcs = extract_ast_funcs(ref)
            sub_stats["total_workloads"] += len(workloads)
            sub_stats["workloads_per_task_dist"][len(workloads)] += 1

            if hf_id:
                sub_stats["hf_id_present_count"] += 1
                sub_stats["unique_hf_ids"].add(hf_id)
            else:
                sub_stats["hf_id_empty_or_null"].append(name)

            if "backward" in name.lower() or "bwd" in name.lower() or "backward" in desc.lower():
                sub_stats["backward_name_or_desc_count"] += 1

            for spec in inputs.values():
                sub_stats["input_dtypes_counter"][spec["dtype"]] += 1
            for spec in outputs.values():
                sub_stats["output_dtypes_counter"][spec["dtype"]] += 1

            task_types = set()
            wl_has_custom = False
            wl_has_noncustom = False
            safetensors_refs = []
            for wi, w in enumerate(workloads):
                w_types = set()
                for iname, ispec in w["inputs"].items():
                    t = ispec.get("type")
                    w_types.add(t)
                    task_types.add(t)
                    if t == "safetensors":
                        safetensors_refs.append((wi, iname, ispec.get("path"), ispec.get("tensor_key")))
                combo = "+".join(sorted(w_types))
                sub_stats["workload_input_type_combos"][combo] += 1
                if "custom" in w_types:
                    wl_has_custom = True
                    if len(w_types) > 1:
                        sub_stats["mixed_custom_noncustom_within_workload"].append((name, wi, sorted(w_types)))
                else:
                    wl_has_noncustom = True

            sub_stats["task_input_type_combos"]["+".join(sorted(task_types))] += 1
            if wl_has_custom and wl_has_noncustom:
                sub_stats["mixed_custom_noncustom_across_workloads"].append(name)

            if ep:
                sub_stats["has_entrypoint_count"] += 1
                sub_stats["entrypoint_names"][ep] += 1
            if wl_has_custom:
                sub_stats["has_custom_workload_count"] += 1
            if ep and wl_has_custom:
                sub_stats["has_both_entrypoint_and_custom_wl"] += 1
            if ep and not wl_has_custom:
                sub_stats["has_entrypoint_but_no_custom_wl"].append(
                    {"name": name, "entrypoint": ep, "task_input_types": sorted(task_types), "funcs": funcs}
                )
            if wl_has_custom and not ep:
                sub_stats["has_custom_wl_but_no_entrypoint"].append(name)
            if not ep and any("input" in fn.lower() for fn in funcs if fn != "run"):
                sub_stats["has_get_inputs_def_but_no_entrypoint"].append({"name": name, "funcs": funcs})

            if sub == "FlashInfer-Bench":
                summary["fib_input_summary"].append({
                    "name": name,
                    "hf_id": hf_id,
                    "num_workloads": len(workloads),
                    "input_types": sorted(task_types),
                    "safetensors_count": len(safetensors_refs),
                    "safetensors_sample": safetensors_refs[:3],
                    "input_dtypes": {k: v["dtype"] for k, v in inputs.items()},
                    "funcs": funcs,
                })

            if ep or wl_has_custom or any("input" in fn.lower() for fn in funcs if fn != "run"):
                fn_name = ep or next((fn for fn in funcs if "input" in fn.lower() and fn != "run"), None)
                fn_src = extract_func_source(ref, fn_name) if fn_name else None
                # Also grab full reference header / helper functions if short or needed
                summary["custom_or_entrypoint_tasks"].append({
                    "subset": sub,
                    "name": name,
                    "hf_id": hf_id,
                    "description": desc,
                    "custom_inputs_entrypoint": ep,
                    "has_custom_in_workloads": wl_has_custom,
                    "task_input_types": sorted(task_types),
                    "num_workloads": len(workloads),
                    "axes": axes,
                    "inputs": inputs,
                    "outputs": outputs,
                    "top_level_funcs": funcs,
                    "entrypoint_source": fn_src,
                    "full_reference_lines": len(ref.splitlines()),
                })

        # Convert Counters/sets for JSON serialization
        sub_stats["workloads_per_task_dist"] = dict(sorted(sub_stats["workloads_per_task_dist"].items()))
        sub_stats["workload_input_type_combos"] = dict(sub_stats["workload_input_type_combos"])
        sub_stats["task_input_type_combos"] = dict(sub_stats["task_input_type_combos"])
        sub_stats["input_dtypes_counter"] = dict(sub_stats["input_dtypes_counter"])
        sub_stats["output_dtypes_counter"] = dict(sub_stats["output_dtypes_counter"])
        sub_stats["unique_hf_ids_count"] = len(sub_stats["unique_hf_ids"])
        sub_stats["unique_hf_ids"] = sorted(sub_stats["unique_hf_ids"])
        sub_stats["entrypoint_names"] = dict(sub_stats["entrypoint_names"])
        summary["subsets"][sub] = sub_stats

    # Also check decoded/ directory for any extra fields (like op_type!)
    decoded_extra_fields = Counter()
    decoded_counts = {}
    for sub in SUBSETS:
        sub_dir = DECODED_DIR / sub
        if sub_dir.is_dir():
            kdirs = sorted(d for d in sub_dir.iterdir() if d.is_dir())
            decoded_counts[sub] = len(kdirs)
            for kd in kdirs:
                defn_path = kd / "definition.json"
                if defn_path.exists():
                    defn = json.loads(defn_path.read_text())
                    for k in defn.keys():
                        decoded_extra_fields[k] += 1
    summary["decoded_counts"] = decoded_counts
    summary["decoded_definition_keys"] = dict(decoded_extra_fields)

    out_path = OUT_DIR / "raw_audit_dump.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    for sub in SUBSETS:
        s = summary["subsets"][sub]
        print(f"\n=== {sub} ({s['num_tasks']} tasks, {s['total_workloads']} workloads) ===")
        print("  entrypoint:", s["has_entrypoint_count"], "custom_wl:", s["has_custom_workload_count"], "both:", s["has_both_entrypoint_and_custom_wl"])
        print("  entrypoint_names:", s["entrypoint_names"])
        print("  task_input_type_combos:", s["task_input_type_combos"])
        print("  workload_input_type_combos:", s["workload_input_type_combos"])
        print("  workloads_per_task_dist:", s["workloads_per_task_dist"])
        print("  entrypoint_but_no_custom_wl:", [x["name"] for x in s["has_entrypoint_but_no_custom_wl"]])
        print("  custom_wl_but_no_entrypoint:", s["has_custom_wl_but_no_entrypoint"])
        print("  get_inputs_def_but_no_entrypoint:", s["has_get_inputs_def_but_no_entrypoint"])
        print("  mixed_within_wl:", s["mixed_custom_noncustom_within_workload"])
        print("  mixed_across_wl:", s["mixed_custom_noncustom_across_workloads"])
        print("  hf_id present:", s["hf_id_present_count"], "unique:", s["unique_hf_ids_count"], "missing:", len(s["hf_id_empty_or_null"]))
    print("\nDecoded counts:", summary["decoded_counts"])
    print("Decoded definition.json keys:", summary["decoded_definition_keys"])


if __name__ == "__main__":
    main()
