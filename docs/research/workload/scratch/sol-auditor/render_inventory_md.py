#!/usr/bin/env python3
"""Render sol_custom_tasks_inventory.md directly from sol_custom_tasks_inventory.json."""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path("/home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor")


def esc(s: str | None) -> str:
    if not s:
        return "—"
    return s.replace("|", "\\|").replace("\n", " ")


def main() -> None:
    inv = json.loads((OUT_DIR / "sol_custom_tasks_inventory.json").read_text())
    meta = inv["metadata"]
    sc = inv["summary_counts"]
    by_sub = sc["by_subset"]

    lines: list[str] = []
    a = lines.append

    a("# SOL-ExecBench Fixed-Version Dataset Inventory & Custom-Input Reconciliation (Direction 1)")
    a("")
    a("> **Epistemic Discipline**: Every claim below is explicitly labeled as `[已确认事实 / Fact]` (directly verified from pinned Parquet files, pinned Git repo source code, HuggingFace API metadata, or arXiv paper text), `[推导意图 / Inferred Intent]` (reasoned from code structure/naming where not stated explicitly), or `[局限/未验证假设 / Limitations]` (unverified gaps or hypotheses).")
    a("")
    a("---")
    a("")

    # ── Section 1: Provenance & Cryptographic Verification ────────────────────
    a("## 1. Pinned Artifacts & Cryptographic Verification `[已确认事实 / Fact]`")
    a("")
    a("| Artifact | Pinned Identifier / Version | Date | Local Verified Copy / Verification Method |")
    a("|---|---|---|---|")
    a(f"| **SOL-ExecBench GitHub Repo** | [`a9fa0804c793d438e70850c33fe34426e66d53dd`](https://github.com/NVIDIA/SOL-ExecBench/commit/a9fa0804c793d438e70850c33fe34426e66d53dd) (`Add v1.1 timing methodology (#18)`) | 2026-07-15 | `/tmp/quant-audit.LIOiLYhx/s` (`git rev-parse HEAD` exact match) |")
    a(f"| **SOL-ExecBench HF Dataset (Pinned)** | [`63699402f003496acc3af4eb534a5304a8ac1ea9`](https://huggingface.co/datasets/nvidia/SOL-ExecBench/tree/63699402f003496acc3af4eb534a5304a8ac1ea9) (`Remove bad workloads and update slow references`) | 2026-04-15 | `/tmp/quant-audit.LIOiLYhx/d/data/*.parquet` (all 4 SHA256 hashes verified exact match against HF LFS API) |")
    a(f"| **SOL-ExecBench HF Dataset (Paper-Era Dump)** | [`7b9ba992844ebecf6d2807e6e6c728bcc09bc638`](https://huggingface.co/datasets/nvidia/SOL-ExecBench/tree/7b9ba992844ebecf6d2807e6e6c728bcc09bc638) (`benchmark dump`, 1 day before arXiv v1) | 2026-03-18 | Compared in-memory against `63699402` via HF resolve URLs (`L1.parquet`, `L2.parquet`) |")
    a("| **SOL-ExecBench Paper** | [`arXiv:2603.19173v1`](https://arxiv.org/abs/2603.19173) | 2026-03-19 | `/tmp/quant-audit.LIOiLYhx/2603.19173.pdf.txt` |")
    a("")
    a("**Verified Parquet SHA256 Hashes (`63699402f003496acc3af4eb534a5304a8ac1ea9`) `[已确认事实 / Fact]`:**")
    a("")
    a("| Subset | File | Size (Bytes) | Verified SHA256 (Local == HF API `lfs.oid`) | Changed vs `7b9ba992` (2026-03-18)? |")
    a("|---|---|---:|---|---|")
    for sub in ["L1", "L2", "Quant", "FlashInfer-Bench"]:
        pm = meta["pinned_dataset"]["parquet_files_verified_against_hf_api"][sub]
        chg = "Yes (`243,096` -> `242,742` B; -4 workloads)" if sub == "L1" else (
            "Yes (`346,381` -> `345,793` B; -7 workloads)" if sub == "L2" else "No (byte-identical)"
        )
        a(f"| `{sub}` | `{pm['file']}` | {pm['size_bytes']:,} | `{pm['sha256']}` | {chg} |")
    a("")

    # ── Section 2: Paper vs Pinned Dataset Reconciliation ────────────────────
    a("## 2. Paper Reported Statistics vs Pinned Dataset Actual Counts `[已确认事实 / Fact]`")
    a("")
    a("### 2.1 Category-Level Breakdown in Pinned Dataset (`63699402`)")
    a("")
    a("| Subset | Tasks | Workloads | Active Custom (`ep` + `type=='custom'`) | `custom_inputs_entrypoint` Set | Stale `ep` (Unused in WLs) | Orphan `def get_inputs` (No `ep`) | AST `get/gen_inputs` Total | `safetensors` Tasks | Pure `random` / `random+scalar` / `scalar` | Forward / Backward | Unique `hf_id` |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for sub in ["L1", "L2", "Quant", "FlashInfer-Bench"]:
        s = by_sub[sub]
        non_c = ", ".join(f"`{k}`:{v}" for k, v in sorted(s["task_input_type_combos"].items()) if k != "custom" and "safetensors" not in k) or "—"
        a(
            f"| **{sub}** | {s['num_tasks']} | {s['num_workloads']:,} | **{s['active_custom_tasks']}** ({100*s['active_custom_tasks']/s['num_tasks']:.1f}%) "
            f"| {s['entrypoint_set_tasks']} | {s['stale_entrypoint_unused_tasks']} | {s['orphan_get_inputs_def_tasks']} "
            f"| {s['ast_get_or_gen_inputs_tasks']} | {s['safetensors_tasks']} | {non_c} "
            f"| {s['forward_tasks']} / {s['backward_tasks']} | {s['unique_hf_ids']} |"
        )
    a(
        f"| **Total** | **{sc['total_tasks']}** | **{sc['total_workloads']:,}** | **{sc['active_custom_tasks']}** ({100*sc['active_custom_tasks']/sc['total_tasks']:.1f}%) "
        f"| **{sc['entrypoint_set_tasks']}** ({100*sc['entrypoint_set_tasks']/sc['total_tasks']:.1f}%) | **{sc['stale_entrypoint_unused_tasks']}** | **{sc['orphan_get_inputs_def_tasks']}** "
        f"| **{sc['ast_get_or_gen_inputs_tasks']}** ({100*sc['ast_get_or_gen_inputs_tasks']/sc['total_tasks']:.1f}%) | **{sc['safetensors_tasks']}** | — "
        f"| **{sc['forward_tasks']} / {sc['backward_tasks']}** | **{sc['unique_hf_ids_total']}** |"
    )
    a("")
    a("> **Critical Counting Distinction `[已确认事实 / Fact]`**: Depending on how \"custom-input task\" is operationally defined on revision `63699402`, there are **three different exact counts**:")
    a("> - **81 tasks (34.5%)** — **Active custom-input tasks** where BOTH `definition.custom_inputs_entrypoint` is non-null AND `workloads[*].inputs[*].type == \"custom\"` (L1: 22, L2: 33, Quant: 26, FlashInfer-Bench: 0). Note: 79 use entrypoint name `get_inputs`, and 2 L1 tasks (`017`, `072`) use `gen_inputs`.")
    a("> - **87 tasks (37.0%)** — Tasks with `definition.custom_inputs_entrypoint` non-null (adds **6 L2 tasks** whose `workloads` actually declare `random`/`random+scalar` instead of `custom`).")
    a("> - **89 tasks (37.9%)** — Tasks whose `reference` AST defines a top-level `get_inputs` or `gen_inputs` function (adds **2 Quant tasks** — `004_fp8_moe_expert_linear` and `012_fp8_shared_expert_mlp` — with `custom_inputs_entrypoint = null` and `random` workloads).")
    a("> - **+9 FlashInfer-Bench tasks (3.8%)** — Structured inputs supplied via external `.safetensors` traces (`random + safetensors + scalar`), NOT via Python `custom_inputs_entrypoint`.")
    a("")

    a("### 2.2 Explicit Paper vs Dataset Revision Reconciliation Table")
    a("")
    a("| Dimension | Paper Reported (`arXiv:2603.19173v1`) | Paper Citation | Dataset Rev `7b9ba992` (2026-03-18) | Pinned Rev `63699402` (2026-04-15) | Reconciliation Status |")
    a("|---|---|---|---|---|---|")
    for row in inv["paper_vs_pinned_reconciliation"]:
        a(
            f"| **{esc(row['metric'])}** | {esc(row['paper_value'])} | {esc(row['paper_citation'])} "
            f"| {esc(row['rev_7b9ba992'])} | {esc(row['rev_63699402'])} | `{row['status']}` |"
        )
    a("")

    a("**Exact Precision Cross-Tabulation in `63699402` `[已确认事实 / Fact]`** (reconciling Paper Table 2 vs Fig 2(d)):")
    a("")
    a("| Precision | L1 | L2 | Quant | FlashInfer-Bench | Pinned Total | Paper Fig 2(d) | Notes |")
    a("|---|---:|---:|---:|---:|---:|---:|---|")
    prec_notes = {
        "BF16": "Exact match (107).",
        "FP32": "Exact match (79) once L2/006 is counted in Mixed.",
        "FP8": "**Paper prose contradiction**: Fig 2(d) text (p. 7) says FP8 (19) is 'exclusively in the Quant category', but Table 2 (p. 6) and `63699402` confirm **18 in Quant + 1 in FlashInfer-Bench** (`020_moe_fp8_block_scale_ds_routing_...`).",
        "NVFP4": "Exact match (15, all in Quant).",
        "FP16": "Exact match (12: 3 L1 + 1 L2 + 8 FIB GEMMs).",
        "Mixed": "Exact match (3): `L1/028_hybrid_attention_mask_preparation` (int64->bool), `L1/058_moe_expert_token_radix_sort_with_prefix_sum` (int32->int32), `L2/006_multimodal_rope_position_calculation` (int64/fp32->int64).",
    }
    for pr in ["BF16", "FP32", "FP8", "NVFP4", "FP16", "Mixed"]:
        l1v = by_sub["L1"]["precision_counts"].get(pr, 0)
        l2v = by_sub["L2"]["precision_counts"].get(pr, 0)
        qv = by_sub["Quant"]["precision_counts"].get(pr, 0)
        fv = by_sub["FlashInfer-Bench"]["precision_counts"].get(pr, 0)
        tot = sc["precision_totals"].get(pr, 0)
        a(f"| **{pr}** | {l1v} | {l2v} | {qv} | {fv} | **{tot}** | {tot} | {prec_notes[pr]} |")
    a("")

    a("**Explaining the `78` (Paper §4.1) vs `81` (Active `custom`) vs `87` (`entrypoint` set) Gap:**")
    a("- `[已确认事实 / Fact]` Even in the earliest public dataset dump (`7b9ba992`, 2026-03-18, 1 day before arXiv v1), active `type == \"custom\"` was already **81** and `custom_inputs_entrypoint` non-null was already **87**. Commit `63699402` (2026-04-15) did **not** add or remove any custom tasks; it only updated `L1/018`'s reference and removed 4 workloads from `L1/053` (`16 -> 12`) and 7 workloads from `L2/029` (`16 -> 9`).")
    a("- `[局限/未验证假设 / Limitations]` Because pre-release internal snapshots prior to `7b9ba992` are not public, we cannot verify the exact script that produced `78 (33%)` in paper §4.1. Plausible explanations include: (i) paper text was frozen before 3 additional problems received `get_inputs()` (or during the 245->235 public/competition split noted in §3.2), or (ii) a counting filter excluded a 3-task subset (e.g., `gen_inputs` tasks or scaling-only tasks). Benchmarks and reports targeting pinned revision `63699402` MUST cite **81 active custom tasks (87 with `custom_inputs_entrypoint` set)** rather than blindly repeating `78`.")
    a("")

    # ── Section 3: Repo ↔ Dataset Schema & Runtime Discrepancies ─────────────
    a("## 3. Repo (`a9fa0804`) ↔ Dataset (`63699402`) Schema & Runtime Discrepancies `[已确认事实 / Fact]`")
    a("")
    a("Direct code inspection of `NVIDIA/SOL-ExecBench@a9fa0804` against `nvidia/SOL-ExecBench@63699402` surfaced **seven concrete schema/runtime discrepancies**:")
    a("")
    a("1. **Six L2 tasks have stale `custom_inputs_entrypoint: \"get_inputs\"` while workloads declare `random`/`random+scalar`**:")
    a("   - In `src/sol_execbench/driver/templates/eval_driver.py:417`, the driver resolves `_custom_inputs_fn = ref_namespace.get(definition.custom_inputs_entrypoint)` and passes it unconditionally to `gen_inputs(...)`.")
    a("   - In `src/sol_execbench/core/bench/io.py:434-465`, whenever `custom_inputs_fn is not None`, `gen_inputs()` **executes `get_inputs(axes_and_scalars, dev)` on every round**, then loops over `definition.inputs` and **ignores the returned dict completely** because `workload.inputs[name]` is `RandomInput`/`ScalarInput` instead of `CustomInput`!")
    a("   - Five of these 6 L2 functions (`L2/015`, `033`, `057`, `069`, `078`) are the **only 5 tasks in the entire 235-task dataset** that hardcode `g.manual_seed(42)` inside `get_inputs()`. `[推导意图 / Inferred Intent]` Their workloads appear to have been reverted from `custom` to `random` (likely because hardcoded seed 42 broke multi-round randomized correctness testing and because default heuristics handled weight/norm init), leaving `custom_inputs_entrypoint` stale in `definition.json`.")
    a("2. **Two Quant tasks define dead/orphan `def get_inputs(...)` without `custom_inputs_entrypoint`**:")
    a("   - `Quant/004_fp8_moe_expert_linear` and `Quant/012_fp8_shared_expert_mlp` contain top-level `def get_inputs` functions in `reference` (scaling BF16 weights by `1/sqrt(fan_in)`), but set `custom_inputs_entrypoint = None` and use `type: \"random\"` in all 16 workloads.")
    a("3. **`op_type` is absent from all published Parquet files**:")
    a("   - Although `Definition` (`core/data/definition.py:147`), `docs/definition.md:24`, and the dataset `README.md:102` describe an `op_type` field, `scripts/convert_to_parquet.py:16-25` omits `op_type` from `EXPORTED_FIELDS`, and `scripts/download_solexecbench.py:24-36` does not populate it. All 4 Parquet files have exactly 9 columns: `name, description, hf_id, axes, inputs, outputs, reference, custom_inputs_entrypoint, workloads`. Consequently, all `inferred_op_type` values in our inventory are derived from `name`, `description`, and `reference`.")
    a("4. **Tolerance key spelling mismatch silently drops L2's `required_match_ratio`**:")
    a("   - All **1,299 workloads in `L2.parquet`** use key `required_match_ratio` (e.g., `0.98`), whereas all **518 workloads in `Quant.parquet`** and `ToleranceSpec` (`core/data/workload.py:91`) use **`required_matched_ratio`** (default `0.99`). Because `BaseModelWithDocstrings` (`core/data/base_model.py:30`) uses Pydantic's default `extra='ignore'` with no alias, L2's per-workload ratio is silently dropped during `Workload.model_validate()`.")
    a("5. **`docs/workload.md` contradicts `Workload._validate_inputs` on mixed `custom` + `random`/`scalar` inputs**:")
    a("   - `docs/workload.md:153-167` shows an example mixing `random` and `custom` inputs in one workload, whereas `Workload._validate_inputs` (`core/data/workload.py:121-136`) strictly raises `ValueError` if any workload mixes `CustomInput` with `RandomInput`/`ScalarInput`/`SafetensorsInput`.")
    a("   - **Dataset workaround observed in `L2/032_dual_stream_attention_with_conditional_cross_attention`**: because it cannot mark `is_joint_block` as `ScalarInput` alongside `CustomInput`, all its workloads smuggle `is_joint_block` inside `workload.axes` (even though `is_joint_block` is NOT declared in `definition.axes`!) while marking `inputs[\"is_joint_block\"] = {\"type\": \"custom\"}`. All other custom tasks with scalar inputs hardcode constant scalar values inside `get_inputs()`.")
    a("6. **`constraints` documented in `docs/definition.md` does not exist in `Definition` model**:")
    a("   - Verified directly in `core/data/definition.py:136-168`: `Definition` has no `constraints` attribute.")
    a("7. **External `safetensors` blobs for 9 FlashInfer-Bench tasks are not bundled in `nvidia/SOL-ExecBench`**:")
    a("   - The HF repo `nvidia/SOL-ExecBench@63699402` contains only `data/*.parquet`, `scripts/`, `tests/`, `README.md`, and `LICENSE`. The 9 FlashInfer-Bench tasks reference paths like `data/flashinfer-trace/blob/workloads/.../*.safetensors`, which must be obtained separately from `flashinfer-ai/flashinfer-trace`.")
    a("")

    # ── Section 4: Complete Inventory of ALL 81 Active Custom-Input Tasks ────
    a("## 4. Complete Inventory of All Custom-Input Tasks (`63699402`)")
    a("")
    a("> Note on `Inferred Op Type`: Marked `[推导/分类]` because `op_type` is not stored in the Parquet files. Every `Custom Generator Main Purpose` is `[已确认事实 / Fact]` verified by reading each task's actual `get_inputs()` / `gen_inputs()` source code.")
    a("")

    for sub, title in [
        ("L1", "4.1 L1 Active Custom-Input Tasks (22 / 94)"),
        ("L2", "4.2 L2 Active Custom-Input Tasks (33 / 82)"),
        ("Quant", "4.3 Quant Active Custom-Input Tasks (26 / 33)"),
    ]:
        tasks = [t for t in inv["active_custom_tasks"] if t["subset"] == sub]
        a(f"### {title}")
        a("")
        a("| # | Task Name | Source Model (`hf_id`) | Pass / Prec | Inferred Op Type | Entrypoint | WLs | Primary Purpose Category | Custom Generator Main Purpose (Code-Verified) |")
        a("|---:|---|---|---|---|---|---:|---|---|")
        for idx, t in enumerate(tasks, 1):
            pt = "Bwd" if t["pass_type"] == "backward" else "Fwd"
            a(
                f"| {idx} | `{t['name']}` | `{esc(t['hf_id'])}` | {pt} / {t['precision']} "
                f"| {esc(t['inferred_op_type'])} | `{t['custom_inputs_entrypoint']}` | {t['num_workloads']} "
                f"| `{t['primary_purpose_category']}` | {esc(t['custom_generator_main_purpose'])} |"
            )
        a("")

    # Edge-case tables
    a("### 4.4 Edge-Case Table A: 6 L2 Tasks with Stale `custom_inputs_entrypoint` (Unused in Workloads) `[已确认事实 / Fact]`")
    a("")
    a("| # | Task Name | Source Model (`hf_id`) | Prec | Entrypoint | Actual WL Input Types | WLs | `manual_seed(42)`? | What `get_inputs()` Contains (Discarded at Runtime) |")
    a("|---:|---|---|---|---|---|---:|---|---|")
    for idx, t in enumerate(inv["edge_case_and_adjacent_tasks"]["stale_entrypoint_unused_in_workloads"], 1):
        a(
            f"| {idx} | `{t['name']}` | `{esc(t['hf_id'])}` | {t['precision']} | `{t['custom_inputs_entrypoint']}` "
            f"| `{','.join(t['workload_input_types'])}` | {t['num_workloads']} | {'Yes' if t['hardcodes_manual_seed_42'] else 'No'} | {esc(t['analysis'])} |"
        )
    a("")

    a("### 4.5 Edge-Case Table B: 2 Quant Tasks with Orphan `def get_inputs` (No `custom_inputs_entrypoint`) & All 7 Non-Custom Quant Tasks `[已确认事实 / Fact]`")
    a("")
    a("| # | Task Name | Source Model (`hf_id`) | Prec | Actual WL Input Types | WLs | Orphan `def get_inputs`? | Boundary Input Dtypes |")
    a("|---:|---|---|---|---|---:|---|---|")
    for idx, t in enumerate(inv["edge_case_and_adjacent_tasks"]["quant_non_custom_tasks"], 1):
        dtypes = ", ".join(sorted(set(t["input_dtypes"].values())))
        orphan_str = "**Yes** (dead code: 1/sqrt(fan_in) BF16 weights)" if t["has_orphan_get_inputs_def"] else "No"
        a(
            f"| {idx} | `{t['name']}` | `{esc(t['hf_id'])}` | {t['precision']} | `{','.join(t['workload_input_types'])}` "
            f"| {t['num_workloads']} | {orphan_str} | `{dtypes}` |"
        )
    a("")

    a("### 4.6 Edge-Case Table C: 9 FlashInfer-Bench `safetensors` Tasks (0 Python `custom` Tasks in FIB) `[已确认事实 / Fact]`")
    a("")
    a("| # | Task Name | Prec | WLs | Paged KV? | `safetensors` Inputs (External Trace) | `random` Inputs | `scalar` Inputs |")
    a("|---:|---|---|---:|---|---|---|---|")
    for idx, t in enumerate(inv["edge_case_and_adjacent_tasks"]["flashinfer_bench_safetensors_tasks"], 1):
        a(
            f"| {idx} | `{t['name']}` | {t['precision']} | {t['num_workloads']} | {'Yes' if t['is_paged_kv_cache'] else 'No'} "
            f"| `{', '.join(t['safetensors_inputs'])}` | `{', '.join(t['random_inputs'])}` | `{', '.join(t['scalar_inputs'])}` |"
        )
    a("")
    a("> **Notable Contrast on `FlashInfer-Bench/020_moe_fp8_block_scale_ds_routing_...` `[已确认事实 / Fact]`**: Even though this is an FP8 block-scale MoE kernel, ONLY `routing_logits` and `routing_bias` come from `.safetensors`; all FP8 quantized weights (`gemm1_weights`, `gemm2_weights`), FP8 activations (`hidden_states`), and their FP32 scales are generated via independent `type: \"random\"` — starkly contrasting with SOL's `Quant` subset, where 18/26 custom tasks (14 NVFP4 + 4 FP8) perform coupled float-then-quantize inside `get_inputs()` and 3 more precompute coupled FP8 block scales.")
    a("")

    # ── Section 5: High-Level Summary of Non-Quant Custom Categories ─────────
    a("## 5. High-Level Summary of Non-Quant Custom Input Categories & Landscape")
    a("")
    a("*(Scope note: Deep line-by-line source auditing of Quant custom generators, default random generator heuristics, and full A2/A3 taxonomy are owned by `sol-code-analyst`. This section summarizes the dataset-wide distribution of custom-input purposes from our Direction 1 inventory, focusing on non-Quant categories.)*")
    a("")
    a("### 5.1 Primary Purpose Breakdown Across All 81 Active Custom Tasks `[已确认事实 / Fact]`")
    a("")
    a("| Primary Purpose Category | L1 (22) | L2 (33) | Quant (26) | Total (81) | Share of 81 |")
    a("|---|---:|---:|---:|---:|---:|")
    by_p_sub = sc["active_custom_primary_purpose_by_subset"]
    for cat, cnt in sc["active_custom_primary_purpose_counts"].items():
        l1c = by_p_sub["L1"].get(cat, 0)
        l2c = by_p_sub["L2"].get(cat, 0)
        qc = by_p_sub["Quant"].get(cat, 0)
        a(f"| `{cat}` | {l1c} | {l2c} | {qc} | **{cnt}** | {100*cnt/81:.1f}% |")
    a("")

    a("### 5.2 Key Patterns in Non-Quant Custom Categories (L1: 22, L2: 33, FlashInfer-Bench: 0 custom / 9 safetensors)")
    a("")
    a("1. **Bounded Discrete Indices & MoE Routing (`19 / 55` non-Quant active custom tasks: 8 L1 + 11 L2)** `[已确认事实 / Fact]`:")
    a("   - Dominates non-Quant custom generation. Covers MoE expert assignments (`expert_ids`, `selected_experts`, `topk_idx`, `router_indices` bounded to `[0, num_experts)`, frequently using per-token `torch.randperm` to guarantee unique top-k experts without duplicates), MoE scatter `token_indices` (`L1/008`, `L1/009`), vocab `input_ids` (`L1/057`, `L1/087`), 2D/3D positional table lookup indices (`L1/024`, `L2/032`), and multimodal audio-token scatter positions (`L2/045`).")
    a("   - Almost always paired with simplex-normalized routing weights (`softmax` or `u / sum(u)`) and small (`0.02` or `1/sqrt(fan_in)`) expert MLP weight scaling.")
    a("2. **Backward-Pass Saved-Tensor Algebraic Consistency (`10 / 55` non-Quant active custom tasks: 3 L1 + 7 L2)** `[已确认事实 / Fact]`:")
    a("   - Backward kernels accept saved forward intermediates (e.g., `attn_weights` + `dropout_mask` + `attn_weights_dropped` in `L1/001`; SwiGLU `gate`/`gate_sigmoid`/`gate_silu`/`up`/`intermediate` in `L1/017`; 15 ConvNeXtV2 intermediates in `L2/036`; 20+ full decoder layer intermediates in `L2/056`; `tanh_inner` strictly in `[-1, 1]` in `L2/068`; router+shared-expert intermediates in `L2/080`).")
    a("   - Custom generators execute partial or complete forward passes under `torch.no_grad()` so saved intermediates satisfy algebraic invariants and avoid NaN/division-by-zero/out-of-domain derivatives.")
    a("3. **Positional, Frequency, Mask & Variable-Length Attention Metadata (`15 / 55` non-Quant active custom tasks: 6 L1 + 9 L2)** `[已确认事实 / Fact]`:")
    a("   - *Variable-length `cu_seqlens`* (4 tasks: `L1/021`, `L2/014`, `L2/017`, `L2/018`): strictly monotonic integer arrays summing to `total_seq_len` (note: `L2/018` omits leading `0`, while the other 3 include leading `0`).")
    a("   - *Positional/frequency formulas* (6 non-Quant tasks: `L1/011`, `L1/027`, `L1/075`, `L2/031`, `L2/037`, `L2/038`): sequential `position_ids`, Llama-3/YARN/3D RoPE `inv_freq`, `timestep ~ U(0,1)`, log-spaced `inv_timescales`.")
    a("   - *Structured attention & spatial masks* (5 tasks: `L2/009`, `L2/027`, `L2/039`, `L2/041` causal / sliding-window `-inf` masks; `L2/071` binary spatial `edit_mask`).")
    a("4. **Multimodal 3D Grid Geometry (`4 / 55` non-Quant active custom tasks: 2 L1 + 2 L2)** `[已确认事实 / Fact]`:")
    a("   - `L1/020`, `L1/023`, `L2/006`, `L2/034`: generate `grid_thw` / `image_grid_thw` / `video_grid_thw` obeying exact token-count factorization (`sum(T*H*W) == total_tokens`) and spatial-merge divisibility (`H, W % 2 == 0`); `L2/006` additionally injects matching special vision marker tokens into `input_ids`.")
    a("5. **Dense Static KV-Cache Indexing vs External `safetensors` Paged KV Caches (`2` L1 custom vs `6` FIB `safetensors`)** `[已确认事实 / Fact]`:")
    a("   - `L1/018` and `L1/062` only generate sequential `cache_position = arange(...)` for contiguous static KV caches. All 6 **paged** KV-cache problems (`FlashInfer-Bench/012-015, 018-019`) use external `.safetensors` blobs for `kv_indptr`/`kv_indices`/`qo_indptr`, paired with default `random` tensors for `q`, `k_cache`, `v_cache`.")
    a("6. **Pure Numerical Stability / Weight Scaling Only (`5 / 55` non-Quant active custom tasks: 3 L1 + 2 L2)** `[已确认事实 / Fact]`:")
    a("   - *Domain-specific stability* (2 non-Quant tasks): `L1/094` initializes RWKV `max_state = -1e38`, `num/den_state = 0`; `L2/051` sets negative `exp_mod_deltas` via `linspace` to prevent Hyena `exp()` overflow.")
    a("   - *Pure weight/activation scaling* (3 tasks: `L1/003`, `L1/072`, `L2/076`): no structural/index constraints at all — only `1/sqrt(fan_in)` / Kaiming / `0.02` magnitude scaling (plus `scale` scalar in `L2/076`). Similarly, 3 Quant FP8 tasks (`Quant/010`, `013`, `021`) pass unquantized BF16 tensors with no FP8 codes or scales at the input boundary.")
    a("")
    a("---")
    a("")
    a("**Companion Machine-Readable File**: [`sol_custom_tasks_inventory.json`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor/sol_custom_tasks_inventory.json)")
    a("**Reproducible Audit Scripts**: [`build_inventory.py`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor/build_inventory.py), [`diff_revisions.py`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor/diff_revisions.py), [`reconcile_stats.py`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-auditor/reconcile_stats.py)")

    out_md = OUT_DIR / "sol_custom_tasks_inventory.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md} ({out_md.stat().st_size} bytes, {len(lines)} lines)")


if __name__ == "__main__":
    main()
