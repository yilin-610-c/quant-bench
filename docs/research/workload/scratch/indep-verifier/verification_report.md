# Independent Adversarial Verification Report: `report_draft_v1.md`

**Auditor**: `indep-verifier` (independent model family, zero participation in Phase 1/2 research)  
**Target Document**: `/home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/report_draft_v1.md` (and companion artifacts in `scratch/workload-designer/{generators_proto.py, sample_workloads.jsonl, sample_workloads_meta.jsonl}`)  
**Verification Scripts & Machine Outputs**:
- [`verify_all.py`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/indep-verifier/verify_all.py) (pure-Python Parquet/Snappy parser + NumPy + R1 `scalar.so` + adversarial math tests, run CPU-only with `PYTHONDONTWRITEBYTECODE=1`)
- [`verification_results.json`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/indep-verifier/verification_results.json)

---

## Executive Audit Verdict & Scope Disclosure

`report_draft_v1.md` exhibits strong forensic depth on SOL-ExecBench `Quant.parquet`, SOL `io.py`/`workload.py`, OmniServe `02b2925a`, and R1's Llama-3-8B Layer 0 weights — the vast majority of raw counts, code line citations, and real-weight statistics match primary ground truth cleanly. **However, adversarial verification uncovered 3 `CRITICAL`, 5 `MAJOR`, and 7 `MINOR` issues** that break correctness checking on the sample JSONL schemas, introduce blind spots in the proposed Task 1 / Task 2 witnesses and guardrails, contradict SOL's `custom` interface, and overstate three `[已确认事实 / Fact]` claims.

> **Direct-Access Boundary Disclosure**:
> - **Directly re-verified from raw files/code/bytes**: `NVIDIA/SOL-ExecBench@a9fa0804` (`/tmp/quant-audit.LIOiLYhx/s`), `Quant.parquet` (`/tmp/quant-audit.LIOiLYhx/quant.parquet`, SHA-256 `aa30e9a66ac2292499eacb1cc73ad789ddc7c5f5808ddb10d9dc211e94560036`, parsed in pure Python), `mit-han-lab/omniserve@02b2925a` (`/tmp/quant-audit.LIOiLYhx/q`), R1 `.worktrees/qserve-r1` (`0d94bca`: `artifacts/qserve/{layer,o_proj,qkv_proj,down_proj}.pt`, `scalar.so`, `manifest.json`, `layers.json`, `validation/qserve/`, `docs/validation/`), local architecture docs (`docs/architecture/{evidence_audit.md, qserve_w4a8_task_design.md}`), and paper texts (`2603.19173.pdf.txt`, `2405.04532v3.pdf.txt`, `2605.04956.pdf.txt`).
> - **Not directly re-parseable in this sandbox**: `/tmp/quant-audit.LIOiLYhx/d` is a broken symlink to `/home/lyl610/year4courses/fyp_archive/fyp_old_workspace/benchmark_audit/sources/datasets/SOL-ExecBench`. Thus `L1.parquet`, `L2.parquet`, `FlashInfer-Bench.parquet`, and remote HF rev `7b9ba992` could not be independently re-parsed from Parquet bytes by `indep-verifier` (`L1/L2/FIB` corpus counts rely on `sol-auditor` scripts/outputs cross-checked against `s/` and `2603.19173.pdf.txt`).

---

## `CRITICAL` Findings (Must Fix Before Any Benchmark/Schema Use)

### [CRITICAL-1] Task 2 `sample_workloads.jsonl` `max_atol: 1.0` Allows 100%-Corrupted `ascales` & Globally Shifted `codes` to Pass
- **Where**: `report_draft_v1.md` §7.3 (`L619`), `scratch/workload-designer/sample_workloads.jsonl` lines 7–9 (`t2-pub-perf-l3-8b-m128-swiglu`, `t2-pub-perf-l2-7b-m512-nonpow2`, `t2-priv-corr-massive-token-spike`).
- **Proof from Primary Source**:
  - In `SOL-ExecBench@a9fa0804` (`src/sol_execbench/driver/templates/eval_driver.py:546-556`, `core/bench/correctness.py:139-145`), `eval_driver` loops `for _ref_out, _usr_out in zip(_ref_outputs, _user_outputs): compute_error_stats(_usr_out, _ref_out, _workload.tolerance)`, applying the **single** `Workload.tolerance` independently to **every** output tensor.
  - Task 2 has two outputs: `codes` (`int8 [M, D]`) and **`ascales` (`float16 [M]`)**.
  - `sample_workloads.jsonl` lines 7–9 set `{"max_atol": 1.0, "max_rtol": 0.01, "required_matched_ratio": 1.0, "max_error_cap": 1.0}`.
  - Under typical Task 2 distributions (`gate_std=1.0, up_std=1.0`), `amax ~ 6–40`, so `ascales ~ 0.05–0.31`. In `verify_all.py`, replacing `ascales = [0.05, 0.12, 0.25, 0.31]` with **all zeros `[0, 0, 0, 0]`** yields `max_abs_err = 0.3101 <= max_atol (1.0)` and `<= max_error_cap (1.0)` — **PASSING `compute_error_stats`** (`exceeds = False`)! Likewise, setting `ascales = [1, 1, 1, 1]` (`max_abs_err = 0.9500 <= 1.0`) or shifting **100% of `codes`** by `+1` everywhere (including outside the tie-band!) yields `max_abs_err = 1.0 <= 1.0` and **PASSES**!
- **Recommendation**:
  1. Explicitly state in §6 Q7 / §7.3 that **SOL's single-`ToleranceSpec` model cannot safely check heterogeneous multi-output `(int8 codes, fp16 ascales)` tasks**, and remove `max_atol: 1.0` from `sample_workloads.jsonl` lines 7–9 (or flag those fields as non-executable under SOL `compute_error_stats` until `qserve_t2_scale_and_tieband_v1` per-tensor checker is wired in).
  2. Enforce **per-output checking**: tight relative tolerance (`atol ~ 1e-5, rtol <= 2e-3` or `4u`-style interval) on `ascales: float16`, and tie-band-restricted `±1` check (`abs_diff == 0` outside tie-band, `<= 1` inside tie-band) on `codes: int8`.

---

### [CRITICAL-2] Task 1 `sample_workloads.jsonl` Line 1 (`max_atol: 0.01`) Contradicts `4u` Meta Policy and Fails to Catch `early_half_gain` on `qkv_proj`
- **Where**: `report_draft_v1.md` §1.1 (`L44`), §7.3 (`L624`, `L630`), `sample_workloads.jsonl` lines 1–4, `sample_workloads_meta.jsonl` lines 1–4.
- **Proof from Primary Source**:
  - `sample_workloads_meta.jsonl` line 1 specifies `"checker_policy": "qserve_r1_4u_rounding_interval_v1"`, yet `sample_workloads.jsonl` line 1 embeds `{"max_atol": 0.01, "max_rtol": 0.01, "required_matched_ratio": 1.0, "max_error_cap": null}`.
  - `verify_all.py` executed the **exact** `t1-pub-perf-l3-8b-qkv-m128-real` spec (`seed=20260101`, `post_rot_heavy_tail` `df=5.0, base_std=0.5, row_scale_log_std=0.25`, `M=128, K=4096`) against the real R1 `qkv_proj.pt` weights (`6144×4096`):
    - Across `v_proj` (`128 × 1024 = 131,072` elements), the buggy `early_half_gain` candidate (`FP16(s1) * FP16(ascale)` instead of `FP32(s1) * FP32(ascale)`) yields `max_abs_err = 0.004646` (and `0.004883` on `k_proj`), so **`0 / 786,432` elements exceed `max_atol=0.01, max_rtol=0.01`** — the buggy kernel **PASSES 100%** under SOL's `ToleranceSpec`!
    - By contrast, R1's `4u` rounding interval rejects **`130,823 / 131,072` (`99.81%`)** of `v_proj` elements under the exact same `early_half_gain` bug!
    - Furthermore, if `ascales` is smaller (e.g., `0.004`), `|y_ref_v| < 0.01` across `v_proj`, so **completely zeroing out all 1,024 `v_proj` channels** also passes `max_atol = 0.01`.
- **Recommendation**:
  1. Do not emit `max_atol: 0.01, max_rtol: 0.01` as a valid Task 1 tolerance in `sample_workloads.jsonl` / §7.3; replace with explicit R1 `qserve_r1_4u_rounding_interval_v1` (zero `atol` / calibrated `4u` interval) or clearly mark SOL `tolerance` as a placeholder bypassed by the Task 1 custom checker.

---

### [CRITICAL-3] `sample_workloads.jsonl` `custom` Entries Violate SOL's `custom_inputs_entrypoint` Contract & Contradict §6 Q7
- **Where**: `report_draft_v1.md` §6 Q7 (`L521-527`), §7.3 (`L628-630`), `sample_workloads.jsonl` lines 3, 7, 8, `sample_workloads_meta.jsonl` lines 3, 7, 8, and `generators_proto.py` lines 535–616.
- **Proof from Primary Source**:
  - In `SOL-ExecBench@a9fa0804` (`io.py:434-439`, `definition.py:149`), a `Definition` has **one** `custom_inputs_entrypoint(axes_and_scalars, device)` function, which receives **only** resolved `axes` and `ScalarInput`s — it receives **neither `workload.uuid`, `seed`, nor `workload_meta.jsonl`'s `float_distribution`**!
  - Yet `sample_workloads.jsonl` marks **both** line 7 (`t2-pub-perf-l3-8b-m128-swiglu`, meta: `swiglu_channel_outlier`, `seed=20260301`) and line 8 (`t2-pub-perf-l2-7b-m512-nonpow2`, meta: `heavy_tail_student_t`, `seed=20260302`) as `{"inputs": {"X": {"type": "custom"}}}`, and marks line 3 (`t1-pub-perf-l2-13b-down-m512-prog`, meta: `swiglu_channel_outlier`, `seed=20260103`) as all-`custom`.
  - Under unmodified SOL `eval_driver.py`, `get_inputs` **cannot** know whether to generate `swiglu_channel_outlier` vs `heavy_tail_student_t` (nor can it use `seed=20260301` vs `20260302` without violating SOL's 10-round fresh-input contract!). This directly violates the report's own Q7 rule (`L523`: *"特定离群分布的 workload，均离线按独立 seed 物化为 safetensors"*).
  - Additionally, `generators_proto.py` `get_inputs_task1_torch` (`L582-583`) only implements row-scaled Gaussian (not `swiglu_channel_outlier`), and `get_inputs_task2_torch` (`L597-616`) only implements `swiglu_channel_outlier` (not `heavy_tail_student_t`).
- **Recommendation**:
  1. Either materialize lines 3, 7, 8 as `safetensors` in SOL Layer 1 (and reserve `type: "custom"` solely for a single canonical dynamic-shape family if using unmodified SOL), OR explicitly mark `sample_workloads.jsonl` lines 3, 7, 8 as requiring the extended `quant-bench` runner that passes `(seed, float_distribution)` from `workload_meta.jsonl` into the generator.
  2. Implement the missing distribution branches (`swiglu_channel_outlier` in Task 1 PyTorch, `heavy_tail_student_t` in Task 2 Py/PyTorch) before any end-to-end execution.

---

## `MAJOR` Findings

### [MAJOR-1] Task 2 `witness_latecol_tiesafe` Passes `ReLU` Instead of `SiLU` AND `-min(h)` Instead of `max(|h|)` With 0/88,064 Diffs
- **Where**: `report_draft_v1.md` §7.2 (`L594-598`), §7.3 (`L638`), `generators_proto.py` (`L497-524`).
- **Proof & Counterexample** (verified in `verify_all.py`):
  - In `witness_latecol_tiesafe`, `gate[j]` only takes two values: `+32.0` (on `j % 5 != 0` and `j = D - 1`) and `-4.0` (on `j % 5 == 0`).
  - At `gate = +32.0`, `silu(32.0) == 32.0 == relu(32.0)` in both FP32 and FP16 (`exp(-32) = 1.27e-14 < 2^-24`).
  - At `gate = -4.0`, `up[j] = row_scale`, so `silu(-4.0) * row_scale = -0.07194 * row_scale`, which divides by `31.75 * row_scale / 127 = 0.25 * row_scale` to give **`-0.2878` → rounds to `0`**. Meanwhile `relu(-4.0) * row_scale = 0.0` → **also rounds to `0`**!
  - Consequently, a completely broken kernel that **replaces `SiLU(x)` with `ReLU(x)` (`max(0, x)`)** achieves **0 / 88,064 code diffs and 0 / 8 scale diffs** on `witness_latecol_tiesafe` — directly refuting `L597`'s claim *"同时在 j % 5 == 0 设负 gate=-4.0 检验 SiLU 负半轴抑制"*!
  - Furthermore, because all 8 rows have a negative extreme `-127` at `j = D - 1` and non-extreme entries bounded by `|k_int| <= 100`, a broken reduction **`amax = -min(h)` instead of `max(|h|)`** also produces **0 / 88,064 code diffs and 0 / 8 scale diffs**! (And `row_scale = 2**(r%4)` repeats every 4 rows; extreme only at `j = D - 1` also leaves `tid == 0` / warp-0 drop bugs untested in the witness.)
- **Recommendation**:
  1. For `j % 5 == 0` (`gate = -4.0`), raise `up[j]` from `row_scale` to e.g. `64.0 * row_scale` (`silu(-4) * 64 = -4.604`, quantized code `-18` vs `0` for `ReLU` — while checking tie-distance >= `0.15` for both FP16 and FP32!) and/or include `gate = +1.0` (`silu(1.0) = 0.731` vs `relu(1.0) = 1.0`).
  2. Alternate extreme sign across rows (even rows `-127`, odd rows `+127`) and rotate late-column positions across warps/strides (e.g., `D-1`, `D-33`, `D-768`, `1024`, `0`) so neither `-min(h)` nor `max(h)` nor warp-0-skip can pass.

---

### [MAJOR-2] Task 2 Guardrails (`scale_down` & `ensure_row_amax_floor`) Have Three Concrete Numerical Counterexamples & Missing Implementation
- **Where**: `report_draft_v1.md` §5.4.3 (`L453-456`), §7.2 (`L602-608`), `generators_proto.py` (`L476-483, L609-614`).
- **Proof & Counterexamples** (verified in `verify_all.py`):
  1. **`ensure_row_amax_floor(min_amax=1e-2)` does NOT prevent Trap B / T2 `> ±1` divergence**: Even when row `amax >= 1e-2` and `|h| <= 32768`, any individual column with `gate <= -16` and large `up` triggers FP16 subnormal precision loss or zero underflow in `activation_kernels.cu:12` (`(half)silu(gate)`) *before* multiplying by `up`. Concrete case: row `gate=[1.0, -18.0], up=[0.03, 60000.0]` has `amax_fused = 0.02193 >= 1e-2` (passes both guardrails!), yet produces **`unfused codes=[127, -104]` vs `fused codes=[127, -95]` (`max_code_diff = 9`!)**; at `gate=-21.0, up=60000.0`, `codes=[127, 0]` vs `[127, -8]` (`max_code_diff = 8`).
  2. **Large `gate` + moderate `up` passes `prod <= cap` yet overflows `fp16(gate)` to `+inf`**: Concrete case: `gate = 100000.0, up = 0.5` (`prod = 50000 > 32768`). `scale_down = sqrt(32768/50000) * 0.95 = 0.7691` produces `gate' = 76906.6, up' = 0.3845`, where `prod' = 29573.1 <= 32768` — **then `fp16(76906.6) = +inf`**, corrupting `X`!
  3. **Nonlinear `silu(g * f)` breaks `scale_down` for negative `gate` at smaller `cap` (< 18,243)**: Because `|silu(g)|` is *decreasing* for `g < -1.278`, shrinking `gate` toward zero increases `|silu(g)|` faster than `f`. Concrete case (`g = -3.0, u = 60000.0, cap = 5000.0`): `prod = 8536.7 > 5000`, `scale_down = 0.7271`, `prod_post = |silu(-2.181) * 43623| = 9653.4 > 8536.7 > 5000` (grows instead of shrinking!).
  4. **Missing implementations**: `ensure_row_amax_floor`, `sample_swiglu_gate_up`, `verify_task1_contract`, `verify_task2_contract`, and `build_fused_qkv_channel_stds` in §7.1–§7.2 exist only as pseudocode and are absent from `generators_proto.py` (including `get_inputs_task2_torch`). Note that a naive `ensure_row_amax_floor` scaling `gate, up` by `min_amax / amax` would divide by zero on zero rows or overflow negative `gate` to `-inf`.
- **Recommendation**:
  1. Bound `|gate| <= 65504`, `|up| <= 65504` *before/during* capping (or cap `gate` and `up` separately to `<= 32768` / `<= 65504`), and iterate/scale only `up` (`up *= cap / prod * 0.99`) when `prod > cap` — scaling `up` alone is **strictly linear** in `|silu(g) * u|` for ALL `g` (positive or negative) and never increases `|gate|` or `|silu(g)|`!
  2. Qualify T2 (`L454`): `±1` tie-band equivalence holds when no column pairs very negative `gate <= -15` with huge `up`; add an explicit guard or reject/exclude such pairs in `verify_task2_contract` (or flag them if Student-t `df <= 4` generates `|up| > 1000` with `g < -15`).
  3. Implement `ensure_row_amax_floor` by planting a clean positive-gate witness column (e.g., `gate[r, j0] = 1.0, up[r, j0] = min_amax / silu(1.0)`), never by multiplying tiny/zero rows.

---

### [MAJOR-3] §1.1 `[已确认事实 / Fact]` Overstates `v_proj` `FP16(s1)*FP16(ascale)` Underflow-to-Zero
- **Where**: `report_draft_v1.md` §1.1 (`L44`), echoing `qserve_real_weight_stats.md` (`L194`).
- **Proof from Primary Source** (verified in `verify_all.py`):
  - `report_draft_v1.md:44` (tagged `[已确认事实 / Fact]`) states: *"若候选核在 FP16 域提前计算 `FP16(s1) * FP16(ascale)` 而非按 `gemm_cuda.cu:622-627` 在 FP32 中相乘，整个 `v_proj` 输出切片将直接下溢归零。"*
  - Real `v_proj` `s1_scales` span `1.311e-6` to `6.378e-6` (median `2.801e-6`). Under IEEE-754 binary16 RNE, `FP16(s1) * FP16(ascale)` flushes to `0.0` only when the product is `< 2^-25 = 2.980e-8` (i.e., **100% of `v_proj` zeros out only when `ascale <= 0.00467`** or under hardware FTZ).
  - At `ascale = 0.01`, `52.64%` of `v_proj` channels become `0.0` (not "整个" / 100%).
  - On the report's **own** `t1-pub-perf-l3-8b-qkv-m128-real` workload (`ascales = 0.0211..0.1151`), **`v_proj` `early_gain_f16 == 0` is only `0.0031%`** (`3.1e-5`), NOT 100%! Rather, `v_proj` suffers **1–5 bit subnormal mantissa truncation** (`max_abs_err = 0.004646`), which passes `atol=0.01` (`CRITICAL-2`) while failing R1's `4u` check on `99.81%` of `v_proj`.
- **Recommendation**: Revise `L44` (and `qserve_real_weight_stats.md:194`) to state precisely: *"当 `ascale <= 0.0047` 或硬件开启 FTZ 时整个 `v_proj` 切片直接下溢归零；在典型 `ascale ~ 0.01–0.1` 下则会造成 52% 归零或严重次正规精度退化（`max_abs_err ≈ 0.0046`），需 R1 `4u` 区间而非 `atol=0.01` 才能检出。"*

---

### [MAJOR-4] Task 1 Witness Gaps: `s2=128` 50%-Zero Dilution, `max_atol=0.0` vs Non-Dyadic Generator, and `v1 MVP` Omissions
- **Where**: `report_draft_v1.md` §7.3 (`L634`), §8.1 (`L649-650`), `generators_proto.py` (`L219-242`), `sample_workloads.jsonl` lines 5–6.
- **Proof from Primary Source**:
  1. **`m1_u8_signbit_s2_128` (`generators_proto.py:225-238`) wastes ~50% of `s2=128` groups and misunderstands mod-256 equivalence**: When `s2=128`, `z_max = min(15, 255//128) = 1`, so `rng.randint(0, 1)` sets `z = 0` in ~50% of `s2=128` groups; when `z = 0`, `q_lo = q_hi = 0` → `W8 = 0` identically, hiding any `s2` bug! Furthermore, in modular 8-bit arithmetic (`(q * s2 + offset) & 0xFF`), signed `int8(-128)` and unsigned `uint8(128)` are congruent mod 256 for all `q`; `s2 = 128` (specifically with `z = 1`, `q ∈ {0, 1}` yielding `W8 ∈ {-128, 0}`) catches candidates that widen `s2_scales` to signed `int32` without mod-256 masking (`(q - z) * (-128) = +128` or `1 * (-128) - 128 = -256`).
  2. **`sample_workloads.jsonl` lines 5–6 (`max_atol: 0.0, max_rtol: 0.0`) vs `meta` (`qserve_r1_exact_dyadic_or_4u_v1`)**: `generators_proto.py` Method 1 draws non-dyadic `s1 = fp16(base_s1 * exp(N(0,0.3)))`, and `exact_dyadic` activation/weight witnesses (`cancel`, `midpoint`, `double_round`) are unimplemented in `generators_proto.py`. Enforcing `max_atol: 0.0` on non-dyadic witnesses triggers the exact 9/52 false-reject bug documented in R1 `qserve_tolerance_calibration.md:26`.
  3. **§8.1 `v1 MVP` drops mandatory witnesses & shapes**: §8.1 (`L650`) drops **`midpoint`/`double_round`**, **`ascales=0`**, and **`W8=-128`** from its 3 listed witnesses even though §1.2 (`L53`), §5.3 (`L422`), §7.1 (`L571`), and R1 all require them; §8.1 (`L649`) covers `M ∈ {1, 32, 128, 512, 2048}` + `M=129` (`L650`), omitting `M=31/33/127` tile-tail boundaries (`qserve_w4a8_task_design.md:54`, `evidence_audit.md` §0D); and `sample_workloads.jsonl` misses CUDA's 3rd dispatch branch `M == 128 ∧ K > 4096` (`gemm_cuda.cu:685-693`).
- **Recommendation**: Force `z = 1` (not `randint(0,1)`) on `s2=128` witness groups with both `q=0` and `q=1` present; implement exact dyadic witnesses (or use R1's `4u` interval rather than `atol=0.0`); restore `midpoint/double_round`, `ascales=0`, and `M=31/33/127` into §8.1 v1 MVP; add `M=128, K=14336` to `sample_workloads.jsonl`.

---

### [MAJOR-5] §5.2.4 Ablation Table Omits `qkv_proj` (`-6.3% / +7.4%` Error) & `K=14336` Scope; §6 Q7/Q8 Overstates Upstream SOL Compatibility
- **Where**: `report_draft_v1.md` §5.2.4 (`L396-403`), §6 Q7 (`L522-527`), §6 Q8 (`L530-532`).
- **Proof from Primary Source**:
  1. **§5.2.4 table (`L396-403`)**: Tagged `[已确认事实 / Fact]` with header `(N=1024, K=4096)`, reporting `Unit 4a / 4b` `W_deq std 相对偏差 < 0.2%`. Cross-checking `compute_qserve_stats.py:867-884` and `qserve_real_weight_stats.md:270-285` reveals: (i) `Unit 4a` on `down_proj` uses native `K=14336`, not `K=4096`; (ii) **`qkv_proj` was omitted from the table, and on `qkv_proj` `Unit 4a / 4b` actually exhibits `-6.3%` (`0.0178` vs `0.0190`) and `+7.4%` (`0.0204` vs `0.0190`) `W_deq std` error** due to 4096:1024:1024 channel heterogeneity under `N=1024` bootstrap sampling! Also calls the ablation "五路" (5-way) while displaying 4 table rows (merging `4a` and `4b`).
  2. **§6 Q7/Q8 SOL compatibility gap**: Upstream `SOL-ExecBench@a9fa0804` `eval_driver.py:578-597` ignores `workload_meta.jsonl` and **times every passing workload**, and `eval_driver.py:422` runs static `safetensors` inputs identically for all 10 correctness rounds without fresh draws. Placing `timing_eligible: false` witnesses in the same `workload.jsonl` fed to unmodified SOL `eval_driver.py` will still time them unless physically split into separate files or executed by a `quant-bench` driver wrapper.
- **Recommendation**: Add `qkv_proj`'s `-6.3% / +7.4%` deviation and `Unit 4a` native-`K` scope to §5.2.4 (or split `Unit 4a` & `4b` into separate rows); clarify in §6 Q7/Q8 that unmodified SOL requires splitting `correctness_only` vs `perf` `workload.jsonl` files (and multi-round `safetensors` or an extended driver to avoid 10× identical witness/perf checks).

---

## `MINOR` Findings

1. **`[MINOR-1]` Repository Attribution of `scripts/convert_to_parquet.py` (§2.1 `L85-87`)**: `L85` places `scripts/convert_to_parquet.py:16-25` under *"固定源码 `a9fa0804` ↔ 数据集 `63699402`"*, but `scripts/convert_to_parquet.py` does **not** exist in `NVIDIA/SOL-ExecBench@a9fa0804` (`/tmp/quant-audit.LIOiLYhx/s/scripts/` contains only `download_data.sh`, `download_solexecbench.py`, `run_dataset.py`, `run_docker.sh` — verified directly). It belongs to the HF dataset repo `nvidia/SOL-ExecBench@63699402`. Add explicit clarification `(HF dataset repo 63699402)`.
2. **`[MINOR-2]` Per-Projection vs Pooled `z_max(s2)` Claim (§5.2.1 `L372`)**: `L372` states *"三层所有 $s_2 \in [10..16]$ 的实测最大 $z$ 严格等于 $\operatorname{round\_even}(119/s_2)$"*. Direct recomputation (`verify_all.py`) shows `qkv_proj` at `s2=10` has `z_max = 11` (not `12`); `z_max(10) = 12` holds in `o_proj`, `down_proj`, and the 3-layer pooled aggregate. Reword to *"跨三层汇总（及 `o_proj`、`down_proj` 各自）"*.
3. **`[MINOR-3]` GQA `2/3:1/6:1/6` Assumption & Broadcasting Typo in §7.1 (`L553-554`, `L567`)**: `L553-554` hardcodes Llama-3-8B's GQA `4:1:1` (`2/3 : 1/6 : 1/6`) split for `synthetic_qkv_subnormal_s1`, whereas MHA models (Llama-2-7B/13B) split Q:K:V `1/3 : 1/3 : 1/3`; also `L567` passes un-unsqueezed `q_lo(z, s2), q_hi(z, s2)` alongside `s2[..., None]`. Add `q_ratio` parameter and `[..., None]` on `q_lo/q_hi`.
4. **`[MINOR-4]` Continuous vs Discrete Uniform `mean(|A|)` Mixing in §5.4.2 (`L440-445`)**: The theoretical column mixes continuous `Uniform(-127, 127)` `mean(|A|) = 63.50` with discrete `Uniform{-127..127}` `RMS = 73.61` and `frac({-1,0,+1}) = 3/255 = 1.18%` (exact discrete `Uniform{-127..127}` has `mean(|A|) = 127*128/255 = 63.75`). Align both to discrete `{-127..127}`.
5. **`[MINOR-5]` Undefined `b, w, u, v` Symbols in §5.1 (`L350`) & Partial Line Range in §1.1 (`L40`)**: `L350` writes `meta(n) = 32b + 4w + 2u + v` without defining `n = 32b + 16u + 8v + w` (defined in `qserve_w4a8_task_design.md:46`, not in `report_draft_v1.md`); `L40` cites `gemm_cuda.cu:303-307` (lane 0 only), whereas all 4 lanes span `303-330`.
6. **`[MINOR-6]` `Method 2` Non-Zero-Mean Weight Corner Case & Unimplemented §7 Pseudocode Helpers**: In §7.1 `L565-568` (`generators_proto.py:285-294`), if `Method 2` is ever adapted to biased/non-zero-mean groups (`w_min > 0` or `w_max < 0`), `z = clip(round(-w_min/s2), 0, 15)` clamps to `0` and clips codes at `15`. Also note §7.1–§7.2 pseudocode names 5 helpers not yet present in `generators_proto.py` (`build_fused_qkv_channel_stds`, `sample_swiglu_gate_up`, `ensure_row_amax_floor`, `verify_task1_contract`, `verify_task2_contract`).
7. **`[MINOR-7]` `2605.04956` Citation Version vs Local File**: `b1_b3_c_design_draft.md:20` and `evidence_audit.md` cite `2605.04956v2`, verified in `/tmp/quant-audit.LIOiLYhx/2605.04956.pdf.txt` (contains `arXiv:2605.04956v2` & §3.2.2 `N(0,1)` + `0.1%, ×50` outlier mode), whereas `report_draft_v1.md:434` writes `arXiv:2605.04956` without `v2` (trivial, fine, noting verified match).

---

## `VERIFIED_PASS` Items (Directly Confirmed Against Primary Sources)

1. **`Quant.parquet` Direct Binary Parse (`verify_all.py`, SHA-256 `aa30e9a6...`)**:
   - **33 tasks** (18 FP8, 15 NVFP4), **518 workloads** (32×16 + `023`×6), **26 active custom** (`ep="get_inputs"`), **7 non-custom** (`5 random, 2 random+scalar`), **28 AST `def get_inputs`** (+2 orphan dead definitions `004`, `012`), **0 `safetensors`**, **11 unique `hf_id`**, **9 columns (`op_type` omitted)**.
   - **100% float-then-quantize** on all 21 boundary-quantized tasks (`5 Q-A + 13 Q-B + 3 Q-C`), 0 direct quantized, 0 real weights, 0 non-Gaussian/outlier distributions, 100% shape-only workload variation with identical `atol=0.005, rtol=0.02, matched_ratio=0.99` (including `int64` `topk_idx`/`topk_indices`/`selected_experts` outputs in `011, 027, 033`).
   - All specific Quant anomalies verified in decoded `Quant.parquet` AST/specs: `003/008/017` code snippets, `004` `routing_weight [num_tokens, 1]`, `009` 0-D `weight_global_scale`, `010/013/021` redundant `randn` (`021` docstring vs code), `014` deterministic `arange`, `019/028/030` `randn` `cos/sin`, `023` `A_log` + `float('inf')`, `026` desc `2688/2816` vs `1920`, `030` all-zero `attention_mask`, `BlockWiseScaler` `1e-12` floor, `BlockWiseScalerNVFP4` unused `E4M3FN_MIN_POS = 2^-9`.
2. **SOL-ExecBench Repo `a9fa0804` & Paper `2603.19173v1`**:
   - Verified `io.py` (`_rand_tensor` FP8 `[-2, 2]`, FP4 `_cast_to_fp4x2` shape-halving bug, `float64` `ValueError`, `int16/32/64` `[-1024, 1024)`, all 9 heuristics in `_generate_heuristic_tensor`, `is_sampling_operation`, `ShiftingMemoryPoolAllocator` `256B` shifts), `workload.py` (`ToleranceSpec.required_matched_ratio`, `Workload._validate_inputs` no-mix check), `base_model.py` (`extra='ignore'` default), `definition.py` (no `constraints`), `eval_driver.py` (`set_seed` once at `L374`, 10-round loop at `L422`, round-9 timing reuse at `L589-633`).
   - Verified paper `2603.19173.pdf.txt`: `235` tasks (`94/82/33/26` Table 2), `124` source models (`p.1, p.5`), `78 (33%)` + paged KV example (`§4.1 p.7`), `189/46` fwd/bwd (`Fig 2(a)`), `BF16=107, FP32=79, FP8=19, NVFP4=15, FP16=12, Mixed=3` + `"exclusively in the Quant category"` (`p.7`), `3,955` (`1,479/1,298/518/660` in `§5.4 Fig 10(a) p.16`), `0` occurrences of `"heuristic"`.
3. **OmniServe `02b2925a` & QServe Paper `2405.04532v3` & R1 `0d94bca`**:
   - Verified `SiluAndMulQuant.forward_wo_act_sum` (`activation.py:66-77`) runs 2 unfused kernels (`activation_kernels.cu:10-30`, `fused_kernels.cu:58-87`, `utils.cuh:79-84`, `setup.py:33` `--use_fast_math`) contradicting paper `§5.1` (`2405.04532v3.pdf.txt` L441-445).
   - Verified `w4a8_linear.py:142-283`, `gemm_cuda.cu:139, 278-331, 605-707`, `llama_w4a8_unpad.py:66-112, 581-677`, `checkpoint_converter.py:78-120`, and paper `§5.2.3` (`"never exceeds the INT8 range"`).
   - Independently verified all 20 `manifest.json` SHA-256 hashes, `scalar.so` decode vs `.pt["weight"]` (0 diffs), and key real-weight stats (`o_proj`, `qkv_proj`, `Q/K/V`, `down_proj`): `v_proj` 1,024/1,024 (100%) subnormals, `k_proj` 469/1,024 (45.80%), `qkv_proj` `q*s2 > 127` in `94.22%` groups (`|W8|_max=121`, `q*s2_max=225`), `down_proj` K-group `s2` ramp `4.58 -> 12.70` (`Spearman = +0.99990`), `r(log s1, mean_g(s2)) = -0.9884` (`down_proj`) / `-0.9323` (`o_proj`) / `-0.0547` (`qkv_proj`), Q-vs-K head-pos `log s1` `r = -0.4292`, `0` wrap/u8-signbit/`W8=-128` groups across all 786,432 groups.
   - Verified `generators_proto.py`'s PyTorch `get_inputs_task1_torch` packing permutation in NumPy against `scalar.so` with 0 byte/code/W8 differences.
4. **Prompt Completeness & Epistemic Hygiene (Overall)**:
   - All required Tasks A1/A2/A3, B1/B2/B3, C (Q1–Q8), and the 8-part Section 七 structure are present and substantively addressed. Cross-layer/cross-model generalizations from Layer 0 are properly tagged `[未验证假设 / Unverified Hypothesis]`, and SOL design strengths vs flaws are balanced.
5. **Workspace Cleanliness Check (Read-Only)**:
   - `git -C /home/lyl610/year4courses/fyp/kernel-agent-bench status --short` → `?? docs/architecture/`, `?? docs/design/fp8_quant_task_card_draft.md`, `?? experiments/` (zero modified tracked files; all untracked timestamps are Nov 20 / Dec 5 / Dec 11 09:48–09:51, pre-dating the swarm's 12:12 start).
   - `git -C /home/lyl610/year4courses/fyp/.worktrees/qserve-r1 status --short` → completely clean (empty output).
   - `qserve-r2` untouched (not accessed or inspected).
