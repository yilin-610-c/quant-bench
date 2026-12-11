# SOL-ExecBench Quant Category Exhaustive Source-Code Audit (Task A2 — Quant Deep Dive)

**Scope & Pinned Provenance** `[已确认事实 / Fact]`
- **Pinned SOL-ExecBench Repository**: `NVIDIA/SOL-ExecBench` at commit `a9fa0804c793d438e70850c33fe34426e66d53dd` (local clone `/tmp/quant-audit.LIOiLYhx/s`).
- **Pinned SOL-ExecBench Dataset**: `nvidia/SOL-ExecBench` at revision `63699402f003496acc3af4eb534a5304a8ac1ea9`, subset `data/Quant.parquet` (local symlink `/tmp/quant-audit.LIOiLYhx/d/data/Quant.parquet`, SHA-256 `aa30e9a66ac2292499eacb1cc73ad789ddc7c5f5808ddb10d9dc211e94560036`, byte-identical to `/tmp/quant-audit.LIOiLYhx/quant.parquet`).
- **Audit Method**: Direct AST extraction and full source-code reading of `get_inputs()`, `run()`, and embedded helper classes (`ScalingType`, `BlockwiseScaler`, `BlockWiseScalerNVFP4`, `CuBLASRefBlockwiseGemm`) for **all 33 rows** (`001`–`033`) and **all 518 workloads** in `Quant.parquet`. Structured machine-readable counterpart: [`sol_quant_code_index.json`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-code-analyst/sol_quant_code_index.json).

---

## 1. Executive Summary & High-Level Statistics

`[已确认事实 / Fact]` Across all **33 tasks** (518 workloads total: 32 tasks × 16 workloads + 1 task `023_fp8_mamba2_ssm_discretization` × 6 workloads) in `data/Quant.parquet`:

| Metric | Count | Exact Task IDs / Details |
|---|---:|---|
| Total Quant tasks | **33** | `001`–`033` (18 FP8, 15 NVFP4) |
| Active `custom_inputs_entrypoint = "get_inputs"` | **26** | All 26 have every input marked `{"type": "custom"}` across all workloads |
| Non-custom (`custom_inputs_entrypoint = null`) | **7** | 5 all-`random` (`001, 004, 007, 012, 031`); 2 `random + scalar` (`002, 016`) |
| **Orphaned dead `get_inputs()` defined in `reference` despite `entrypoint = null`** | **2** | `004_fp8_moe_expert_linear` (L244–260), `012_fp8_shared_expert_mlp` (L244–260) |
| Direct quantized generation (sampling raw codes + scales independently) | **0 / 33** | **100% of pre-quantized inputs use float-then-quantize** |
| Real model weights / real runtime traces / `safetensors` inputs | **0 / 33** | Zero file IO or external data loading in any Quant task |
| Non-Gaussian / heavy-tailed / outlier-injected continuous distributions | **0 / 33** | All continuous activations/weights use `torch.randn` (Gaussian) only |
| Tasks where workloads vary distribution, scalar values, or tolerance | **0 / 33** | **100% of workloads vary ONLY symbolic `axes` (shapes)**; all 518 workloads share identical tolerance `{"max_atol": 0.005, "max_rtol": 0.02, "required_matched_ratio": 0.99}` (no `max_error_cap`) |

### Five Emergent Quantization-Boundary Patterns

`[已确认事实 / Fact]` Reading all 33 reference implementations directly reveals **five distinct input-generation boundary patterns** (the category label `FP8` / `NVFP4` alone does **not** determine whether inputs arrive pre-quantized or unquantized):

| Pattern | Count (FP8 / NVFP4) | Description | Tasks |
|---|---:|---|---|
| **Q-A**: Pre-quantized Act + Pre-quantized Weight + Coupled Scales | **5** (4 / 1) | `get_inputs()` generates synthetic FP32/BF16 activations & weights and quantizes **both** before returning codes + scales | `003`, `005`, `015`, `022`, `026` |
| **Q-B**: Unquantized Act + Pre-quantized NVFP4 Weight Triplet | **13** (0 / 13) | `get_inputs()` leaves activation in BF16/FP32 and quantizes **only weights** via `BlockWiseScalerNVFP4.quantize()`; `run()` dynamically quantizes activations | `008`, `009`, `018`, `019`, `020`, `024`, `025`, `027`, `028`, `029`, `030`, `032`, `033` |
| **Q-C**: Unquantized BF16 Tensors + Pre-computed Coupled FP32 Scales | **3** (3 / 0) | `get_inputs()` returns **unquantized** BF16 tensors alongside coupled FP32 `BlockwiseScaler.compute_scales()` outputs; `run()` divides by those scales and casts to FP8 | `006`, `011`, `017` |
| **Q-D**: Custom Unquantized Inputs (Structural/Domain OR Redundant) | **5** (5 / 0) | No quantized codes or scales cross the interface; quantization occurs entirely inside `run()`. 2 have genuine structural/domain needs (`014` `position_ids`, `023` Mamba2 `A_log` & `inf` scalar); **3 are redundant** (`010`, `013`, `021`) | `010`, `013`, `014`, `021`, `023` |
| **Q-E**: Default `random` / `random + scalar` (`entrypoint = null`) | **7** (6 / 1) | All inputs are BF16 (plus optional `rms_norm_eps` scalar); quantization occurs entirely inside `run()`; `io.py` heuristics supply `1/sqrt(fan_in)` weights, ones norm weights, and causal mask (`031`) | `001`, `002`, `004`, `007`, `012`, `016`, `031` |

### Weight Scaling Inconsistency Across Custom Quant Tasks

`[已确认事实 / Fact]` Even within the 26 custom Quant tasks, weight initialization scaling is **not standardized**:
- **Shape-dependent (`1/sqrt(fan_in)` or Xavier normal)**: **6 tasks** — `003` (`hidden_size**-0.5`), `009` (`sqrt(2/(N+K))`), `017` (`fan_in**-0.5`), `018` (`1/sqrt(proj_dim)`), `019` (`1/sqrt(fan_in)`), `030` (`fan_in**-0.5`).
- **Fixed constant `* 0.02`**: **5 tasks** — `024`, `028`, `029`, `032`, `033`.
- **Unscaled `N(0, 1)`**: **14 tasks** — `005`, `006`, `008`, `010`, `011`, `013`, `015`, `020`, `021`, `022`, `023`, `025`, `026`, `027`. Notably, `010`, `013`, and `021` **degrade** weight scaling compared to SOL's default random generator, because using custom `get_inputs()` bypasses `io.py:_is_weight_matrix`'s automatic `1/sqrt(fan_in)` scaling!
- **No weights**: **1 task** — `014_fp8_yarn_rope_embedding`.
- Contrast with the **7 default-random Quant tasks**: **6 / 6** weight-bearing tasks (`001, 002, 004, 007, 012, 016`) automatically receive `1/sqrt(fan_in)` scaling via `io.py:_is_weight_matrix`.

`[推导意图 / Inferred Intent]` Because SOL-ExecBench uses an LLM agent to extract subgraphs and synthesize per-problem drivers (SOL paper §3.2, `2603.19173` L294–306), each task's `get_inputs()` reflects per-generation LLM choices rather than a single unified quantization input specification.

---

## 2. Shared Quantization Helper Classes Embedded in `Quant.parquet`

`[已确认事实 / Fact]` AST hashing across all 33 `reference` strings confirms that every Quant task embeds one of **three** exact helper bundles:

### 2.1 FP8 Standard Bundle (17 tasks: `001`–`007`, `010`–`017`, `021`, `022`; plus stripped-docstring equivalent in `023`)
- **`BlockwiseScaler`** (`E4M3_MAX = 448.0`):
  - Supports `TensorWise`, `RowWise`, `BlockWise1x16`, `BlockWise1x32`, `BlockWise1x128`, `BlockWise128x128`. In practice across all 18 FP8 tasks, activations use `BlockWise1x128` (`[M, K//128]`) and weights use `BlockWise128x128` (`[N//128, K//128]` or `[K//128, N//128]`).
  - **Scale formula** (`compute_scales`): `block_max = |x_blocked|.amax(dim=3).amax(dim=1)`; `scales = clamp(block_max / 448.0, min=1e-12)` (FP32 **decode/inverse** scales; strictly positive; **no zero-point**).
  - **Quantization** (`apply_scaling(..., inverse=False, clamp_to_fp8_range=True)`): `clamp(x / scales, -448.0, 448.0).to(torch.float8_e4m3fn)`.
  - **Reference GEMM** (`CuBLASRefBlockwiseGemm.scaled_mm`): Dequantizes both operands to FP32 (`mat_a.float() * scale_a`, `mat_b.float() * scale_b`), computes `a_f32 @ b_f32.T` in FP32, adds optional bias, casts to `output_dtype` (`bfloat16`).
- **Layout inconsistency** `[已确认事实 / Fact]`: Some tasks (`003`, `005`, `022`) transpose weight scales from `[K//128, N//128]` to cuBLAS `[N//128, K//128]` **inside `get_inputs()`**, whereas others (`006`, `011`, `015`, `017`) pass `[K//128, N//128]` across the interface and transpose inside `run()`.

### 2.2 NVFP4 Standard Bundle (all 15 NVFP4 tasks: `008`, `009`, `018`–`020`, `024`–`033`, byte-identical AST hash `ab602bf7`)
- **`BlockWiseScalerNVFP4`** (`sf_vec_size = 16`, `E2M1FN_MAX = 6.0`, `FLOAT8_E4M3_MAX = 448.0`, source comment: `"matches nvfp4_tekit.py logic"`):
  - **Two-level coupled scaling** (`_create_scale_factors` + `quantize`):
    1. `global_amax = max(|tensor|)` (FP32 across entire 3D tensor `(b, rows, cols)`).
    2. `global_encode_scale = clamp((448.0 * 6.0) / global_amax, max=finfo(fp32).max)` (fallback `1.0` if `0.0`); `global_decode_scale = 1.0 / global_encode_scale` (`= global_amax / 2688.0`).
    3. Per-16-element block `decode_scale = clamp((block_max / 6.0) * global_encode_scale, -448.0, 448.0).to(torch.float8_e4m3fn)`. Because `block_max <= global_amax`, the scaled FP8 block scale always lies in `[0, 448.0]`, maximizing FP8 E4M3FN dynamic range utilization regardless of whether the source float tensor was scaled by `1.0`, `0.02`, or `1/sqrt(fan_in)`.
    4. **Quantization-aware encode scale**: `encode_scale = clamp(1.0 / (decode_scale.float() * global_decode_scale), max=finfo(fp32).max)` — uses the **FP8-rounded** `decode_scale` so rounding error in the FP8 scale is compensated when quantizing E2M1 codes.
    5. `clipped_x = clamp(x_fp32 * encode_scale, -6.0, 6.0)` -> `_cast_to_fp4x2`: exact IEEE round-to-nearest-even (RNE) mapping onto `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`, packed 2 values/byte (even col in low nibble `[3:0]`, odd col in high nibble `[7:4]`), returned as `torch.float4_e2m1fn_x2` of shape `(b, rows, cols//2)`.
  - **Zero-block NaN bug** `[已确认事实 / Fact]` / `[局限/未验证假设 / Unverified Hypothesis]`: `BlockWiseScalerNVFP4.__init__` defines `self.E4M3FN_MIN_POS = 2 ** (-9)` with comment `# for clamping to nonzero values`, **but never uses it**. If any 16-element block is all-zero, `decode_scale == 0.0`, causing `1.0 / 0.0 = inf -> clamp(finfo.max)` and `0.0 * finfo.max` (or `0/0` if `global_amax == 0`) to produce numerical corruption (`0.0 * finfo.max = 0.0`, though any subnormal nonzero value in a block whose scale underflows to 0.0 saturates to `±6.0`).
  - **Reference GEMM** (`CuBLASRefBlockwiseGemm`): Requires `M % 128 == 0`, `N % 128 == 0`, `K % 16 == 0`, tiles FP8 scales via `convert_to_blocked_format_for_pytorch_scaled_mm()` into `(rows//128, cols//4, 32, 16)` layout, calls `torch._scaled_mm(mat_a, mat_b.T, scale_a_blocked, scale_b_blocked)`, and multiplies by `global_decode_a * global_decode_b`.

---

## 3. Exhaustive Task-by-Task Source-Code Audit (All 33 Quant Tasks)

`[已确认事实 / Fact]` Every row below was verified directly from `Quant.parquet`'s `inputs`, `outputs`, `axes`, `workloads`, `custom_inputs_entrypoint`, and `reference` columns. In **all 33 tasks**, multiple workloads vary **only** axis dimensions (`workloads_vary_only_axes = true`), never distribution parameters or tolerance (`atol=0.005, rtol=0.02, ratio=0.99`).

### Group Q-A: Pre-Quantized Activations & Weights with Coupled Scales (5 tasks)

1. **`003_fp8_mlp_gate_up_projection`** (`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, FP8, `ep=get_inputs` L244–299, 16 wls: `M ∈ [384..8704]`)
   - **Inputs generated**: `x` (`[M, 3584]` FP8), `scale_x` (`[M, 28]` FP32), `gate_proj_weight`/`up_proj_weight` (`[18944, 3584]` FP8), `scale_gate`/`scale_up` (`[148, 28]` FP32).
   - **Mode & Coupling**: Float-then-quantize (`BlockwiseScaler`). Tight coupling between FP8 codes and FP32 blockwise decode scales; weight scales pre-transposed to cuBLAS `(N//128, K//128)`. No zero-points.
   - **Distribution & Scaling**: `x_fp32 ~ N(0, 1)`; `gate/up_weight_fp32 ~ N(0, 1/3584)` (`* (hidden_size ** -0.5)`). Scales clamped `min=1e-12`; scaled floats clamped `[-448, 448]`.
   - **Source basis**: Algorithm requirement + explicit comment `"scale weights by 1/sqrt(fan_in) to keep output magnitudes reasonable"`.

2. **`005_fp8_moe_router_projection`** (`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, FP8, `ep=get_inputs` L243–302, 16 wls: `M ∈ [256..8192]`)
   - **Inputs generated**: `hidden_states` (`[M, 3584]` FP8), `gate_weight` (`[128, 3584]` FP8, rows `64..127` zero-padded), `scale_hidden` (`[M, 28]` FP32), `scale_weight` (`[1, 28]` FP32).
   - **Mode & Coupling**: Float-then-quantize (BF16 -> FP32 -> zero-pad rows `[64:128]` -> `BlockwiseScaler`). Tight code/scale coupling + zero-padding invariant on unused expert rows.
   - **Distribution & Scaling**: `hidden_states_bf16 ~ N(0, 1)`, `gate_weight_bf16[0:64] ~ N(0, 1)` (**no `1/sqrt(fan_in)` scaling**), rows `[64:128] = 0.0`.
   - **Source basis**: Algorithm requirement (`BlockWise128x128` requires `N % 128 == 0`, so 64 experts padded to 128 and sliced `[:, :64]` in `run()`).

3. **`015_fp8_mla_attention_output_projection`** (`deepseek-ai/DeepSeek-V3`, FP8, `ep=get_inputs` L243–294, 16 wls: `(B, L)` pairs)
   - **Inputs generated**: `hidden_states` (`[B, L, 16384]` FP8), `weight` (`[7168, 16384]` FP8), `scale_x` (`[B, L, 128]` FP32), `scale_w` (`[128, 56]` FP32, `[K//128, N//128]` transposed in `run()`).
   - **Mode & Coupling**: Float-then-quantize (BF16 -> FP32 -> `BlockwiseScaler` -> FP8 + scales).
   - **Distribution & Scaling**: Unscaled `N(0, 1)` BF16 for both `hidden_states` and `weight` (**no fan-in scaling**).
   - **Source basis**: Algorithm requirement (coupled FP8 inputs/scales).

4. **`022_fp8_mamba2_out_projection`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`, FP8, `ep=get_inputs` L243–289, 16 wls: `M ∈ [128..7680]`)
   - **Inputs generated**: `x` (`[M, 2688]` FP8), `w` (`[2688, 2688]` FP8), `scale_x` (`[M, 21]` FP32), `scale_w` (`[21, 21]` FP32, pre-transposed).
   - **Mode & Coupling**: Float-then-quantize (BF16 -> FP32 -> `BlockwiseScaler`).
   - **Distribution & Scaling**: Unscaled `N(0, 1)` BF16 for both `x` and `w` (**no fan-in scaling**).
   - **Source basis**: Algorithm requirement (coupled FP8 inputs/scales).

5. **`026_nvfp4_mamba2_out_projection`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, NVFP4, `ep=get_inputs` L335–359, 16 wls: `M ∈ [128..8192]`)
   - **Inputs generated**: `hidden_states` (`[1, M, 960]` `float4_e2m1fn_x2`), `hidden_states_scale` (`[1, M, 120]` FP8), `global_decode_scale_input` (FP32 scalar), `weight` (`[1, 1920, 960]` `float4_e2m1fn_x2`), `weight_scale` (`[1, 1920, 120]` FP8), `global_decode_scale_weight` (FP32 scalar).
   - **Mode & Coupling**: Float-then-quantize via `BlockWiseScalerNVFP4.quantize()` on **both** activation and weight (**the only NVFP4 task with pre-quantized activations**).
   - **Distribution & Scaling**: Unscaled `N(0, 1)` FP32 for both activation and weight (**no fan-in scaling**).
   - **Code anomaly** `[已确认事实 / Fact]`: Description states `"intermediate_size (2688) to hidden_size (2688)... padded to 2816"`, yet `axes` and `get_inputs()` actually hardcode `hidden_size = intermediate_size = 1920`.
   - **Source basis**: Algorithm requirement (NVFP4 coupled triplets).

---

### Group Q-B: Unquantized Activations + Pre-Quantized NVFP4 Weight Triplets (13 tasks)

All 13 tasks below use `BlockWiseScalerNVFP4.quantize()` (float-then-quantize, 1×16 FP8 E4M3FN block scales + FP32 global decode scale, E2M1×2 packed nibbles, no zero-points) on weights inside `get_inputs()`, while activations cross the boundary in BF16 or FP32 and are dynamically quantized inside `run()`.

6. **`008_nvfp4_multimodal_embedding_projection`** (`cybermotaz/Qwen3-VL-32B-Instruct-NVFP4`, NVFP4, `ep=get_inputs` L336–378, 16 wls: `(batch_size, seq_len, num_vision_tokens)`)
   - **Inputs**: `text_input_ids` (`[B, S]` int64), `text_embedding_weight` (`[151936, 8192]` BF16), `vision_features` (`[B, V, 3584]` FP32), `vision_proj_weight_fp4` (`[1, 8192, 1792]` FP4x2), `vision_proj_weight_scale` (`[1, 8192, 224]` FP8), `vision_proj_weight_global_scale` (FP32 scalar), `vision_proj_bias` (`[8192]` BF16), `vision_token_mask` (`[B, S]` bool).
   - **Coupling & Distribution**: NVFP4 weight triplet from **unscaled** FP32 `N(0, 1)` + **structural constraints**: `text_input_ids ~ UniformInt[0, 151936)` (valid vocab lookup) and `vision_token_mask` sets exactly `min(num_vision_tokens, seq_len)` `True` positions per batch via `torch.randperm(seq_len)`. `vision_features`, `text_embedding_weight`, `vision_proj_bias ~ N(0, 1)`.
   - **Source basis**: Algorithm requirement (NVFP4 + embedding index bounds + multimodal scatter mask cardinality).

7. **`009_nvfp4_vision_temporal_patch_merge_with_projection`** (`cybermotaz/Qwen3-VL-32B-Instruct-NVFP4`, NVFP4, `ep=get_inputs` L336–366, 16 wls: `(B, merged_seq_len)`)
   - **Inputs**: `x` (`[B, 2*merged_seq_len, 1792]` BF16), `weight_fp4` (`[1, 3584, 1792]` FP4x2), `weight_scale` (`[1, 3584, 224]` FP8), `weight_global_scale` (**0-D FP32 tensor** `shape: []`, unlike scalar `.item()` in other NVFP4 tasks), `bias` (`[3584]` BF16).
   - **Distribution & Scaling**: `x ~ BF16 N(0, 1)`; `weight_fp32 ~ FP32 N(0, 1) * math.sqrt(2.0 / (3584 + 3584))` (**Xavier/Glorot normal**, shape-dependent); `bias = zeros`.
   - **Source basis**: Algorithm requirement (NVFP4 triplet) + Xavier normal init.

8. **`018_nvfp4_attention_output_projection_with_residual`** (`mratsim/Nova-70B-NVFP4`, NVFP4, `ep=get_inputs` L336–374, 16 wls: `(B, S)`)
   - **Inputs**: `attn_output`, `residual` (`[B, S, 8192]` BF16), `weight_fp4` (`[1, 8192, 4096]` FP4x2), `weight_scale` (`[1, 8192, 512]` FP8), `weight_global_decode` (FP32 scalar).
   - **Distribution & Scaling**: `attn_output, residual ~ BF16 N(0, 1)`; `weight_fp32 ~ FP32 N(0, 1/8192)` (`* 1/sqrt(proj_dim)` — shape-dependent).
   - **Source basis**: Algorithm requirement + fan-in scaling.

9. **`019_nvfp4_grouped_query_attention`** (`mratsim/Nova-70B-NVFP4`, NVFP4, `ep=get_inputs` L336–392, 16 wls: `(B, S)`)
   - **Inputs**: `hidden_states` (`[B, S, 8192]` BF16), `cos`/`sin` (`[B, S, 128]` BF16), plus **4 NVFP4 weight triplets** (`q`, `k`, `v`, `o` in 2D squeezed shape `[N, K/2]`, `[N, K/16]`, scalar global scale).
   - **Distribution & Scaling**: Q/K/V weights scaled by `1/sqrt(8192)`, O weight scaled by `1/sqrt(8192)` (shape-dependent). **Defect** `[已确认事实 / Fact]`: `cos` and `sin` are generated as raw `torch.randn(..., dtype=bfloat16)` — neither bounded to `[-1, 1]` nor satisfying `cos^2 + sin^2 = 1`! (Even worse than `io.py:_is_rope_cos_sin` which at least bounds to `[-1, 1]`.)
   - **Source basis**: Algorithm requirement (4 NVFP4 triplets) + fan-in scaling.

10. **`020_nvfp4_linear_layer`** (`mratsim/Nova-70B-NVFP4`, NVFP4, `ep=get_inputs` L335–363, 16 wls: `(B, S)`)
    - **Inputs**: `x` (`[B, S, 8192]` BF16), `weight_fp4` (`[8192, 4096]` FP4x2), `weight_scales` (`[8192, 512]` FP8), `weight_global_decode_scale` (FP32 scalar).
    - **Distribution & Scaling**: `x ~ BF16 N(0, 1)`; `weight_fp32 ~ FP32 N(0, 1)` (**no fan-in scaling**).
    - **Source basis**: Algorithm requirement (NVFP4 triplet).

11. **`024_nvfp4_attention_output_projection`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, NVFP4, `ep=get_inputs` L335–365, 16 wls: `(B, L)`)
    - **Inputs**: `hidden_states` (`[M, 4096]` FP32), `weight_fp4` (`[2816, 2048]` FP4x2, `hidden_size` padded `2688->2816`), `weight_scale_fp8` (`[2816, 256]` FP8), `weight_global_decode_scale` (FP32 scalar).
    - **Distribution & Scaling**: `hidden_states ~ FP32 N(0, 1)`; `weight_fp32 ~ FP32 N(0, 0.02^2)` (fixed `* 0.02`, not shape-dependent).
    - **Source basis**: Algorithm requirement + transformer `std=0.02` init convention.

12. **`025_nvfp4_attention_qkv_projection`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, NVFP4, `ep=get_inputs` L335–380, 16 wls: `(B, S)`)
    - **Inputs**: `hidden_states` (`[B, S, 2688]` FP32) + **3 NVFP4 weight triplets** (`q` `4096×2688`, `k`/`v` `256×2688`).
    - **Distribution & Scaling**: `hidden_states` and all 3 weights ~ **unscaled** FP32 `N(0, 1)` (outputs cast to FP16 in `run()`).
    - **Source basis**: Algorithm requirement (NVFP4 triplets).

13. **`027_nvfp4_moe_router_projection`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, NVFP4, `ep=get_inputs` L335–381, 16 wls: `num_tokens ∈ [384..3968]`)
    - **Inputs**: `hidden_states` (`[T, 2688]` FP32), `weight_fp4` (`[128, 1344]` FP4x2), `weight_scale` (`[128, 168]` FP8), `weight_global_scale` (FP32 scalar), `e_score_correction_bias` (`[128]` FP32).
    - **Distribution & Scaling**: `hidden_states` & `weight_fp32` ~ **unscaled** FP32 `N(0, 1)`; `e_score_correction_bias = zeros(128)` (contrast with `011` where it is `randn * 0.1`).
    - **Source basis**: Algorithm requirement (NVFP4 triplet) + deterministic zero bias.

14. **`028_nvfp4_attention_qkv_projection_with_rope`** (`nvidia/Qwen3-8B-NVFP4`, NVFP4, `ep=get_inputs` L335–397, 16 wls: `(B, S)`)
    - **Inputs**: `hidden_states` (`[B, S, 4096]` BF16), `cos`/`sin` (`[B, S, 128]` BF16), **3 NVFP4 weight triplets** (`q` `4096×4096`, `k`/`v` `1024×4096`), `q_norm_weight`/`k_norm_weight` (`[128]` BF16), `rms_norm_eps` (FP32 scalar `1e-6`).
    - **Distribution & Scaling**: `hidden_states`, `cos`, `sin` ~ raw BF16 `N(0, 1)` (again non-trig `cos`/`sin`!); weights `randn * 0.02`; norm weights `ones`.
    - **Source basis**: Algorithm requirement (NVFP4 triplets + scalar bundled due to Workload all-custom rule) + `std=0.02`.

15. **`029_nvfp4_fused_mlp_silu_gating`** (`nvidia/Qwen3-8B-NVFP4`, NVFP4, `ep=get_inputs` L336–371, 16 wls: `(B, S)`)
    - **Inputs**: `x` (`[B, S, 4096]` BF16) + **3 NVFP4 weight triplets** (`gate`, `up` `[1, 12288, 2048]`; `down` `[1, 4096, 6144]`).
    - **Distribution & Scaling**: `x ~ BF16 N(0, 1)`; all 3 weights `FP32 randn * 0.02` -> NVFP4.
    - **Source basis**: Algorithm requirement + `std=0.02`.

16. **`030_nvfp4_fused_decoder_layer_pre_norm_attention`** (`nvidia/Qwen3-14B-NVFP4`, NVFP4, `ep=get_inputs` L335–400, 16 wls: `(B, S)`)
    - **Inputs (20 total)**: `hidden_states` (`[B, S, 5120]` BF16), `cos`/`sin` (`[B, S, 128]` BF16), `attention_mask` (`[B, 1, S, S]` BF16), `input_layernorm_weight`/`q_norm_weight`/`k_norm_weight` (BF16 `ones`), **4 NVFP4 weight triplets** (`q`, `k`, `v`, `o`), `rms_norm_eps=1e-6`.
    - **Distribution & Scaling**: Q/K/V weights scaled by `5120**-0.5`, O weight by `5120**-0.5` (explicit comment `"Scale weights by 1/sqrt(fan_in) to keep output magnitudes reasonable"`). **Two defects** `[已确认事实 / Fact]`: (1) `cos`/`sin` are raw `randn`, not trigonometric; (2) `attention_mask = torch.zeros(...)` (all zeros — completely disables causal masking, unlike `031`!).
    - **Source basis**: Algorithm requirement + fan-in scaling comment.

17. **`032_nvfp4_moe_expert_linear_with_gating`** (`nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4`, NVFP4, `ep=get_inputs` L336–370, 16 wls: `num_tokens ∈ [128..3968]`)
    - **Inputs**: `hidden_states` (`[T, 2048]` BF16) + **3 NVFP4 weight triplets** (`gate`, `up` `[1, 5120, 1024]`; `down` `[1, 2048, 2560]`).
    - **Distribution & Scaling**: `hidden_states ~ BF16 N(0, 1)`; all 3 weights `FP32 randn * 0.02` -> NVFP4.
    - **Source basis**: Algorithm requirement + `std=0.02`.

18. **`033_nvfp4_moe_routing_with_topk_selection`** (`nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4`, NVFP4, `ep=get_inputs` L336–374, 16 wls: `num_tokens ∈ [128..3968]`)
    - **Inputs**: `hidden_states` (`[T, 2048]` BF16), `gate_weight_fp4` (`[512, 1024]` FP4x2), `gate_scale` (`[512, 128]` FP8), `gate_global_scale` (FP32 scalar).
    - **Distribution & Scaling**: `hidden_states ~ BF16 N(0, 1)`; `gate_weight_fp32 ~ FP32 randn * 0.02` -> NVFP4.
    - **Source basis**: Algorithm requirement + `std=0.02`.

---

### Group Q-C: Unquantized BF16 Tensors + Pre-Computed Coupled FP32 Scales (3 tasks)

19. **`006_fp8_vision_attention_output_projection`** (`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, FP8, `ep=get_inputs` L243–275, 16 wls: `seq_len ∈ [128..3840]`)
    - **Inputs**: `attn_output` (`[S, 1280]` BF16), `weight` (`[1280, 1280]` BF16), `scale_attn` (`[S, 10]` FP32), `scale_weight` (`[10, 10]` FP32, `[K//128, N//128]`).
    - **Mode & Coupling**: Unquantized BF16 data + coupled precomputed `BlockwiseScaler.compute_scales()` outputs; `run()` divides by given scales, clamps `[-448, 448]`, casts to FP8, and calls `scaled_mm`.
    - **Distribution & Scaling**: Unscaled `N(0, 1)` BF16 for both `attn_output` and `weight`.
    - **Source basis**: Algorithm requirement (coupled scales — note default `random` on FP32 scales would yield negative/uncorrelated scales!).

20. **`011_fp8_moe_gate_routing`** (`deepseek-ai/DeepSeek-R1-0528`, FP8, `ep=get_inputs` L243–276, 16 wls: `num_tokens ∈ [256..8192]`)
    - **Inputs**: `hidden_states` (`[T, 7168]` BF16), `weight` (`[256, 7168]` BF16), `e_score_correction_bias` (`[256]` BF16), `scale_x` (`[T, 56]` FP32), `scale_w` (`[56, 2]` FP32), `routed_scaling_factor` (FP32 scalar `2.5`).
    - **Mode & Coupling**: Unquantized BF16 data + coupled precomputed FP32 scales + bundled scalar `2.5`.
    - **Distribution & Scaling**: Unscaled `N(0, 1)` BF16 for `hidden_states` & `weight`; `e_score_correction_bias ~ BF16 randn * 0.1`.
    - **Source basis**: Algorithm requirement (coupled FP32 scales + bundled scalar).

21. **`017_fp8_shared_expert_mlp`** (`deepseek-ai/DeepSeek-V3`, FP8, `ep=get_inputs` L244–283, 16 wls: `num_tokens ∈ [128..3712]`)
    - **Inputs**: `x` (`[T, 7168]` BF16), `gate/up_proj_weight` (`[2048, 7168]` BF16), `down_proj_weight` (`[7168, 2048]` BF16), plus **weight scales only** (`gate/up_proj_weight_scales` `[56, 16]` FP32, `down_proj_weight_scales` `[16, 56]` FP32).
    - **Mode & Coupling**: Unquantized BF16 weights + precomputed FP32 weight scales only (`run()` computes activation scales dynamically and casts both to FP8).
    - **Distribution & Scaling**: `x ~ BF16 N(0, 1)`; weights scaled by `fan_in**-0.5` (`7168**-0.5` for gate/up, `2048**-0.5` for down — explicit comment).
    - **Source basis**: Algorithm requirement + fan-in scaling comment.

---

### Group Q-D: Custom Unquantized Inputs — Non-Quantization Structural/Domain Needs OR Redundant Custom Entrypoints (5 tasks)

22. **`014_fp8_yarn_rope_embedding`** (`deepseek-ai/DeepSeek-V3.1-Terminus`, FP8, `ep=get_inputs` L274–286, 16 wls: `seq_len ∈ [1..131072]`)
    - **Inputs**: `position_ids` (`[seq_len]` int64), `mscale` (FP32 scalar `1.0`), `mscale_all_dim` (FP32 scalar `1.0`).
    - **Mode & Coupling**: **100% deterministic**: `position_ids = torch.arange(seq_len, dtype=torch.int64)`. Quantization (`BlockWise1x128` FP8 round-trip of outer-product frequencies `freqs`) occurs entirely inside `run()`.
    - **Why custom?**: Default random for `int64` generates `randint(-1024, 1024)`, producing negative/unordered positions and failing to reach extended-context lengths up to `131072`. **Limitation** `[已确认事实 / Fact]`: Because `get_inputs()` has zero randomness, all 10 correctness rounds in `eval_driver.py:422` execute on identical inputs!
    - **Source basis**: Algorithm requirement (YaRN RoPE monotonic non-negative positions).

23. **`023_fp8_mamba2_ssm_discretization`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`, FP8, `ep=get_inputs` L146–168, **6 wls**: `(B, L)` pairs with `B*L ∈ [256..2048]`)
    - **Inputs**: `hidden_states` (`[B, L, 128]` BF16), `B` (`[B, L, 8, 128]` BF16), `dt_proj_weight` (`[128, 128]` BF16), `dt_bias` (`[128]` BF16), `A_log` (`[128]` FP32), `time_step_limit_min` (`0.0`), `time_step_limit_max` (`float('inf')`).
    - **Mode & Coupling**: Unquantized inputs; FP8 `dt_proj` GEMM quantized dynamically inside `run()`.
    - **Distribution & Scaling**: `hidden_states, B, dt_proj_weight ~ BF16 N(0, 1)` (no fan-in scaling); `dt_bias = ones(128)`; `A_log = torch.log(torch.arange(1, 129))` (deterministic HiPPO/S4D-style positive log-decay so `A = -exp(A_log) = -(1..128)` -> `dA = exp(dt * A) ∈ (0, 1]`, avoiding overflow!). Also `time_step_limit_max = float('inf')` cannot be encoded in strict JSON `ScalarInput` (`eval_driver.py:268` even forbids JSON `Infinity`/`NaN` in traces).
    - **Source basis**: Algorithm requirement (Mamba2 SSM numerical stability + `+inf` scalar).

24. **`013_fp8_mla_kv_compression_projection`** (`deepseek-ai/DeepSeek-V3.1-Terminus`, FP8, `ep=get_inputs` L243–267, 16 wls: `(B, L)`)
    - **Inputs**: `hidden_states` (`[B, L, 7168]` BF16), `kv_a_proj_weight` (`[640, 7168]` BF16, padded), `kv_a_layernorm_weight` (`[512]` BF16), `kv_b_proj_weight` (`[24576, 512]` BF16), `rms_norm_eps` (`1e-6`).
    - **Why custom?** **Redundant** `[已确认事实 / Fact]`: Generates raw unscaled `randn` for `hidden_states` and both weights, `ones` for `kv_a_layernorm_weight`, and scalar `1e-6` — **identical interface structure to `016_fp8_multi_latent_attention_qkv_projection`**, which uses `random + scalar` cleanly (and gets `1/sqrt(fan_in)` weight scaling, which `013`'s custom `get_inputs()` omits!).

25. **`010_fp8_attention_output_projection`** (`deepseek-ai/DeepSeek-R1-0528`, FP8, `ep=get_inputs` L243–255, 16 wls: `batch_seq_len ∈ [512..4096]`)
    - **Inputs**: `attn_output` (`[B*S, 16384]` BF16), `o_proj_weight` (`[7168, 16384]` BF16).
    - **Why custom?** **Purely redundant** `[已确认事实 / Fact]`: The entire body of `get_inputs()` is literally two `torch.randn(..., dtype=torch.bfloat16)` calls with zero scaling, zero quantization, and zero constraints — strictly worse than default `random` (which would apply `1/sqrt(16384)` to `o_proj_weight` via `_is_weight_matrix`).

26. **`021_fp8_mamba2_in_projection`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`, FP8, `ep=get_inputs` L243–256, 16 wls: `M ∈ [128..16384]`)
    - **Inputs**: `hidden_states` (`[M, 2688]` BF16), `weight` (`[13952, 2688]` BF16).
    - **Why custom?** **Purely redundant** `[已确认事实 / Fact]`: Docstring claims `"Generate inputs with proper FP8 scaling"`, yet the code executes only two unscaled `torch.randn(..., dtype=torch.bfloat16)` calls, dropping `_is_weight_matrix`'s `1/sqrt(2688)` scaling.

---

### Group Q-E: Default `random` / `random + scalar` Quant Tasks (`custom_inputs_entrypoint = null`, 7 tasks)

`[已确认事实 / Fact]` Why do these 7 Quant tasks NOT need custom input generators? Because **none of their interface tensors are pre-quantized codes, scale factors, or bounded index arrays** — all tensor inputs are standard BF16 activations/weights/masks, and SOL's default heuristic generator (`src/sol_execbench/core/bench/io.py:262-330`) automatically supplies `1/sqrt(fan_in)` scaling for weight matrices, `ones` for norm weights, and an upper-triangular causal mask for `031`. All FP8/NVFP4 scaling and quantization happens dynamically inside `run()`.

27. **`001_fp8_attention_output_projection`** (`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, FP8, `random`, 16 wls): BF16 `attn_output` (`randn`), `o_proj_weight` (`randn / sqrt(7680)` via `_is_weight_matrix`), `o_proj_bias` (`randn`). Dynamic FP8 BlockWise1x128 / 128x128 quant inside `run()`.
28. **`002_fp8_attention_qkv_projection`** (`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, FP8, `random + scalar`, 16 wls): BF16 `hidden_states` (`randn`), `q/k/v_weight` (`randn / sqrt(7680)`), `q/k/v_bias` (`randn`), `q/k_norm_weight` (`ones` via `_is_norm_weight`), `rms_norm_eps = 1e-5` (`scalar`). Dynamic FP8 quant inside `run()`.
29. **`004_fp8_moe_expert_linear`** (`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, FP8, `random`, 16 wls):
    - **Orphaned dead `get_inputs()` discovered** `[已确认事实 / Fact]`: `reference` L244–260 defines `def get_inputs(...)` (applying `hidden_size**-0.5` and `intermediate_size**-0.5` to `gate_up_weight` and `down_weight`), but `custom_inputs_entrypoint` is `null` and all workloads use `{"type": "random"}`, so it is **never called**. Default `io.py:_is_weight_matrix` gives identical `1/sqrt(fan_in)` scaling to `gate_up_weight` and `down_weight`.
    - **Subtle defect** `[已确认事实 / Fact]`: `routing_weight` (`[num_tokens, 1]`, BF16) matches `_is_weight_matrix` (`fan_in = shape[-1] = 1`), producing signed `N(0, 1)` weights (50% negative!) rather than positive softmax routing weights (which only match plural `"routing_weights"` in `_is_softmax_output`).
30. **`007_fp8_vision_attention_qkv_projection`** (`Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, FP8, `random`, 16 wls): BF16 `hidden_states` (`randn`), `qkv_weight` (`randn / sqrt(1536)`), `qkv_bias` (`randn`). Dynamic FP8 quant inside `run()`.
31. **`012_fp8_shared_expert_mlp`** (`deepseek-ai/DeepSeek-R1-0528`, FP8, `random`, 16 wls):
    - **Orphaned dead `get_inputs()` discovered** `[已确认事实 / Fact]`: `reference` L244–260 defines `def get_inputs(...)` (with `7168**-0.5` and `2048**-0.5` weight scaling), but `custom_inputs_entrypoint` is `null` and workloads are all `random`; `io.py:_is_weight_matrix` reproduces the exact same fan-in scaling automatically.
32. **`016_fp8_multi_latent_attention_qkv_projection`** (`deepseek-ai/DeepSeek-V3`, FP8, `random + scalar`, 16 wls): BF16 `hidden_states` (`randn`), 4 projection weights (`q_a`, `q_b`, `kv_a` padded to 640, `kv_b` -> all `1/sqrt(fan_in)` via `_is_weight_matrix`), `q_a_layernorm_weight`/`kv_a_layernorm_weight` (`ones` via `_is_norm_weight`), `rms_norm_eps = 1e-6` (`scalar`). Dynamic FP8 quant inside `run()`.
33. **`031_nvfp4_grouped_query_attention_with_kv_repeat`** (`nvidia/Qwen3-14B-NVFP4`, NVFP4, `random`, 16 wls): BF16 `query_states`, `key_states`, `value_states` (`randn`) + `attention_mask` (`[B, 1, S, S]` BF16 -> auto-generated upper-triangular causal mask with `finfo(bfloat16).min` via `_is_causal_attention_mask`). Dynamically quantizes `Q`, `K`, post-softmax `attn_weights`, and `V.T` via `BlockWiseScalerNVFP4.quantize()` inside `run()`.

---

## 4. Cross-Cutting Findings & Limitations in SOL's Quant Generators

1. **`[已确认事实 / Fact]` 100% Float-Then-Quantize, 0% Direct Quantized Code Generation**: Wherever quantized codes (`float8_e4m3fn` or `float4_e2m1fn_x2`) or block scales appear at the task interface (21 of 33 Quant tasks: 5 Q-A + 13 Q-B + 3 Q-C), SOL **always** synthesizes Gaussian floats first and invokes the exact reference quantizer (`BlockwiseScaler` or `BlockWiseScalerNVFP4`) to guarantee exact code–scale consistency. Contrast with `FlashInfer-Bench/020_moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048`, which uses default `random` for FP8 weights and FP32 block scales — yielding `[-2, 2]`-clamped FP8 codes paired with **uncorrelated, 50%-negative** FP32 scales!
2. **`[已确认事实 / Fact]` Narrow Statistical Coverage (Pure Isotropic Gaussian)**: Across all 33 Quant tasks, there are **zero** heavy-tailed distributions, **zero** channel/token outliers, **zero** zero-blocks or near-zero subnormal scale regimes, **zero** near-overflow regimes, and **zero** real quantized checkpoints. Because FP8/NVFP4 quantization error and kernel edge cases (e.g., `BlockWiseScalerNVFP4`'s unused `E4M3FN_MIN_POS` on zero blocks, or outlier-dominated group scales) are maximally sensitive to non-Gaussian tails, isotropic `N(0, 1)` inputs systematically under-test quantization corner cases.
3. **`[已确认事实 / Fact]` Uniform Uncalibrated Tolerance Without Error Cap**: Every single one of the 518 Quant workloads uses the exact same hardcoded tuple `max_atol=0.005, max_rtol=0.02, required_matched_ratio=0.99, max_error_cap=None`, regardless of whether the task has unscaled `N(0, 1)` weights (large `O(sqrt(K))` GEMM outputs, e.g., `015` with `K=16384`) or `1/sqrt(K)`-scaled weights (`O(1)` outputs), and regardless of whether an output is discrete `int64` (`topk_idx` in `011`, `027`, `033` — where `required_matched_ratio=0.99` allows up to 1% of top-k expert indices to be completely wrong!).
4. **`[已确认事实 / Fact]` Real Implementation Bugs & Inconsistencies in Quant Custom Generators**:
   - Unscaled `N(0, 1)` weights in 14/26 custom Quant tasks (including 3 redundant custom tasks `010`, `013`, `021` that override default fan-in scaling).
   - Non-trigonometric raw `randn` for `cos`/`sin` in `019`, `028`, `030`.
   - All-zero (non-causal) `attention_mask` in `030`.
   - 100% deterministic inputs across all 10 correctness rounds in `014`.
   - Description-vs-code shape mismatch (`2688/2816` vs `1920`) in `026`.
   - Orphaned dead `get_inputs()` definitions in `004` and `012`.
   - Unused `E4M3FN_MIN_POS` guard in `BlockWiseScalerNVFP4`.
