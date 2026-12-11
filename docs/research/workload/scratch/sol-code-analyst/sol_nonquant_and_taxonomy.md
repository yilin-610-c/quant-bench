# SOL-ExecBench Non-Quant Custom Generators, Task A2 Answers & Task A3 Taxonomy

**Pinned Provenance** `[已确认事实 / Fact]`
- **Repository**: `NVIDIA/SOL-ExecBench` at commit `a9fa0804c793d438e70850c33fe34426e66d53dd` (`/tmp/quant-audit.LIOiLYhx/s`).
- **Dataset**: `nvidia/SOL-ExecBench` at revision `63699402f003496acc3af4eb534a5304a8ac1ea9` (`/tmp/quant-audit.LIOiLYhx/d/data/{L1,L2,Quant,FlashInfer-Bench}.parquet`, 235 problems total: 94 L1, 82 L2, 33 Quant, 26 FlashInfer-Bench; 3,957 workloads total: 1,480 L1, 1,299 L2, 518 Quant, 660 FlashInfer-Bench).
- **Companion Audits**:
  - [`sol_quant_custom_generators_audit.md`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-code-analyst/sol_quant_custom_generators_audit.md) & [`sol_quant_code_index.json`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-code-analyst/sol_quant_code_index.json)
  - [`sol_default_random_generator_audit.md`](file:///home/lyl610/.gemini/antigravity-cli/brain/151c73fe-a9bd-440c-a059-7dd30efa4f38/scratch/sol-code-analyst/sol_default_random_generator_audit.md)

---

## 1. Corpus-Wide Input Mechanism Overview (All 235 Tasks)

`[已确认事实 / Fact]` Direct extraction of all 235 tasks across all 4 Parquet subsets yields the exact input-sourcing breakdown below:

| Subset | Tasks | Workloads | `ep != null` | Active `custom` Workloads | `safetensors` Tasks | `random` / `random+scalar` / `scalar`-only | Notable Anomalies Verified in Source |
|---|---:|---:|---:|---:|---:|---:|---|
| **L1** | 94 | 1,480 | 22 (`20 get_inputs`, `2 gen_inputs`) | 22 | 0 | 39 / 31 / 2 | `017` & `072` use `gen_inputs`; `016` & `028` are `scalar`-only |
| **L2** | 82 | 1,299 | 39 (`get_inputs`) | **33** | 0 | 15 / 34 / 0 | **6 tasks** (`015, 033, 055, 057, 069, 078`) set `ep="get_inputs"` yet workloads are `random`/`scalar` (`gen_inputs` calls and discards `get_inputs()`!) |
| **Quant** | 33 | 518 | 26 (`get_inputs`) | 26 | 0 | 5 / 2 / 0 | **2 tasks** (`004, 012`) define orphaned `get_inputs()` in `reference` while `ep=null` and workloads are `random`; **3 custom tasks** (`010, 013, 021`) are redundant raw `randn` |
| **FlashInfer-Bench** | 26 | 660 | 0 | 0 | **9** | 17 / 0 / 0 | 8 paged/ragged attention tasks (`012`–`019`) + 1 FP8 MoE (`020`) use `safetensors` for discrete/routing metadata only; all 8 GEMMs (`004`–`011`) misclassify `A` via `_is_ssm_decay` |
| **Total** | **235** | **3,957** | **87** | **81** | **9** | **76 / 67 / 2** | **81 active custom + 9 safetensors + 145 default random/scalar = 235** |

---

## 2. Representative Source-Code Audit of Non-Quant Custom & Trace Generators

`[已确认事实 / Fact]` We directly inspected all 61 non-Quant custom functions (`22 L1 + 39 L2`) plus all 9 `FlashInfer-Bench` `safetensors` specifications. Four major operational families emerge:

### 2.1 MoE: Routing Indices, Unique Top-K Selection, Offsets & Backward Consistency
- **Bounded & Unique Expert Indices + Simplex Routing Weights** (`L1/044_moe_expert_computation`, `L2/010_moe_expert_computation_with_weighted_accumulation`, `L2/012_moe_expert_batched_execution_with_capacity_factor`, `L2/013`, `L2/025`, `L2/026`, `L2/047`, `L2/048`):
  - Default `int64` random generates `[-1024, 1024)` (`io.py:133`), which triggers out-of-bounds memory access or CUDA device-side asserts on expert gather/scatter.
  - Most MoE custom generators synthesize **unique** top-$k$ expert IDs per token via a Python loop over `torch.randperm(num_experts)[:num_experts_per_tok]` (e.g., `L1/044`, `L2/010`, `L2/012`, `L2/013`, `L2/025`, `L2/026`, `L2/047`, `L2/048`), paired with normalized non-negative routing weights (`rand / sum` or `softmax(randn)`).
  - *Inconsistency*: `L2/024_moe_expert_parallel_execution` and `L2/065_sparse_expert_dispatch_and_combine` instead use `torch.randint(0, num_experts, ...)` (allowing duplicate experts for the same token!), and `L1/058_moe_expert_token_radix_sort_with_prefix_sum` uses `randint(0, num_experts, ..., dtype=int32)` to supply bounded keys `[0, 255]` for radix/counting sort + prefix sum.
  - *Important limitation*: Uniform `randperm`/`randint` produces **perfectly load-balanced** expert assignments, completely missing real MoE hot-expert skew! By contrast, `FlashInfer-Bench/020_moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048` loads real `routing_logits` and `routing_bias` from `safetensors` serving traces specifically to capture skewed DeepSeek-V3/R1 expert load — yet delegates `hidden_states` (`float8_e4m3fn`), `gemm1/2_weights` (`float8_e4m3fn`), and their FP32 scales to default `random` (yielding uncorrelated, 50%-negative FP32 scales!).
- **Scatter Token Indices & Non-Zero Accumulation Buffer** (`L1/008_expert_output_weighted_index_add_accumulation`):
  - Generates `token_indices = torch.randint(0, batch_seq_len, (num_selected_tokens,))` (explicitly simulating duplicate scatter targets for atomic `index_add_`), and initializes `final_hidden_states = torch.randn(...)` with explicit comment: `# Initialize accumulation buffer with random values (not zeros) to detect no-op`.
- **Forward-Consistent Backward MoE Inputs** (`L1/042`, `L1/093`, `L2/011`, `L2/080`):
  - Re-derive coupled forward saved tensors (`expert_mask.scatter_(1, topk_idx, 1)`, `tokens_per_expert = expert_mask.sum(0)` in `L1/042`; `scores = sigmoid(router_logits)`, `topk_weights = scores.gather(1, topk_indices)`, `denominator = sum + 1e-20`, `topk_weights_normalized` in `L1/093`; full router + shared-expert forward pass in `L2/080`).

### 2.2 Attention: Variable-Length `cu_seqlens`, Sliding-Window Masks & Backward Attention
- **Cumulative Sequence Length Prefix Sums (`cu_seqlens`)**:
  - `L1/021_vision_cu_seqlens_variable_length_attention`: Generates random unique sorted internal boundaries in `[1, total_seq_len)`, prepends `0`, appends `total_seq_len` (with a midpoint fallback loop to match exact `num_seqs`), guaranteeing monotonic prefix sums starting at `0` and ending at `total_seq_len`.
  - `L2/014_audio_encoder_varlen_attention_with_chunking_backward`, `L2/017_fused_vision_cu_seqlens_attention_with_2d_rope_backward`, and `L2/018_cu_seqlens_variable_length_vision_attention`: Use **deterministic equal-partition** chunk lengths (`base_len = total_seq_len // num_chunks` plus remainder distribution), losing length-skew variability across sequences! Note `L2/018` omits the leading `0` (`cumsum(lengths)`), matching its kernel's specific contract.
- **Sliding-Window Causal Mask & YaRN `inv_freq`** (`L2/027_grouped_query_attention_with_yarn_rope_and_qk_norm`):
  - Constructs an explicit banded causal mask (`-inf` above diagonal AND before `i - sliding_window + 1`, `sliding_window = 4096`) plus exact YaRN-interpolated `inv_freq` — impossible for `io.py:_is_causal_attention_mask` (which only builds plain upper-triangular causal masks).
- **Attention Backward Consistency** (`L1/001`, `L2/037`, `L2/072`, `L2/076`):
  - `L1/001_attention_softmax_dropout_value_matmul_backward` couples `attn_weights = softmax(randn)`, `dropout_mask = rand > 0.1`, and `attn_weights_dropped = attn_weights * dropout_mask / 0.9`.
  - `L2/072_region_aware_self_attention_with_edit_bias_backward` runs the full forward QKV + edit-bias + masked-softmax + dropout + value matmul inside `get_inputs()` to populate 21 consistent inputs.

### 2.3 KV Cache: In-Place Cache Position Bounds, KV Sharing & Real Paged KV Traces
- **Dense Contiguous KV Cache Update (`L1/018`, `L1/062`)**:
  - `L1/018_fused_rope_with_qk_norm_and_kv_cache_update`: Generates `position_ids` and `cache_position = torch.arange(cache_len, cache_len + seq_len, dtype=torch.int64)` so scatter updates into `key_cache` / `value_cache` (`[B, 8, 262144, 128]`) stay strictly in-bounds and non-overlapping, plus analytic `inv_freq = 1 / (1e7 ** (2i/d))`.
  - `L1/062_kv_cache_update_with_rope_backward`: Uses `cache_position = torch.arange(new_seq_len)` bounded by `max_seq_len` (note `cos`/`sin` here are raw `randn`, not trig!).
- **KV-Shared Attention (`L2/039`, `L2/041`)**:
  - Custom `get_inputs()` generates sequential `position_ids`, causal `attention_mask`, `q/k_norm_weight = ones`, and (`L2/041`) `shared_key_states` / `shared_value_states` plus `use_shared_kv = False` (note hardcoding `use_shared_kv = False` means the KV-sharing branch is never exercised!).
- **Paged & Ragged KV Cache Page Tables (`FlashInfer-Bench/012`–`019`)**:
  - All 8 paged/ragged GQA & MLA attention tasks in `FlashInfer-Bench` (`012`–`019`, 285 workloads total) use **zero** `custom_inputs_entrypoint`; instead, every workload loads **real vLLM/SGLang trace `safetensors`** for the ragged/paged metadata (`kv_indptr`, `kv_indices`, and for prefill `qo_indptr`), while `q`, `k_cache`, `v_cache` (or `ckv_cache`, `kpe_cache`) remain `{"type": "random"}` (`N(0,1)` BF16) and `sm_scale` is a `scalar`.

### 2.4 Multimodal Grid Factorization, Domain-Stability Init & Backward Forward-Replay
- **Multimodal 3D Grid Constraints** (`L1/020`, `L1/023`, `L2/006`, `L2/034`, `L2/045`):
  - `L1/020` & `L1/023` factorize `total_tokens` into `grid_thw` rows `[t, h, w]` satisfying $\sum t_i h_i w_i = \text{total\_tokens}$ and $h_i, w_i \equiv 0 \pmod{\text{merge\_size}}$.
  - `L2/006_multimodal_rope_position_calculation` injects exact Qwen2.5-VL sentinel token IDs (`vision_start_token_id=151652`, `image_token_id=151655`, `video_token_id=151656`) into `input_ids` with token spans matching `image_grid_thw` / `video_grid_thw` across batches.
  - `L2/045` generates sorted unique `audio_token_positions` per batch via `randperm(text_seq_len)[:num_audio_tokens].sort()`.
- **Full Forward Replay for Backward Intermediates** (`L1/017`, `L2/036`, `L2/042`, `L2/056`, `L2/068`, `L2/072`, `L2/080`):
  - `L2/056_language_model_decoder_prenorm_attention_ffn_residual_backward` (34 inputs) executes the entire decoder forward pass (`RMSNorm1 -> QKV -> RoPE -> GQA -> Causal Attention -> Residual -> RMSNorm2 -> SwiGLU`) inside `get_inputs()` under `torch.no_grad()` so every saved activation, `variance1/2`, `attn_weights`, and `swiglu_output` is mutually consistent.
- **Domain/Physical Stability Constants** (`L1/011`, `L1/094`, `L2/031`, `L2/051`):
  - `L1/094_time_decay_exponential_stabilization` sets RWKV `max_state = full(-1e38)`, `num_state = den_state = zeros`, and scales `time_decay`/`time_first` by `* 0.5` to prevent `exp()` overflow.
  - `L2/051_seqlen-finetuned-reconstructed_hyena_complete_forward_block` sets `exp_mod_deltas = linspace(log(0.01)/1.5, log(0.01)/0.3, d_model)`.

---

## 3. Direct Answers to All 8 Questions of Task A2

### Q1. Which inputs require custom generators, and why is normal random insufficient?
`[已确认事实 / Fact]` Directly from `io.py` and all 81 active custom + 9 `safetensors` tasks, normal `random` fails in **six concrete situations**:
1. **Coupled quantized representations (`Quant`: 21 tasks)** — FP8 codes + FP32 blockwise scales (`003, 005, 015, 022`), BF16 tensors + precomputed FP32 scales (`006, 011, 017`), and NVFP4 packed E2M1×2 weights + FP8 E4M3FN block scales + FP32 global decode scales (`008, 009, 018–020, 024–030, 032, 033`). `_rand_tensor` (`io.py:117-121`) clamps FP8 to `[-2, 2]`, halves the shape of `float4_e2m1fn_x2`, skips all heuristics for FP8/FP4, and generates raw `N(0,1)` (50% negative, uncoupled) for any FP32 scale tensor.
2. **Bounded integer indices, token IDs, and cache positions (`L1/008, 009, 011, 018, 024, 042, 044, 057, 058, 062, 075, 087, 093`; `L2/010–013, 024–026, 032, 045, 047, 048, 065, 080`; `Quant/008, 014`)** — `_rand_tensor` for `int32`/`int64` draws `randint(-1024, 1024)`, which crashes indexing/embedding/gather/scatter ops with negative or out-of-range indices and cannot guarantee per-row uniqueness (`randperm`).
3. **Structured prefix sums, page tables, and grid factorizations (`L1/020, 021, 023`; `L2/006, 014, 017, 018`; `FlashInfer-Bench/012–019`)** — `cu_seqlens`, `kv_indptr`/`kv_indices`/`qo_indptr`, and `grid_thw` require monotonicity, exact boundary sums, divisibility, and cross-tensor cardinality agreement.
4. **Algebraically coupled forward-saved tensors for backward kernels (`L1/001, 009, 017, 042, 093`; `L2/011, 036, 037, 042, 056, 068, 072, 080`)** — Independent random tensors violate identities like `tanh_inner = tanh(...) ∈ [-1, 1]`, `attn_weights_dropped = attn_weights * mask / (1-p)`, or `tokens_per_expert = sum(expert_mask)`.
5. **Domain-constrained numerical/analytic tensors (`L1/011, 027, 094`; `L2/027, 031, 038, 039, 041, 051`; `Quant/023`)** — Sliding-window causal masks, YaRN/Llama3 `inv_freq`, RWKV `max_state = -1e38`, Mamba2 `A_log = log(1..H)`, `float('inf')` clamp limits, and exact binary masks with controlled density.
6. **Multi-layer variance stabilization / non-standard `fan_in` (`L1/003, 072`; `L2/009, 036, 037, 042, 056, 071, 076`; plus the 6 misfired L2 tasks)** — Conv weights need `C_in * Kh * Kw` fan-in (whereas `_is_weight_matrix` divides only by `shape[-1]`), and 2D modulation weights named `norm1_weight` get corrupted to all-1s by `_is_norm_weight`.
*(Note: Because `Workload._validate_inputs` at `workload.py:121-136` forbids mixing `custom` with `random`/`scalar`, any task needing even ONE custom tensor must generate ALL inputs in `get_inputs()`.)*

### Q2. Does SOL generate quantized data directly, or generate floats first and quantize?
`[已确认事实 / Fact]`
- **In `Quant.parquet` (33/33 tasks)**: **100% float-then-quantize, 0% direct quantized generation.**
  - 18 custom tasks (`5 Q-A + 13 Q-B`) generate synthetic FP32/BF16 Gaussian tensors in `get_inputs()` and quantize them via `BlockwiseScaler` (FP8) or `BlockWiseScalerNVFP4.quantize()` (NVFP4).
  - 3 custom tasks (`Q-C`: `006, 011, 017`) compute FP32 blockwise scales from synthetic BF16 tensors in `get_inputs()` and quantize in `run()`.
  - 12 tasks (`5 Q-D + 7 Q-E`) pass unquantized floats/indices into `run()` and quantize dynamically inside `run()`.
- **Outside `Quant.parquet` (`FlashInfer-Bench/020`)**: The sole FP8 task outside `Quant` (`020_moe_fp8_block_scale_...`) uses SOL's default `random` generator (`_rand_tensor`), which is a degenerate direct-ish cast (`randn().clamp_(-2, 2).to(float8_e4m3fn)`) paired with independent `randn` FP32 scales — proving what goes wrong when scales and codes are NOT jointly produced!

### Q3. How are correlations among codes, scales, zero-points, and metadata guaranteed?
`[已确认事实 / Fact]`
- **Zero-points**: **None exist anywhere in SOL-ExecBench.** Both FP8 E4M3FN (`BlockwiseScaler`) and NVFP4 E2M1 (`BlockWiseScalerNVFP4`) are symmetric floating-point formats with zero-point = 0; SOL contains **zero** asymmetric integer (e.g., UINT4/INT4 + zero-point) quantization tasks.
- **FP8 code–scale coupling (`BlockwiseScaler`)**: Guaranteed by executing the deterministic forward quantizer in `get_inputs()`: `scale = clamp(block_amax / 448.0, min=1e-12)`, `q = clamp(x / scale, -448.0, 448.0).to(float8_e4m3fn)`. Padding (`Quant/005`, 64→128 experts) is zero-filled *before* scale computation so padded rows do not inflate block `amax`.
- **NVFP4 two-level code–block_scale–global_scale coupling (`BlockWiseScalerNVFP4`)**: Guaranteed by computing `global_decode_scale = global_amax / (448 * 6)`, casting `decode_scale_fp8 = ((block_max / 6) * global_encode_scale).to(float8_e4m3fn)`, and then quantizing E2M1 codes using the **already-FP8-quantized** `decode_scale_fp8` (`encode_scale = 1 / (decode_scale_fp8.float() * global_decode_scale)`), packing two 4-bit nibbles per byte (`even` low, `odd` high).
- **Structural metadata coupling**: Guaranteed either imperatively inside `get_inputs()` (e.g., `Quant/008` `vision_token_mask` count matching `num_vision_tokens`; `L1/042` `tokens_per_expert` derived from `topk_idx`; `L2/006` sentinel tokens matched to `grid_thw`) or offline by loading co-recorded tensors from the same `.safetensors` file (`FlashInfer-Bench/012–020`).

### Q4. What numerical distributions, scaling, clipping, normalization, and outlier controls are used?
`[已确认事实 / Fact]`
- **Continuous distributions**: Exclusively **Gaussian `torch.randn`** (activations, weights, biases, gradients) and **Uniform `[0,1)` `torch.rand`** (masks, pre-normalized routing weights, timesteps, `rstd` variance in `L1/087`).
- **Outlier controls / heavy tails**: **ZERO** across all 235 tasks (confirmed by full AST/text scan of all 89 custom generator functions and `io.py`). No Laplace, Student-t, Cauchy, log-normal, channel-outlier injection, or massive-activation simulation exists anywhere in SOL-ExecBench.
- **Clipping**: Only quantization range clipping (`[-448, 448]` for FP8, `[-6, 6]` for FP4, `min=1e-12` floor on FP8 scales, `[-2, 2]` in `_rand_tensor` for FP8, `[-pi, pi]` for heuristic RoPE angles, `[0, 1]` for YaRN ramp mask).
- **Normalization & constant init**: Norm weights = `ones` (or `1 + 0.01*randn` / `0.02*randn` for Gemma `1+w` RMSNorm in `L2/037`); norm biases = `zeros`; routing/attention weights = `softmax(randn)` or `rand / sum`; weight scaling varies inconsistently among unscaled `1.0`, fixed `* 0.02`, `* 0.1`, `1/sqrt(fan_in)`, `sqrt(2/fan_in)` (Kaiming), and `sqrt(2/(fan_in+fan_out))` (Xavier).

### Q5. Are real model weights, real runtime traces, or empirical statistics used?
`[已确认事实 / Fact]`
- **Real model weights**: **NO (0 / 235 tasks).** Even though `hf_id` records the HuggingFace source model for L1/L2/Quant tasks, README (`README.md:67`) and our full code scan confirm zero checkpoint weights are ever loaded.
- **Real runtime traces**: **ONLY in 9 / 26 `FlashInfer-Bench` tasks (`012`–`020`)**, via `.safetensors` blobs imported from FlashInfer-Bench (traced from vLLM/SGLang production serving, SOL paper §2 L164–170). Crucially, even in those 9 tasks, **only discrete routing / KV-cache topology metadata** (`kv_indptr`, `kv_indices`, `qo_indptr`, `routing_logits`, `routing_bias`) comes from traces — all dense activations, weights, KV caches, and FP8 scales are still synthetic `random` tensors!
- **Empirical statistics**: **NO (0 / 235 tasks).** All synthetic parameters (`0.02`, `1/sqrt(fan_in)`, `0.1`, `1e-6`, `2.5`) are standard architectural/initialization conventions, not fitted from real checkpoint histograms.

### Q6. Are magnitudes scaled by fan-in, hidden size, or other shape parameters?
`[已确认事实 / Fact]` **Yes, systematically in `io.py` heuristics, and inconsistently in custom `get_inputs()`**:
- **Default generator (`io.py:326-328`)**: `_is_weight_matrix` scales **381 random weight tensors** by `1 / math.sqrt(shape[-1])` (`fan_in = shape[-1]`), including 6/7 default-random Quant tasks (`001, 002, 004, 007, 012, 016`).
- **Custom Quant generators (26 tasks)**: Only **6/26** use shape-dependent weight scaling (`003`: `hidden_size**-0.5`; `009`: `sqrt(2/(N+K))`; `017`: `fan_in**-0.5`; `018`: `1/sqrt(proj_dim)`; `019`: `1/sqrt(fan_in)`; `030`: `fan_in**-0.5`). **5/26** use fixed `* 0.02` (`024, 028, 029, 032, 033`), **14/26** use unscaled `N(0, 1)`, and `014` has no weights.
- **Custom L1/L2 generators**: Mixed — e.g., `L1/003, 017, 020, 072`, `L2/012, 041` use `1/sqrt(fan_in)`; `L2/036, 037, 042, 056, 076` use Kaiming `sqrt(2/fan_in)` (and `1/sqrt(fan_in)` for activations/grads in `L1/017, 072`, `L2/037`); many others (`L1/009, 021, 027, 044, 057, 075, 093`; `L2/009, 010, 013, 017, 018, 024–027, 031, 032, 034, 038, 039, 045, 047, 048, 051, 065, 068, 080`) use fixed `* 0.02`.

### Q7. Across multiple workloads of the same task, do only shapes change or also numerical distributions?
`[已确认事实 / Fact]`
- **In `Quant` (33/33 tasks, 518 workloads)**: **ONLY symbolic `axes` (shapes) vary.** Every single workload of a Quant task has identical `inputs` descriptors (`custom`/`random`/`scalar` values never change) and identical `tolerance` (`atol=0.005, rtol=0.02, ratio=0.99`). Distribution changes only indirectly if a task uses `1/sqrt(fan_in)` on a variable axis (none of the 33 Quant tasks have variable `fan_in` — `K` is always `const` or `expr` of `const`s!).
- **In `L1` (94 tasks) & `L2` (82 tasks)**: Shapes (`axes`) are the primary variation, and **tolerances** vary per workload on 53/94 L1 and 80/82 L2 tasks (calibrated offline per shape, SOL paper §4.4 L663–665). Only **6 L1 tasks** (`014` `attention_scaling`, `016` `rope_theta`, `028` shape scalars, `053` `target_sparsity`, `066` `p_dropout`, etc.) and **4 L2 tasks** (`022` frame/token scalars, `023` `eps`, `057` `reverse`, `075` `skip_first_layer_pe`) vary scalar hyper-parameters across workloads. **Zero L1/L2 tasks vary input probability distributions across workloads.**
- **In `FlashInfer-Bench` (26 tasks)**: The 9 `safetensors` tasks load a distinct trace `.safetensors` file per workload (varying real page-table/routing structure across workloads), and 5 tasks vary scalar metadata (`sm_scale` float32 vs float64 rounding, or `local_expert_offset ∈ {0, 32, ..., 224}` in `020`). Dense tensor distributions remain fixed `random`.

### Q8. What is the basis for SOL's input generation rules: algorithm requirements, paper, source comments, or implementation-inferred?
`[已确认事实 / Fact]` Combining the SOL paper (`2603.19173`), repository source/tests/docs, and all 235 tasks' comments/code:
1. **SOL Paper (`2603.19173` §3.2–3.3, §4.4)**: Only briefly mentions that an LLM pipeline extracts subgraphs/drivers and that *"Problems requiring structured inputs (e.g., sparse indices, paged KV caches) additionally define a `get_inputs()` function"* (L331–332). The paper **does NOT document** `io.py`'s 9 name-based heuristics (`0` hits for `"heuristic"` in `2603.19173.pdf.txt`), nor weight scaling conventions, nor FP8/NVFP4 quantization input distributions.
2. **Algorithm / Contract Requirements** (primary driver for legitimate custom generators): NVFP4/FP8 blockwise quantization (`BlockWiseScalerNVFP4` comment explicitly cites `# matches nvfp4_tekit.py logic`), valid index bounds, `cu_seqlens` monotonicity, `grid_thw` factorization, backward saved-tensor algebraic consistency, Mamba2/RWKV exponential stability.
3. **Source Comments & Unit Tests** (`io.py`, `test_io.py`, task `get_inputs()` docstrings): Explicitly justify `1/sqrt(fan_in)` (`"scale weights by 1/sqrt(fan_in) to keep output magnitudes reasonable"` in `Quant/003, 017, 030`), non-zero init (`"not zeros to detect no-op"` in `L1/008`), and skipping heuristics for FP8/FP4 (`"torch.randn etc. don't support FP8"`, `test_io.py:356`).
4. **Inferred LLM-Agent Artifacts** `[推导意图 / Inferred Intent]`: The sharp stylistic splits (e.g., `1/sqrt(fan_in)` vs `* 0.02` vs unscaled `N(0,1)` across Quant tasks; redundant `get_inputs()` in `Quant/010, 013, 021`; orphaned `get_inputs()` in `Quant/004, 012`; `gen_inputs` vs `get_inputs` naming in `L1/017, 072`; 6 L2 tasks with `ep="get_inputs"` + `g.manual_seed(42)` left on `random` workloads) are clearly artifacts of iterative LLM driver generation + partial manual/automated patching during benchmark curation (§3.2 L304–321).

---

## 4. Task A3: Code-Grounded Taxonomy of SOL Input Generation Strategies

`[已确认事实 / Fact]` Grounded strictly in the 235 tasks and `io.py` (without forcing artificial buckets), **eight distinct input generation strategies** emerge from the codebase:

| Strategy ID | Strategy Name | Mechanism | Representative Tasks | Scope in 235-Task Dataset |
|---|---|---|---|---|
| **S1** | **Pure Dtype-Fallback Random (+ Scalar)** | `_rand_tensor()` (`N(0,1)` FP, `[-2,2]` FP8, `[-1024,1024)` INT, `50/50` bool) + literal `ScalarInput` | `Quant/001` (act/bias), `FlashInfer-Bench/001–003, 021–026`, `L1` elementwise/norm ops | Baseline fallback for all unmatched `random` tensors across 145 non-custom tasks |
| **S2** | **Name/Shape/Description Heuristic Random** | `_generate_heuristic_tensor()` (9 ordered rules: norm ones/zeros, causal/binary masks, trig cos/sin, positive `rstd/var`, SSM decays, softmax probs, `1/sqrt(fan_in)` weights) | `Quant/001, 002, 007, 016, 031`; `L1/015, 047, 070`; `L2/002, 058, 060` | 564 tensor hits across 145 non-custom tasks (381 weight matrices, 77 norm weights, 38 norm biases, 30 cos/sin, 13 SSM, 8 causal masks, 8 softmax, 7 positive, 2 binary masks) |
| **S3** | **Float-Then-Quantize Coupled Synthesis** | Custom `get_inputs()` generates synthetic FP32/BF16 Gaussian tensors -> runs exact reference quantizer (`BlockwiseScaler` or `BlockWiseScalerNVFP4`) to emit coupled codes + block scales (+ global decode scale) | **Q-A** (`Quant/003, 005, 015, 022, 026`) & **Q-B** (`Quant/008, 009, 018–020, 024, 025, 027–030, 032, 033`) | **18 Quant tasks** (all pre-quantized FP8/NVFP4 interface tasks) |
| **S4** | **Float + Precomputed Coupled Scales (Hybrid Quant)** | Custom `get_inputs()` emits unquantized BF16 tensors alongside coupled FP32 `compute_scales()` outputs; `run()` performs quantization cast | **Q-C** (`Quant/006, 011, 017`) | **3 Quant tasks** (FP8-only) |
| **S5** | **Discrete Topology & Structural Constraint Synthesis** | Custom `get_inputs()` constructs valid bounded indices (`randint`/`randperm`), prefix sums (`cu_seqlens`), cache positions (`arange`), sentinel-aligned `grid_thw` factorizations, or cardinality-matched boolean masks | `L1/008, 018, 020, 021, 023, 044, 058`; `L2/006, 010, 012, 018, 024, 045, 048`; `Quant/008` (hybrid S3+S5), `Quant/014` | **~32 tasks** across L1/L2/Quant |
| **S6** | **Forward-Replay Backward Synthesis** | Custom `get_inputs()`/`gen_inputs()` initializes inputs/weights and runs part or all of the forward operator under `torch.no_grad()` to guarantee algebraically consistent saved intermediates for backward kernels | `L1/001, 009, 017, 042, 093`; `L2/011, 036, 037, 042, 056, 068, 072, 080` | **~13 backward tasks** across L1/L2 |
| **S7** | **Analytic / Domain-Stability Parameter Synthesis** | Custom `get_inputs()` computes exact model formulas (`inv_freq`, YaRN/Llama3 RoPE, sliding-window causal masks, Hyena `linspace` decays, Mamba2 `A_log = log(1..H)`, RWKV `max_state = -1e38`, `+inf` scalar limits) | `L1/011, 027, 094`; `L2/027, 031, 038, 039, 041, 051`; `Quant/023` | **~10 tasks** across L1/L2/Quant |
| **S8** | **Hybrid Real-Trace Metadata + Random Dense Data** | Workload mixes `SafetensorsInput` (real serving trace indices/routing logits) + `RandomInput` (synthetic dense activations/weights/caches) + `ScalarInput` | `FlashInfer-Bench/012–019` (paged/ragged KV tables), `FlashInfer-Bench/020` (FP8 MoE routing traces) | **9 FlashInfer-Bench tasks** (304 workloads) |
| *(Anti-pattern)* | **Redundant / Miswired Custom Generators** | Custom `get_inputs()` only emits raw `randn` (losing `1/sqrt(fan_in)`), OR `ep` set while workloads are `random`, OR dead `get_inputs()` with `ep=null` | `Quant/010, 013, 021` (redundant); `Quant/004, 012` (orphaned); `L2/015, 033, 055, 057, 069, 078` (discarded) | **11 tasks** (artifact of automated LLM curation) |

---

## 5. Eight Representative Tasks: Simplified Code Snippets & Design Rationales

### Example 1 (S3 / Q-A): `Quant/003_fp8_mlp_gate_up_projection` — Pre-Quantized FP8 Act + Weight + Fan-In Scaling
```python
# Simplified from Quant.parquet :: 003_fp8_mlp_gate_up_projection (L244-299)
x_fp32 = torch.randn(M, hidden_size, dtype=torch.float32, device=device)
gate_w = torch.randn(intermediate_size, hidden_size, dtype=torch.float32, device=device) * (hidden_size ** -0.5)
scale_x = BlockwiseScaler(BlockWise1x128).compute_scales(x_fp32)          # clamp(amax/448, min=1e-12)
scale_gate = BlockwiseScaler(BlockWise128x128).compute_scales(gate_w.T)   # [K//128, N//128]
qx = BlockwiseScaler(BlockWise1x128).apply_scaling(x_fp32, scale_x, clamp_to_fp8_range=True).to(torch.float8_e4m3fn)
qw_gate = BlockwiseScaler(BlockWise128x128).apply_scaling(gate_w.T, scale_gate, clamp_to_fp8_range=True).T.to(torch.float8_e4m3fn)
return {"x": qx, "scale_x": scale_x, "gate_proj_weight": qw_gate, "scale_gate": scale_gate.T.contiguous(), ...}
```
- **Rationale** `[已确认事实 / Fact]`: Guarantees valid positive FP32 blockwise scales tightly coupled to FP8 E4M3FN codes, pre-transposes weight scales into cuBLAS layout `(N//128, K//128)`, and scales weights by `1/sqrt(fan_in)` so SwiGLU intermediates stay $O(1)$.

### Example 2 (S3 + S5 / Q-B): `Quant/008_nvfp4_multimodal_embedding_projection` — NVFP4 Two-Level Weight + Structural Mask/IDs
```python
# Simplified from Quant.parquet :: 008_nvfp4_multimodal_embedding_projection (L336-378)
text_input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.int64, device=device)
weight_fp32 = torch.randn(1, hidden_size, vision_hidden_size, dtype=torch.float32, device=device)
w_fp4, w_scale, w_global = BlockWiseScalerNVFP4().quantize(weight_fp32)   # E2M1x2 + FP8 1x16 + FP32 global_decode
vision_token_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
for b in range(batch_size):
    vision_token_mask[b, torch.randperm(seq_len, device=device)[:min(num_vision_tokens, seq_len)]] = True
return {"text_input_ids": text_input_ids, ..., "vision_proj_weight_fp4": w_fp4,
        "vision_proj_weight_scale": w_scale, "vision_proj_weight_global_scale": w_global.item(), "vision_token_mask": vision_token_mask}
```
- **Rationale** `[已确认事实 / Fact]`: Combines three constraints default random cannot satisfy: (1) valid vocab IDs `[0, 151936)`, (2) exact NVFP4 nibble-packed weight + FP8 block scale + FP32 global decode scale coupling, and (3) exact per-row `vision_token_mask` cardinality matching `num_vision_tokens`.

### Example 3 (S4 / Q-C): `Quant/017_fp8_shared_expert_mlp` — Hybrid Unquantized BF16 + Precomputed Weight Scales
```python
# Simplified from Quant.parquet :: 017_fp8_shared_expert_mlp (L244-283)
x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
gate_w = torch.randn(intermediate_size, hidden_size, dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
gate_scales = BlockwiseScaler(BlockWise128x128).compute_scales(gate_w.T.to(torch.float32))
return {"x": x, "gate_proj_weight": gate_w, "gate_proj_weight_scales": gate_scales, ...}
```
- **Rationale** `[推导意图 / Inferred Intent]`: Separates static weight-scale calibration (`get_inputs`) from dynamic activation-scale computation and FP8 casting (`run`), while preserving exact correspondence between BF16 weights and their precomputed FP32 scales.

### Example 4 (S2 / Q-E): `Quant/031_nvfp4_grouped_query_attention_with_kv_repeat` — Default Heuristic Random for Dynamic NVFP4 Attention
```python
# No get_inputs() — generated entirely by src/sol_execbench/core/bench/io.py:287-294, 465-480
query_states = torch.randn((B, 40, S, 128), dtype=torch.bfloat16, device=device)       # _rand_tensor
key_states   = torch.randn((B,  8, S, 128), dtype=torch.bfloat16, device=device)       # _rand_tensor
value_states = torch.randn((B,  8, S, 128), dtype=torch.bfloat16, device=device)       # _rand_tensor
# _is_causal_attention_mask matches ("attention_mask", square last-2 dims [S, S]):
mask = torch.zeros((B, 1, S, S), dtype=torch.bfloat16, device=device)
mask[..., torch.triu(torch.ones(S, S, device=device), diagonal=1).bool()] = torch.finfo(torch.bfloat16).min
```
- **Rationale** `[已确认事实 / Fact]`: Demonstrates that `Quant` tasks without pre-quantized weights or integer indices can rely purely on SOL's heuristic random generator, letting `run()` perform all NVFP4 dynamic quantization internally.

### Example 5 (S5 — MoE): `L2/012_moe_expert_batched_execution_with_capacity_factor` — Unique Top-K Routing + Xavier Expert Weights
```python
# Simplified from L2.parquet :: 012_moe_expert_batched_execution_with_capacity_factor
selected_experts = torch.stack([torch.randperm(num_experts, device=device)[:k] for _ in range(num_tokens)])
routing_weights = F.softmax(torch.randn(num_tokens, k, dtype=dtype, device=device).float(), dim=-1).to(dtype)
expert_gate_weights = torch.randn(num_experts, hidden_size, moe_inter, dtype=dtype, device=device) / math.sqrt(hidden_size)
expert_down_weights = torch.randn(num_experts, moe_inter, hidden_size, dtype=dtype, device=device) / math.sqrt(moe_inter)
```
- **Rationale** `[已确认事实 / Fact]`: Enforces distinct in-bounds expert IDs per token, simplex-normalized routing weights, and `fan_in` scaling along dim 1 (note `_is_weight_matrix` would have mistakenly divided by `shape[-1] = moe_inter` for `[E, H, I]` transposed expert weights!).

### Example 6 (S5 — Varlen Attention): `L1/021_vision_cu_seqlens_variable_length_attention` — Variable-Length `cu_seqlens` Prefix Sums
```python
# Simplified from L1.parquet :: 021_vision_cu_seqlens_variable_length_attention
boundaries = torch.sort(torch.unique(torch.randint(1, total_seq_len, (num_seqs - 2,), device=device)))[0]
cu_seqlens = torch.cat([torch.tensor([0], device=device), boundaries, torch.tensor([total_seq_len], device=device)])
# ... midpoint-split fallback ensures len(cu_seqlens) == num_seqs and cu_seqlens[-1] == total_seq_len
```
- **Rationale** `[已确认事实 / Fact]`: Guarantees strictly increasing sequence offsets spanning `[0, total_seq_len]` with genuine variable sequence lengths (unlike `L2/014, 017, 018` which only generate uniform chunk splits).

### Example 7 (S6 — Backward Replay): `L2/056_language_model_decoder_prenorm_attention_ffn_residual_backward` — Full Forward Replay
```python
# Simplified from L2.parquet :: 056_language_model_decoder_prenorm_attention_ffn_residual_backward
with torch.no_grad():
    q_weight = (torch.randn(...) * (2.0 / hidden_size) ** 0.5).to(torch.bfloat16)
    cos, sin = compute_rope(seq_len, head_dim, rope_base=1e6)           # true trig cos^2 + sin^2 == 1
    residual = (torch.randn(B, S, H) * 0.02).to(torch.bfloat16)
    attn_input, variance1, norm1 = rms_norm(residual, input_ln_weight, eps)
    # ... runs QKV -> RoPE -> GQA -> causal softmax -> residual2 -> RMSNorm2 -> SwiGLU -> returns all 34 tensors
```
- **Rationale** `[已确认事实 / Fact]`: Eliminates mathematically impossible gradient combinations (e.g., negative `variance`, non-stochastic `attn_weights`, inconsistent `swiglu_output`) that would cause NaN/Inf or unrealistic numerical cancellations in backward kernels.

### Example 8 (S8 — Hybrid Trace + Random): `FlashInfer-Bench/014` (Paged KV) & `FlashInfer-Bench/020` (FP8 MoE)
```json
// FlashInfer-Bench/014_gqa_paged_prefill_causal_h32_kv4_d128_ps1 (workload[0].inputs):
{"q": {"type": "random"}, "k_cache": {"type": "random"}, "v_cache": {"type": "random"},
 "qo_indptr": {"type": "safetensors", "path": "..._5a85fa32...safetensors", "tensor_key": "qo_indptr"},
 "kv_indptr": {"type": "safetensors", "path": "..._5a85fa32...safetensors", "tensor_key": "kv_indptr"},
 "kv_indices": {"type": "safetensors", "path": "..._5a85fa32...safetensors", "tensor_key": "kv_indices"},
 "sm_scale": {"type": "scalar", "value": 0.08838834764831843}}
```
- **Rationale & Contrast** `[已确认事实 / Fact]`: Captures authentic production serving topology (ragged sequence lengths, fragmented KV page tables, and in `020` skewed MoE routing logits) without storing gigabytes of dense activation/weight checkpoints. However, in `020`, delegating FP8 weights and FP32 block scales to default `random` backfires by creating uncalibrated, half-negative scales.

---

## 6. SOL's Design Principles, Evidence Basis, and Limitations / Blind Spots

### Design Principles Observed `[已确认事实 / Fact]` & `[推导意图 / Inferred Intent]`
1. **Minimize storage & preserve reproducibility via on-the-fly synthetic generation**: 226/235 problems carry zero binary tensor artifacts; inputs are generated fresh per correctness round from compact JSON/Python specs.
2. **Enforce structural legality via custom generators, statistical convenience via name heuristics**: Structural invariants (indices, prefix sums, coupled quant codes/scales, backward saved intermediates) live in `custom_inputs_entrypoint`, while common float patterns (`1/sqrt(fan_in)` weights, norm ones/zeros, causal masks) are centralized in `io.py` heuristics.
3. **Always float-then-quantize for quantized custom tasks**: Rather than inventing synthetic distributions over low-bit codes and scales directly, SOL quantizes Gaussian floats through the exact reference quantizer to preserve format legality.
4. **Real traces only where topology governs performance (`FlashInfer-Bench`)**: Paged KV fragmentation and MoE routing skew are imported via `safetensors`, while dense values remain random.

### Critical Limitations & Blind Spots (Why SOL's Approach Is NOT Optimal for Quant-Bench) `[已确认事实 / Fact]` & `[局限/未验证假设 / Unverified Hypothesis]`

1. **Zero Non-Gaussian / Outlier / Corner-Case Distribution Coverage** `[已确认事实 / Fact]`:
   - Every continuous input across all 33 Quant tasks is isotropic $N(0, 1)$ (optionally scaled by a constant). Real LLM activations (especially SwiGLU `down_proj` inputs and post-attention activations) exhibit heavy tails, channel-wise outliers, and massive token spikes; real progressive group-quantized weights (like QServe W4A8 G128) exhibit quantized discrete scale/zero-point distributions and non-uniform INT4 code utilization.
   - Pure Gaussian generation never stresses: zero-blocks (where SOL's own `BlockWiseScalerNVFP4` has an unused `E4M3FN_MIN_POS` guard!), subnormal/underflow scales, saturation clipping, asymmetric integer zero-point wraparound, or outlier-induced precision loss.
2. **Fragile Name-Based Heuristics Cause Silent Data Corruption** `[已确认事实 / Fact]`:
   - Matching by substring/exact name without checking tensor rank or operator semantics silently corrupted **8/8 FlashInfer-Bench GEMM tasks** (`A` -> strictly negative SSM decay `uniform(-1, -0.001)`), **`L2/069`** (`9216×1536` `norm1_weight` -> all 1s), **`L1/046`** (pre-softmax logits `attn_weights` -> softmax-of-softmax), **`FlashInfer-Bench/020`** (half-negative uncoupled FP8 scales), and **`io.py`'s `_rand_tensor` FP4 shape-halving bug**.
   - **Lesson for Quant-Bench**: Never rely on implicit name-guessing heuristics for quantized inputs, scales, or zero-points; make every tensor's generation contract explicit and validated (shape, dtype, value domain, and inter-tensor invariants).
3. **Schema Rigidity & Lack of Input Provenance / Distribution Metadata** `[已确认事实 / Fact]`:
   - `Workload._validate_inputs` forbids mixing `custom` and `scalar`/`safetensors`/`random`, forcing custom generators to hardcode scalars (`rms_norm_eps`, `routed_scaling_factor`, `use_shared_kv=False`) inside Python code instead of exposing them declaratively in `workload.jsonl`.
   - `workload.jsonl` has **zero fields** for recording distribution family, scale/outlier parameters, data provenance (synthetic vs. real checkpoint vs. empirical), or correctness-vs-performance workload roles — so all 16 workloads per Quant task vary only shapes.
4. **Missing Validation on `custom_inputs_entrypoint` Outputs & Order-Dependent RNG** `[已确认事实 / Fact]`:
   - `gen_inputs()` validates shapes/dtypes for `SafetensorsInput`, but performs **zero shape/dtype/finiteness validation** on tensors returned by `custom_inputs_fn` (and silently calls & discards `custom_inputs_fn` on the 6 miswired L2 tasks).
   - Seeding once globally (`eval_driver.py:374`) instead of deterministically per `(workload_uuid, round_idx)` makes test inputs dependent on workload execution order and early failures, while deterministic custom generators (`Quant/014`, `g.manual_seed(42)`) defeat multi-round testing.
5. **Uncalibrated Flat Tolerance & Absence of Max-Error Cap on Quant** `[已确认事实 / Fact]`:
   - All 518 Quant workloads share `atol=0.005, rtol=0.02, required_matched_ratio=0.99, max_error_cap=None`, allowing up to 1% of elements to have arbitrarily large errors (potentially missing an entire corrupted weight group, broken zero-point sign extension, or bad output channel!) and even applying a 99% float-style matched ratio to discrete `int64` `topk_idx` outputs.
6. **Asymmetric Integer Quantization Completely Unrepresented** `[已确认事实 / Fact]`:
   - All 33 SOL Quant tasks are symmetric floating-point quantization (`FP8 E4M3FN` or `NVFP4 E2M1`). SOL has **zero** precedents for multi-level integer quantization with packed nibbles, byte-swizzled layouts, and transformed negative zero-points like QServe W4A8 G128 (`W8 = (q - z) * s2`, `offset = (-z * s2) mod 256`), where direct random bytes are illegal and float-then-quantize vs. constrained logical generation + real-checkpoint validation must be carefully evaluated.
