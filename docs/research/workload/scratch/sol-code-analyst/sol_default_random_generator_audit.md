# SOL-ExecBench Default Random Input Generator & Evaluation I/O Audit

**Pinned Provenance** `[已确认事实 / Fact]`
- **Repository**: `NVIDIA/SOL-ExecBench` at commit `a9fa0804c793d438e70850c33fe34426e66d53dd` (local clone `/tmp/quant-audit.LIOiLYhx/s`).
- **Primary Files Audited**:
  - `src/sol_execbench/core/bench/io.py` (L1–716)
  - `src/sol_execbench/core/data/workload.py` (L1–143)
  - `src/sol_execbench/core/data/definition.py` (L81–280, L446–575)
  - `src/sol_execbench/core/data/dtypes.py` (L27–109)
  - `src/sol_execbench/core/bench/correctness.py` (L29–35, L91–149)
  - `src/sol_execbench/core/bench/config/benchmark_config.py` (L23–40)
  - `src/sol_execbench/core/bench/timing.py` (L281–361)
  - `src/sol_execbench/driver/templates/eval_driver.py` (L374–657)
  - `tests/sol_execbench/core/bench/test_io.py` (L50–361)
  - `docs/workload.md` & `docs/definition.md`
- **Cross-Check Corpus**: All 235 tasks in `nvidia/SOL-ExecBench` revision `63699402f003496acc3af4eb534a5304a8ac1ea9` (`L1`, `L2`, `Quant`, `FlashInfer-Bench`).

---

## 1. End-to-End Input Dispatch Architecture

`[已确认事实 / Fact]` Input creation is orchestrated by `gen_inputs()` in `src/sol_execbench/core/bench/io.py:412-481`, invoked inside the 10-round correctness loop in `src/sol_execbench/driver/templates/eval_driver.py:422-431`.

### Dispatch Flow (`io.py:428-481`)
1. **Unconditional Custom Factory Call (`io.py:434-439`)**:
   ```python
   if custom_inputs_fn is not None:
       axes_and_scalars = {
           **definition.get_resolved_axes_values(workload.axes),
           **workload.get_scalar_inputs(),
       }
       custom_tensors = custom_inputs_fn(axes_and_scalars, dev)
   ```
   - `eval_driver.py:417` resolves `_custom_inputs_fn = ref_namespace.get(definition.custom_inputs_entrypoint)`.
   - **Critical quirk** `[已确认事实 / Fact]`: `gen_inputs()` calls `custom_inputs_fn` **whenever `definition.custom_inputs_entrypoint` is non-null**, even if `workload.inputs` contains zero `CustomInput` entries! In the pinned dataset, **6 L2 tasks** (`015`, `033`, `055`, `057`, `069`, `078`) set `custom_inputs_entrypoint = "get_inputs"` while declaring `random`/`scalar` workload inputs — meaning `eval_driver` executes `get_inputs()` 10 times per workload and **silently discards its output** (wasting memory/RNG state and bypassing the custom init the author wrote!).
2. **Per-Input Dispatch Loop (`io.py:441-480`)** (in `definition.inputs` order):
   - `SafetensorsInput` (`io.py:444-450`): Copies pinned CPU tensor from `load_safetensors()` (`io.py:352-406`, which enforces exact shape and dtype match) to `dev`.
   - `ScalarInput` (`io.py:451-452`): Appends raw Python scalar `workload.inputs[name].value`.
   - `CustomInput` (`io.py:453-464`): Extracts `custom_tensors[name]`; if `torch.Tensor`, moves to `dev`, else passes scalar through directly. **No shape or dtype validation is performed on `custom_tensors[name]`** inside `gen_inputs()`!
   - `RandomInput` / fallback (`io.py:465-480`):
     - If `shape is None` (scalar spec without `ScalarInput`): `_rand_tensor((), dtype, dev).item()`.
     - Else: tries `_generate_heuristic_tensor(name, tuple(shape), dtype, dev, spec.description)` (`io.py:471-473`); if it returns `None`, falls back to `_rand_tensor(shape, dtype, dev)` (`io.py:474-475`).
     - Post-heuristic hook (`io.py:477-478`): `if is_sampling_operation(definition) and name == "probs": value = torch.softmax(value, dim=-1)`.

### Schema & Documentation Discrepancies `[已确认事实 / Fact]`
- **All-or-nothing `CustomInput` rule vs. docs**: `Workload._validate_inputs` (`src/sol_execbench/core/data/workload.py:120-136`) **forbids** mixing `CustomInput` with any non-`CustomInput` (`random`, `scalar`, `safetensors`), raising `ValueError`. Yet `docs/workload.md:155-167` and `docs/definition.md:148, 168` explicitly show mixed `random` + `custom` MoE examples! This schema constraint explains why every custom Quant/L1/L2 task has to bundle scalar constants (like `rms_norm_eps = 1e-6`, `routed_scaling_factor = 2.5`) inside `get_inputs()`.
- **`constraints` field dropped**: `docs/definition.md:30, 237` documents `Definition.constraints`, and test sample `tests/sol_execbench/samples/gqa_paged_decode/definition.json:37-40` contains it, but `Definition` (`src/sol_execbench/core/data/definition.py:136-168`) has **no `constraints` field** (`BaseModel` ignores extra fields).
- **`op_type` missing from HF Parquet**: `is_sampling_operation(definition)` (`io.py:144-145`) checks `getattr(definition, "op_type", None) == "sampling"`, and `definition.py:147` defines `op_type: Optional[NonEmptyString] = None`. However, **none of the 4 Parquet files** in `nvidia/SOL-ExecBench` revision `63699402f003496acc3af4eb534a5304a8ac1ea9` contain an `op_type` column (and `scripts/download_solexecbench.py:24-36` does not emit `op_type`). Therefore, the `probs` softmax post-hook in `io.py:477-478` is **unreachable** on the public dataset.

---

## 2. Dtype-Specific Fallback Generator: `_rand_tensor()` (`io.py:110-138`)

`[已确认事实 / Fact]` When no heuristic matches (or for all non-float / FP8 / FP4 dtypes), `gen_inputs()` calls `_rand_tensor(shape, dtype, device)`:

| `DType` (`definition.py:89-113`) | Torch Dtype (`dtypes.py:61-75`) | Exact Behavior in `_rand_tensor` (`io.py:113-138`) | Notes / Bugs |
|---|---|---|---|
| `float32`, `float16`, `bfloat16` | `torch.float32`, `float16`, `bfloat16` | `torch.randn(shape, dtype=dtype, device=device)` | Standard $N(0, 1)$, unbounded |
| `float64` | `torch.float64` | **NOT HANDLED** -> raises `ValueError("Unsupported random dtype: torch.float64")`! | **Bug**: declared in `DType` & `dtypes.py:62` but missing from `io.py:113` tuple (only works if matched by a heuristic) |
| `float8_e4m3fn`, `float8_e5m2` | `torch.float8_e4m3fn`, `float8_e5m2` | `torch.randn(shape, dtype=torch.float32, device=device).clamp_(-2.0, 2.0).to(dtype)` | Hard-clamped to `[-2.0, 2.0]` (never reaches E4M3 max `448` or E5M2 max `57344`); **skips all name heuristics** (`io.py:278`) |
| `float4_e2m1`, `float4_e2m1fn_x2` | Both map to `torch.float4_e2m1fn_x2` (`dtypes.py:68-69`) | `_cast_to_fp4x2(torch.randn(shape, dtype=torch.float32, device=device))` (`io.py:36-69, 120-121`) | **Shape-halving bug**: `_cast_to_fp4x2` packs 2 values/byte (`[..., ::2] + [..., 1::2]*16`), returning `(..., shape[-1]//2)` instead of `shape`! Never tested in `TestRandTensor` (`test_io.py:50-94`) |
| `bool` | `torch.bool` | `torch.randint(0, 2, shape, dtype=torch.bool, device=device)` | Uniform 50/50 `{False, True}` |
| `int8` | `torch.int8` | `torch.randint(-128, 128, shape, device=device, dtype=torch.int8)` | Full signed `[-128, 127]` uniform |
| `int16`, `int32`, `int64` | `torch.int16`, `int32`, `int64` | `torch.randint(-1024, 1024, shape, device=device, dtype=dtype)` | **Index-unsafe**: half of values are negative (`[-1024, -1]`) and max is `1023` regardless of vocab/expert/seq axis bounds! |
| `uint8` / `uint16` / `uint32` / `uint64` | Not in `DType` or `dtypes.py` (`is_dtype_integer` includes them at `dtypes.py:98-101`) | Unsupported in schema | Packed unsigned formats cannot use `uint8` directly in `Definition` |

### `_cast_to_fp4x2()` Details (`io.py:36-69`)
`[已确认事实 / Fact]` Implements exact E2M1 round-to-nearest-even (RNE) bucketization onto the 16 FP4 codes (`0..7` positive `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, `8..15` negative `{-0, -0.5, ..., -6}`), saturating `> 5.0` to code `7` (`+6.0`) and `< -5.0` to code `15` (`-6.0`), packing even columns into low nibble `[3:0]` and odd columns into high nibble `[7:4]`. Notice that unlike `BlockWiseScalerNVFP4`, `_rand_tensor` produces **unscaled** FP4 values from `N(0, 1)` (almost never saturating `±6`) with **no coupled scale factors** and **halves the last axis of `shape`**.

---

## 3. Name-, Shape-, and Description-Based Heuristics (`_generate_heuristic_tensor`, `io.py:148-330`)

`[已确认事实 / Fact]` `_generate_heuristic_tensor(name, shape, dtype, device, description=None)` first enforces two **early-exit gates**:
1. `if not dtype.is_floating_point: return None` (`io.py:273-274`) — **no integer or bool tensor ever gets a heuristic**.
2. `if dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float4_e2m1fn_x2): return None` (`io.py:278-279`) — **no FP8 or FP4 tensor ever gets a heuristic** (comment notes PyTorch does not support `randn`/`ones`/`uniform_` directly on FP8/FP4).

For `float32`, `float16`, `bfloat16` (and `float64`), heuristics execute in the following **strict priority order** (first match wins):

| Priority | Matcher Function (`io.py` lines) | Exact Match Condition | Generated Tensor Formula | Hits Across 235 Tasks |
|---:|---|---|---|---:|
| 1 | `_is_norm_weight` (`L168-178`) | `name == "norm_weight"` OR (`name.endswith("_weight")` and prefix ends with `("_norm", "_layernorm", "layernorm")` or digit-stripped prefix ends with `("norm", "layernorm")`) | `torch.ones(shape, dtype, device)` | **77** |
| 2 | `_is_norm_bias` (`L181-191`) | Same pattern with `_bias` / `norm_bias` | `torch.zeros(shape, dtype, device)` | **38** |
| 3 | `_is_causal_attention_mask` (`L194-207`) | `len(shape) >= 2 and shape[-1] == shape[-2]` AND (`name in ("attention_mask", "causal_mask")` OR (`"attention mask"` and `"causal"` in `desc.lower()`)) | `zeros(shape)` with upper triangle (`diagonal=1`) set to `torch.finfo(dtype).min` | **8** |
| 4 | `_is_binary_mask` (`L210-227`) | `name in ("x_mask", "text_mask", "aspect_ratio_mask", "drop_mask", "attention_mask")` OR (`name.endswith("_mask")` and `desc` mentions `"binary"`, `"{0, 1}"`, `"0 or 1"`, `"1.0 for valid"`, or `"0.0 for masked"`) | `torch.randint(0, 2, shape, device).to(dtype)` | **2** |
| 5 | `_is_rope_cos_sin` (`L230-231`) | `name in ("cos", "sin", "cos_cached", "sin_cached", "rope_cos", "rope_sin")` | `t = randn(shape, fp32).clamp_(-pi, pi)`; `cos(t).to(dtype)` or `sin(t).to(dtype)` | **30** (15 pairs) |
| 6 | `_is_positive_tensor` (`L234-243`) | `name` or digit-stripped `name` is in `("rstd", "std", "variance", "var")` or ends with `_rstd`, `_std`, `_variance`, `_var` (note: `description` parameter is accepted but **unused**!) | `torch.randn(shape, dtype, device).abs() + 0.1` | **7** |
| 7 | `_is_ssm_decay` (`L246-247`) | `name in ("A", "A_log", "A_cumsum", "g")` | `A_cumsum`: `uniform(-0.1, 0).cumsum(-1)`; `A_log`: `uniform(-5, -1)`; `A`: `uniform(-1, -0.001)`; `g`: `uniform(-5, 0)` | **13** |
| 8 | `_is_softmax_output` (`L250-259`) | `name in ("attn_weights", "attention_weights", "routing_weights")` OR (`"softmax"` and `"output"` in `desc.lower()`) | `torch.softmax(torch.randn(shape, fp32, device), dim=-1).to(dtype)` | **8** |
| 9 | `_is_weight_matrix` (`L148-165`) | `len(shape) >= 2` AND (`name == "weight"` or ends with `_weight`, `_weights`, `_proj`, `_projs`, `_proj_weight`, `_proj_weights`, `_weight_matrix`, optionally with trailing digits) | `torch.randn(shape, dtype, device) / math.sqrt(shape[-1])` (`fan_in = shape[-1]`) | **381** |

### Verified Real-World Misclassifications & Blind Spots on the 235-Task Corpus `[已确认事实 / Fact]`

Testing the exact `io.py` matchers against every `random` input across all 235 tasks in revision `63699402f003496acc3af4eb534a5304a8ac1ea9` uncovered **six concrete failures**:

1. **GEMM Matrix `A` Misclassified as SSM Decay (8 / 8 FlashInfer-Bench GEMM tasks)**:
   - `FlashInfer-Bench/004_gemm_n128_k2048` through `011_gemm_n28672_k4096` all define `run(A, B)` with `A: [M, K] float16`, `B: [N, K] float16`.
   - Because `_is_ssm_decay("A")` (`io.py:247`) checks only the literal string `"A"` (ignoring `op_type`, rank, and description), **every single GEMM's left matrix `A` is generated as `uniform(-1.0, -0.001)` (strictly negative, mean `-0.5`)**, while `B` falls through to `randn(0, 1)`!
2. **2D Modulation Linear Projection Misclassified as 1D Norm Weight (`L2/069_joint_transformer_block_residual_path`)**:
   - `norm1_weight` has 2D shape `[mod_dim_6x, inner_dim] = [9216, 1536]`. Its author even wrote a `get_inputs()` with the explicit comment `# Modulation projection weights (NOT norm weights — they project temb to 6*dim)` (`xavier(6*dim, dim)`).
   - Because `L2/069`'s workloads were left as `{"type": "random"}` (despite `custom_inputs_entrypoint = "get_inputs"`), `io.py:281` runs `_is_norm_weight("norm1_weight")` (which does **not** check `len(shape) == 1`!) before `_is_weight_matrix`, filling a `9216 × 1536` projection matrix with **all 1.0s**!
3. **Pre-Softmax Attention Logits Misclassified as Post-Softmax Probabilities (`L1/046_attention_softmax_with_softcapping_and_dropout`)**:
   - `L1/046` takes pre-softmax logits named `attn_weights` (docstring: `"Attention logits of shape (B, H, Sq, Sk)"`), divides by `SOFTCAP = 50.0`, applies `tanh`, and runs `F.softmax`.
   - `_is_softmax_output("attn_weights")` (`io.py:251`) applies `softmax` **during input generation**, feeding tiny `(0, 1)` probabilities into `/ 50.0 -> tanh -> softmax` (testing softmax-of-softmax and never exercising `tanh` saturation!).
4. **Independent `cos` and `sin` Violating $\cos^2 + \sin^2 = 1$ (15 random tasks, 30 tensors)**:
   - `_is_rope_cos_sin` (`io.py:299-306`) is stateless per tensor: it draws an independent `t = randn().clamp(-pi, pi)` for `cos` and a **different** `t'` for `sin`, breaking orthogonality/norm-preservation of rotary embeddings.
5. **Uncoupled, Half-Negative FP32 Scales Paired with `[-2, 2]`-Clamped FP8 Codes (`FlashInfer-Bench/020`)**:
   - In `FlashInfer-Bench/020_moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048`, `hidden_states`, `gemm1_weights`, `gemm2_weights` (`float8_e4m3fn`) hit `_rand_tensor` (`randn.clamp(-2, 2)`), while `hidden_states_scale`, `gemm1_weights_scale`, `gemm2_weights_scale` (`float32`) match **no** heuristic and get raw `torch.randn` (**50% negative scales**, completely uncorrelated with FP8 magnitudes!).
6. **Negative Random `int64` `position_ids` (`L2/059_decoder_layer_full_block`) & Signed `routing_weight` (`Quant/004`)**:
   - `L2/059` leaves `position_ids` (`int64`, `[B, S]`) as `random`, receiving `randint(-1024, 1024)` (negative token positions!). It avoids crashing only because `run()` casts `position_ids.float()` for `inv_freq @ position_ids` rather than indexing an embedding table.
   - `Quant/004` leaves `routing_weight` (`[num_tokens, 1]`, singular) as `random`, hitting `_is_weight_matrix` with `fan_in=1` (producing signed `N(0, 1)` routing weights instead of non-negative softmax probabilities).
7. **2D+ Conv Weights Over-Scaled or Under-Scaled by `shape[-1]`** `[已确认事实 / Fact]`:
   - `_is_weight_matrix` (`io.py:326-328`) always divides by `math.sqrt(shape[-1])`. For 2D Linear weights `[N, K]`, `shape[-1] = K = fan_in` is exact. For 3D Conv1d `[C_out, C_in, K]` or 4D Conv2d `[C_out, C_in, Kh, Kw]`, `shape[-1]` is only kernel width `Kw` (e.g., `3`), ignoring `C_in * Kh` — which is why several conv-heavy L2 tasks (`015`, `033`, `055`, `057`, `078`) attempted to write custom `kaiming_conv` `get_inputs()` (though their workloads remained `random`!).

---

## 4. Seed Management, Multi-Round Freshness, and Timing Pool Semantics

`[已确认事实 / Fact]` Audited from `benchmark_config.py`, `correctness.py`, `eval_driver.py`, `timing.py`, and `io.py`:

1. **Single Global Seed Before Workload Loop (`eval_driver.py:374`, `benchmark_config.py:34`, `correctness.py:29-34`)**:
   - `BenchmarkConfig.seed` defaults to `200`.
   - `set_seed(bench_config.seed)` sets Python `random.seed(200)`, `torch.manual_seed(200)`, and `torch.cuda.manual_seed_all(200)` **once** before iterating over `for _workload in workloads:`.
   - **Order-dependent reproducibility flaw** `[已确认事实 / Fact]`: Because RNG is **not** re-seeded per `(workload.uuid, round_idx)`, the exact inputs generated for workload $k$ depend on how many random draws were consumed by workloads $0 \dots k-1$ (and change if any earlier workload fails on round $r < 9$ and `break`s out of the 10-round loop!).
2. **10 Correctness Rounds with Fresh Inputs (`eval_driver.py:422-575`)**:
   - Each workload runs `for _round in range(10):` calling `gen_inputs(...)` fresh on every round to detect state-caching and input-dependent numerical bugs.
   - Structural checks (integrity, active thread snapshot, lazy outputs, shape/dtype) run on **round 0 only** (`eval_driver.py:510-544`); numerical error check (`compute_error_stats`) runs on **every round** (`L546-575`), retaining the worst `max_absolute_error` (or NaN/Inf) across rounds.
   - **Self-defeating exceptions in dataset** `[已确认事实 / Fact]`: Custom generators that are purely deterministic (`Quant/014` `position_ids = arange(seq_len)`) or hardcode a local `g.manual_seed(42)` (`L2/015, 033, 057, 069, 078`, if ever activated) produce **identical inputs across all 10 rounds**, nullifying the multi-round fresh-input check.
3. **Timing Reuses Only Round-9 Inputs via `ShiftingMemoryPoolAllocator` (`eval_driver.py:589-633`, `timing.py:327-357`, `io.py:559-716`)**:
   - After passing 10 correctness rounds, `time_runnable()` receives `_inputs` from **round 9** (`_inputs` is NOT regenerated during timing).
   - `ShiftingMemoryPoolAllocator` pre-allocates a flat buffer of size `storage_span + sum(shifts)` per tensor and copies the identical source tensor data to a new 256-byte-aligned offset (`shift ∈ [256, 2048]` bytes, seeded by `bench_config.seed=200`) on each of `warmup + rep (+1 for CUPTI discovery)` iterations, rebasing storage via DLPack (with raw pointer fallback `_rebase_tensor_storage` at `io.py:86-107` for FP8/FP4 dtypes rejected by older DLPack!).
   - **Broadcast-stride preservation (`io.py:632-645`)**: Preserves stride-0 views (from `.expand()`), copying only `storage_span` physical elements. Negative strides (e.g., `.flip()`) are materialized contiguous up front (`io.py:650-651`).
   - **Implication for Quant-Bench** `[推导意图 / Inferred Intent]` + `[局限/未验证假设 / Unverified Hypothesis]`: Shifting pointers with identical underlying numerical contents defeats address-based memoization, while keeping VRAM near $1\times$ input size. However, for data-dependent kernels (e.g., sparse MoE routing or zero-skipping quantization kernels), timing on a single round-9 realization cannot measure variance across input distributions unless distinct workloads carry distinct distributions.
