# B. 生产实现、测试与规范如何对待量化数值（一手来源调研）

日期：2026-11-22。范围：只读调研，用 curl 读 raw.githubusercontent.com，用 `gh api` / `gh search code` 只读搜索。所有代码引用都固定到抓取当天的 commit。

**四层证据分开写，不能互相顶替**：(i) 规范；(ii) 某一个 kernel 实现；(iii) 测试容差；(iv) 部署和模型质量要求。标记含义：**VERIFIED** 表示本轮亲自读到了原文；**PARTLY** 表示读到了一部分，其余靠推断；**UNVERIFIED** 表示没读到；**WRONG** 表示原说法与源码不符。

本轮固定的 commit：

| 仓库 | commit |
|---|---|
| mit-han-lab/omniserve | `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` |
| vllm-project/vllm | `2e738227cb06edfc3a0325ff295dfda8a7d0d27b`（main，2026-11-22） |
| NVIDIA/TensorRT-LLM | `d801d1ea4449e9e2931bafc7738d185513ff809d`（main） |
| sgl-project/sglang | `448764da636a8500015f461afbb91e3d2d23c94f`（main） |
| pytorch/ao | `6eb4c0010ad82db7b4a876a9c4d0ce0d1d34f792`（main） |

术语：**RNE** 指 round-to-nearest-even，恰在 .5 时取偶数；**RHAZ** 指 round-half-away-from-zero，恰在 .5 时远离 0，也就是 C 的 `roundf`；`cvt.rni` 是 PTX 中"舍入到最近整数、tie 取偶"的转换指令。

---

## 1. 动态 per-token 对称 INT8 激活量化（W8A8 / W4A8）

### 1.1 对比表

| 实现 | 量化商的算法 | 舍入方式 | clamp | scale 存储 dtype | 零行 / epsilon | 测试容差 | 证据 |
|---|---|---|---|---|---|---|---|
| QServe/OmniServe `quant_kernel` | `tmp_scale = 127.0f / s_amax`，再算 `x * tmp_scale`（先求倒数，再乘） | `cvt.rni.sat.s8.f32`（RNE） | sat 到 [-128,127]；实际最大约为 ±127 | **FP16**：`__float2half_rn(amax/127.0f)` | 没有 epsilon。零行时 `127/0=inf`，`0*inf=NaN`，`cvt` 把 NaN 转成 0（这是 PTX 的 NaN→0 规则，见 §6，属推断） | 仓库里没找到对应单元测试（UNVERIFIED） | VERIFIED |
| vLLM `dynamic_scaled_int8_quant_kernel` | `inv_s = 127.f / absmax`，再算 `src * inv_s` | CUDA 用 `cvt.rni.sat.s8.f32`；ROCm 用 `std::nearbyint` 加手写 clamp | [-128,127] | FP32：`absmax / 127.f` | `absmax==0` 时令 `inv_s=0` | **codes 允许 atol=1**；scales 用 assert_close 默认值 | VERIFIED |
| vLLM `static_scaled_int8_quant_kernel` | `src / scale`（真除法） | 同上 | 同上 | FP32（输入） | — | codes 允许 atol=1 | VERIFIED |
| TensorRT-LLM `perTokenQuantization` | `scaleOrigQuant = MAX_QUANT_VAL / rowMax`，再算 `val *= scaleOrigQuant`（先求倒数，再乘） | `cvt.rni.sat.s8.f32` | sat；另有可选的输入 clamp | FP32：`rowMax / MAX_QUANT_VAL` | `localMax2` 初值为 `T(1e-6f)`，相当于下界 | 本轮没核对 | VERIFIED（kernel） |
| SGLang `_per_token_quant_int8`（Triton，CUDA 路径） | `x * (127 / absmax)` | **`libdevice.round`，即 `__nv_roundf`，是 RHAZ 而不是 RNE** | 没有显式 clamp | 默认 FP32（`scale_dtype` 参数可改） | `absmax = max(amax, 1e-10)` | XPU 测试：`max|q-ref|≤1` 且 ≥99.9% 完全相等，ref 也用 RHAZ | VERIFIED |
| SGLang 同一函数的 CPU 分支 | `x_f * (127.0 / absmax)` | `torch.round`（RNE） | 没有 clamp | 同上 | clamp(min=1e-10) | — | VERIFIED |
| torchao `Int8Tensor.from_hp`（`Int8DynamicActivationInt8WeightConfig` v2） | `input * (1.0 / scale)` | `torch.round`（RNE） | [-128,127] | FP32 | `eps = finfo(float32).eps` 作为 scale 下界 | 本轮没核对 | VERIFIED（primitives），PARTLY（激活路径是否同样走 from_hp） |
| torchao 的 scale 定义 | **`scale = amax / 127.5`**：SYMMETRIC 映射用 `(quant_max-quant_min)/2`，int8 下是 `(127-(-128))/2` | — | amax 那个元素的商是 127.5，RNE 得 128，再 clamp 到 127 | — | — | — | VERIFIED |

### 1.2 关键原文

**QServe / OmniServe** `kernels/csrc/fused_kernels.cu` L58–93（[链接](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_kernels.cu#L58-L93)）。scale 在 L79，倒数在 L83：
```cpp
scale[token_idx] = __float2half_rn(block_amax_val / 127.0f);
...
float tmp_scale = 127.0f / s_amax;
output[...] = float_to_int8_rn(((float)input[...]) * tmp_scale);
```
`kernels/csrc/utils.cuh` L79–84：`asm volatile("cvt.rni.sat.s8.f32 %0, %1;" ...)`。同一个 kernel 的非 per-token 分支用的是 `/ __half2float(scale)`，即真除法。所以**同一个文件里两种写法都有**。

**vLLM** `csrc/quantization/w8a8/int8/scaled_quant.cu`（[链接](https://github.com/vllm-project/vllm/blob/2e738227cb06edfc3a0325ff295dfda8a7d0d27b/csrc/quantization/w8a8/int8/scaled_quant.cu#L143-L178)）：
```cpp
scale_out[blockIdx.x] = absmax / 127.f;                      // L167
float inv_s = (absmax == 0.f) ? 0.f : 127.f / absmax;         // L171
dst = float_to_int8_rn(static_cast<float>(src) * inv_s);      // L176
```
static 路径 L115 用 `float_to_int8_rn(static_cast<float>(src) / scale)`；azp 路径 L128/L252 用 `1.0f / scale` 先求倒数再乘。ROCm 分支 L17 的注释写着 "To match the rounding mode of CUDA, we use nearbyint."，可见作者**有意让两个平台的 tie 规则一致**（都是 RNE），但没有追求商的计算方式一致。

**vLLM 测试**（核对 REVIEW §B.2 的那一条）`tests/kernels/quantization/test_int8_quant.py` L58–60（[链接](https://github.com/vllm-project/vllm/blob/2e738227cb06edfc3a0325ff295dfda8a7d0d27b/tests/kernels/quantization/test_int8_quant.py#L58-L60)）：
```python
torch.testing.assert_close(ops_scales, ref_scales)
# big atol to account for rounding errors
torch.testing.assert_close(ops_out, ref_out, atol=1, rtol=0.0)
```
另外，static 测试（L126–127）同样是 `atol=1`。asymmetric azp 测试（L97–100）对 azp 用 `atol=1`，对 codes 用 `atol=2`，注释是 "if AZP is off by 1, after rounding-to-even, the output may be off by 2"。

被比较的参考实现 `tests/kernels/quant_utils.py` L49–56（[链接](https://github.com/vllm-project/vllm/blob/2e738227cb06edfc3a0325ff295dfda8a7d0d27b/tests/kernels/quant_utils.py#L49-L56)）：
```python
scales = (x_token_max / qtype_max)[:, None]
iscales = as_float32_tensor(s_1 / scales)
torch_out = as_float32_tensor(x) * iscales      # then .round().clamp(-128,127)
```
参考实现走的是 `amax/127` → `1/scale` → 乘法，一共三次舍入；kernel 走的是 `127/amax` → 乘法，两次舍入。**两边的商的算法本来就不同，测试用 atol=1 吸收由此造成的 code 翻转。** 同一个文件 L40–42 对 FP8 的写法正好相反：
```python
# For fp8, in order to match the cuda kernel output, we have to do exactly
# the same operations as in the corresponding fp8 kernel to prevent
# rounding errors.
```
也就是说，vLLM 对 FP8 的参考实现选择逐运算复刻 kernel，对 INT8 则选择放宽到 ±1。scale 用的是 `assert_close` 的 float32 默认容差（rtol=1.3e-6，atol=1e-5，这是 PyTorch 文档里的默认值），不要求逐位相等。

**TensorRT-LLM** `cpp/tensorrt_llm/kernels/quantization.cuh`（[链接](https://github.com/NVIDIA/TensorRT-LLM/blob/d801d1ea4449e9e2931bafc7738d185513ff809d/cpp/tensorrt_llm/kernels/quantization.cuh#L222-L266)）：
```cpp
T2 localMax2 = cuda_cast<T2, T>(T(1e-6f));                                  // L222
scalePtr[blockIdx.x] = hasFp8MinScaling ? ... : (rowMax / MAX_QUANT_VAL);   // L251-252
float const scaleOrigQuant = hasFp8MinScaling ? ... : MAX_QUANT_VAL / rowMax; // L265-266
```
`quantizeAndStore` 里 L176–178 先做 `val2.x *= scaleOrigQuant`，再 `cuda_cast<QuantT>`。`common/cudaTypeUtils.cuh` L366–376 中 `cuda_cast<int8_t,float>` 用的是 `cvt.rni.sat.s8.f32`，float2 版本（L379–389）逐元素调用它。

**SGLang** `python/sglang/kernels/ops/quantization/int8_kernel.py` L43–51（[链接](https://github.com/sgl-project/sglang/blob/448764da636a8500015f461afbb91e3d2d23c94f/python/sglang/kernels/ops/quantization/int8_kernel.py#L43-L51)）：
```python
absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
scale_x = absmax / 127
x_q = x * (127 / absmax)      # then tl.extra.cuda.libdevice.round(x_q).to(tl.int8)
```
L64–65 的 CPU 分支用 `torch.round(x_f * (127.0 / absmax))`。**同一个函数在 CUDA 路径上是 RHAZ，在 CPU 路径上是 RNE，两者的 tie 行为不同**，属于 L3 级的离散选择差异，只在恰好落在 .5 时才会表现出来。L104–105 的注释还提到另一个 kernel 在 ROCm 上 "multiplies by 1 / scale and clamps int8 to -127"。

SGLang 测试 `test/registered/kernels/ops/quantization/test_per_token_quant_int8_xpu.py` L28–32（[链接](https://github.com/sgl-project/sglang/blob/448764da636a8500015f461afbb91e3d2d23c94f/test/registered/kernels/ops/quantization/test_per_token_quant_int8_xpu.py#L28-L32)）：
```python
ref = torch.sign(v) * torch.floor(v.abs() + 0.5)  # round half away from zero
self.assertLessEqual((q.float() - ref).abs().max().item(), 1.0)
self.assertGreaterEqual((q.float() == ref).float().mean().item(), 0.999)
```
这是一个"集合式 oracle"的先例：允许 ±1，同时要求至少 99.9% 的 code 完全一致。注意它只覆盖 XPU 这个测试文件，CUDA 路径的测试本轮没有找到。

**torchao**：`torchao/quantization/quantize_/workflows/int8/int8_tensor.py` L194–210（[链接](https://github.com/pytorch/ao/blob/6eb4c0010ad82db7b4a876a9c4d0ce0d1d34f792/torchao/quantization/quantize_/workflows/int8/int8_tensor.py#L194-L210)）用 `_DTYPE_TO_QVALUE_BOUNDS[torch.int8]`，即 (-128,127)（`quant_primitives.py` L130），并设 `eps=torch.finfo(torch.float32).eps`。`quant_primitives.py` L1492 写的是 `scale = max_val_pos / (float(quant_max - quant_min) / 2)`，代入 int8 范围就是 **amax/127.5**；L512–513 写的是 `_Round.apply(input * (1.0 / scale)) + zero_point`。

### 1.3 小结（只陈述上面读到的内容）

- **商的算法**：5 个生产实现的动态路径**都没有**用 `x / s` 去做正确舍入的除法。QServe、vLLM、TRT-LLM、SGLang 都用"`127/amax` 再乘"，torchao 用"`1/scale` 再乘"。正确舍入的 `RN(x/s)` 只出现在 vLLM 和 QServe 的 static 路径上（`x / scale`）。
- **scale 定义**：常见的是 amax/127；torchao 是 amax/127.5，并用 clamp 截掉 128。**这已经是 L3 级差异**：scale 不同，所有 code 都可能不同，不只是边界附近。
- **tie 规则**：多数是 RNE（`cvt.rni`、`nearbyint`、`torch.round`），SGLang 的 CUDA Triton 路径是 RHAZ。
- **scale dtype**：QServe 存 FP16，其余是 FP32。QServe 的 code 由未舍入的 FP32 amax 生成，解码却用舍入后的 FP16 scale。
- **零行处理**：各家都不同。vLLM 显式设 inv_s=0；TRT-LLM 初值 1e-6；SGLang 用 1e-10；torchao 用 float32 eps；QServe 不处理。
- **测试（第 iii 层）**：vLLM 对 int8 codes 允许 ±1（VERIFIED），对 asym 允许 ±2；SGLang XPU 测试允许 ±1 并要求 ≥99.9% 完全一致（VERIFIED）。这只是两个项目的测试习惯，**不能推广成"行业标准"**。

---

## 2. W4A16（AWQ / GPTQ / Marlin / exllamav2）

额外固定的 commit：IST-DASLab/marlin `1f25790bdd49fba53106164a24666dade68d7c90`，mit-han-lab/llm-awq `d6e797a42b9ef7778de8ee2352116e0f48a78d61`，turboderp-org/exllamav2 `7dc12af3a81f34ac3f27cd7602ed539b638933ca`。

### 2.1 对比表

| 实现 | 反量化公式（实际执行的浮点运算） | 精度 | zero 的形式 | 测试容差 | 证据 |
|---|---|---|---|---|---|
| IST-DASLab Marlin（原版） | 只支持对称量化：用 lop3 魔数把 nibble 变成 fp16，把 `-8` 融进 `SUB`/`ADD`，分组时再做 `__hmul2(frag_b, s)` | FP16 | 固定 zero=8 | `mean|C-C_ref| / mean|C_ref| < 0.001` | VERIFIED |
| vLLM Marlin，整数 zp，且 `dequant_skip_flop` 为真（例如 U4 + FP16） | `__hsub2(q, zp)`，再乘 scale，即 `(q−z)·s` | FP16/BF16 | 整数 zp | `mean|Δ|/mean|ref| < 0.04` | VERIFIED |
| vLLM Marlin，整数 zp，且 `dequant_skip_flop` 为假（例如 U8 + BF16） | 先 `frag_zp = __hmul2(zp, s)`，再算 `__hfma2(q, s, −RN(z·s))`，即 **q·s − z·s（scaled zero）** | 同上 | 整数 zp | 同上 | VERIFIED |
| vLLM Marlin repack（GPTQ→Marlin 布局） | 纯整数重排 | — | — | **`torch.testing.assert_close(marlin_q_w_1, marlin_q_w_2)`，整数默认要求精确相等** | VERIFIED |
| llm-awq `gemm_cuda_gen.cu` / `gemv_cuda.cu` | `scale * (q − z)`，在 FP32 里算后转 half | FP32 计算，FP16 存储 | 整数 zero（packed uint4） | 本轮没有找到 | VERIFIED（kernel） |
| vLLM `awq/gemm_kernels.cu` | `sub.f16x2`（q−z），再 `fma.rn.f16x2(·, s, 0)` | FP16 | 整数 zero | 没有核对 | VERIFIED（kernel） |
| exllamav2 `qdq_4.cuh` | 预先算好 `z1z16 = scale·(−1024−zero)`、`y1y16 = scale·y`（都用 `__hmul2`，FP16 舍入），再与带 1024 偏置的 q 做 fma，即 **q·s − z·s 形式** | FP16 | scaled zero | 没有核对 | PARTLY（读到了 prep 函数；最后那一步 fma 是根据变量名推断的） |
| AWQ 打包顺序 | `awq_pack` 用 `interleave = [0, 2, 4, 6, 1, 3, 5, 7]`；`gptq_pack` 用 `pack_rows`，即顺序打包 | — | — | — | VERIFIED（vLLM `quant_utils.py` L959–971） |

### 2.2 关键原文

- IST-DASLab Marlin `marlin/marlin_cuda_kernel.cu` L138：`// We want signed int4 outputs, hence we fuse the `-8` symmetric zero point directly into `SUB` and `ADD`.` L155–159 是 `scale()` 中的 `__hmul2(frag_b[0], s)`。`test.py` L67 是 `self.assertLess(torch.mean(torch.abs(C - C_ref)) / torch.mean(torch.abs(C_ref)), 0.001)`。[链接](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/test.py#L67)
- vLLM `csrc/quantization/marlin/marlin_template.h` L124 写 `frag_b[0] = __hfma2(frag_b[0], s2, __hneg2(zp2));`（`scale_and_sub`）；L136 写 `frag_b[0] = __hsub2(frag_b[0], zp);`（`sub_zp`）；L308–312 是 `dequant_skip_flop` 的选择条件；L998 写 `if (is_new_zp) frag_zp[j] = __hmul2(frag_zp[j], s2);`。[链接](https://github.com/vllm-project/vllm/blob/2e738227cb06edfc3a0325ff295dfda8a7d0d27b/csrc/quantization/marlin/marlin_template.h#L114-L138)
- vLLM `tests/kernels/quantization/test_marlin_gemm.py` L99–102 定义 `compute_max_diff = mean|out−ref| / mean|ref|`，L351–352 用 `assert max_diff < 0.04`；repack 测试 L155 用 `torch.testing.assert_close(marlin_q_w_1, marlin_q_w_2)`，对整数 dtype 默认 atol=rtol=0。[链接](https://github.com/vllm-project/vllm/blob/2e738227cb06edfc3a0325ff295dfda8a7d0d27b/tests/kernels/quantization/test_marlin_gemm.py#L140-L156)
- llm-awq `gemm_cuda_gen.cu` L158 写 `half dequantized_weight = __float2half(__half2float(scaling_factors_loaded) * (current_single_weight_fp - current_zeros));`。
- exllamav2 `qdq_4.cuh` L70–76 写 `half_uint16 z1(0xe400 | zero); // half(-1024.0f - zero)` 和 `z1z16[0] = __hmul2(scale2, __half2half2(z1.as_half));`。

### 2.3 小结

- **"同一个 AWQ/GPTQ 表示"在不同 kernel 里的反量化结果并不逐位相同**。`(q−z)·s` 只有一次舍入，因为 q−z 在 fp16 中是精确的；`q·s − RN(z·s)` 用 fma 实现，有两次舍入；llm-awq 在 FP32 里算完再转 half。差异是 L1 级（同一个函数，只差浮点舍入），**权重 code 本身没有变**。
- 各项目的测试（第 iii 层）对 GEMM 输出都采用**均值相对误差**：原版 Marlin 是 1e-3，vLLM Marlin 是 4e-2。
- **作为接口的表示，即 repack 后的整数权重，要求逐位相等**（vLLM repack 测试）。这条支持"接口边界"假设：packed checkpoint 或 layout 是要交给另一个组件消费的表示，所以必须精确；kernel 内部的反量化值则只要求输出满足宽松容差。
- 本轮没有核对 act-order / g_idx 的具体处理，也没有核对 AutoAWQ 自身的测试容差（UNVERIFIED）。

---

## 3. FP8 块缩放（DeepSeek-V3：激活按 1×128、权重按 128×128）

额外固定的 commit：deepseek-ai/DeepGEMM `5081f8513af57e61696de4f4f04b0e707ffb503e`。

### 3.1 对比表

| 实现 | scale | 量化商 | UE8M0（只取 2 的幂次） | 测试容差 | 证据 |
|---|---|---|---|---|---|
| DeepGEMM 测试用的 cast（`deep_gemm/utils/math.py`） | `amax.clamp(1e-4) / 448.0` | `x * (1.0 / sf)`，再 `.to(float8_e4m3fn)`，前面没有显式 clamp | `ceil_to_ue8m0`：对 FP32 位模式向上取到 2 的幂，**结果是精确的** | GEMM 输出：`calc_diff < 0.001`（FP8×FP8）、0.01（一边是 FP4）、0.02（两边都是 FP4）；layout/SF 打包：`torch.equal` | VERIFIED |
| vLLM `per_token_group_quant.cu` | `max(amax, eps) / max_8bit` | `inv_y = 1.0f / y_s`，再 `x * inv_y`，然后 clamp | `exp2f(ceilf(log2f(fmaxf(fabsf(y_s), 1e-10f))))`，走的是浮点数学函数，不是位运算 | 与 Triton 参考比：codes `allclose(atol=0.15, rtol=0.15)`，scale `atol=rtol=0.01` | VERIFIED |
| vLLM `dynamic_per_token_scaled_fp8_quant` | `fmaxf(amax/448, min_scaling_factor)` | **`val / scale`（真除法，`is_scale_inverted=false`）** | — | 参考实现**逐运算复刻 kernel**，测试用 `assert_close` 默认 float32 容差，对 FP8 code 实际上就是精确比较 | VERIFIED（kernel、测试）；PARTLY（这个 .cu 文件是否用 fast-math 编译：CMake 里只看到别的文件加了 `--use_fast_math`） |
| SGLang `fp8_kernel.py` 中的两个 Triton group-quant kernel | `max(amax, eps) / bit8_max` | 一个是 `y * (1.0 / y_s)`（L322–325）；另一个是 `y / y_s`（L372–376） | 后一个用 `tl.exp2(tl.ceil(tl.log2(tl.abs(y_s))))`；Python 侧的注释说要 "matching deep_gemm.ceil_to_ue8m0" | 本轮没核对 | VERIFIED |

### 3.2 关键原文

- DeepGEMM `deep_gemm/testing/numeric.py` L5–11（[链接](https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/deep_gemm/testing/numeric.py#L5-L11)）：
  ```python
  denominator = (x * x + y * y).sum()
  sim = 2 * (x * y).sum() / denominator
  return 1 - sim
  ```
  它衡量的是整体相似度，形式上近似 cosine 相似度但不完全相同，**不是逐元素容差**。阈值在 `tests/generators.py` L69–74：`return 0.001`（FP8），`0.01`、`0.02`（FP4）。同一个 numeric.py L24 还定义了 `assert_bitwise_equal`，在 `test_fp8_fp4.py` L82/L93 用于比较"同一个 kernel 在不同调用方式下的结果"，例如 stride 不同、累加方式不同。
- DeepGEMM `deep_gemm/utils/math.py` L13–16、L35–38（[链接](https://github.com/deepseek-ai/DeepGEMM/blob/5081f8513af57e61696de4f4f04b0e707ffb503e/deep_gemm/utils/math.py#L13-L38)）：
  ```python
  exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
  sf = x_amax / 448.0
  x_fp8 = (x_view * (1.0 / sf.unsqueeze(2))).to(torch.float8_e4m3fn)...
  ```
- vLLM `csrc/quantization/w8a8/fp8/per_token_group_quant.cu` L69–71、L86–90（[链接](https://github.com/vllm-project/vllm/blob/2e738227cb06edfc3a0325ff295dfda8a7d0d27b/csrc/quantization/w8a8/fp8/per_token_group_quant.cu#L69-L90)）：
  ```cpp
  float y_s = local_absmax / max_8bit;
  y_s = exp2f(ceilf(log2f(fmaxf(fabsf(y_s), 1e-10f))));
  const float inv_y = 1.0f / y_s;
  ```
- vLLM `tests/kernels/quantization/test_per_token_group_quant.py` L79–80：`assert torch.allclose(out_q.float(), ref_q.float(), atol=0.15, rtol=0.15)`。这一组测试比较的是 CUDA kernel 和 vLLM 自己的 Triton 实现。
- vLLM `csrc/quantization/w8a8/fp8/common.cuh` L69–73：`if constexpr (is_scale_inverted) { x = val * scale; } else { x = val / scale; }`。`common.cu` L249 和 L256 是 `token_scale = fmaxf(token_scale / quant_type_max_v<fp8_type>, min_scaling_factor...)` 与 `ScaledFp8QuantOp<scalar_t, fp8_type, false>`。测试 `test_fp8_quant.py` L81–84 用 `torch.testing.assert_close(ref_scales, ops_scales)` 和 `assert_close(ref_out.to(float32), ops_out.to(float32))`；`quant_utils.py` L40–42 的注释说参考实现要 "do exactly the same operations as in the corresponding fp8 kernel to prevent rounding errors"。

### 3.3 小结

- 在 FP8 块缩放这一类里，**DeepGEMM（测试端 cast）、vLLM CUDA、SGLang Triton 的商的算法各不相同**（倒数乘、真除法都有），UE8M0 的取整方式也不同（位运算 vs `log2f`/`ceil`/`exp2f`）。后者能否得到相同的 2 的幂，取决于 `log2f` 在 scale 恰好是 2 的幂时是否精确，**本轮没有验证**。
- 测试的态度在**同一个项目内部**也不一致：vLLM 的 per-token FP8 通过复刻 kernel 运算拿到精确的 code；per-token-group FP8 则用很宽的 allclose（0.15）。DeepGEMM 只检查 GEMM 输出的整体相似度，对 SF 打包、布局变换和等价调用路径则要求逐位相等。
- **DeepGEMM 的 UE8M0 scale 是一个接口表示**：它被 SGLang 和 vLLM 产出、被 DeepGEMM kernel 消费。SGLang 注释明确要求"matching deep_gemm.ceil_to_ue8m0"，DeepGEMM 的 layout 测试对 packed SF 用 `torch.equal`。这与接口边界假设一致。

---

## 4. 旋转（QuaRot / SpinQuant / fast-hadamard-transform）

额外固定的 commit：Dao-AILab/fast-hadamard-transform `e7706faf8d1c3b9f241e36860640ad1dac644ede`，spcl/QuaRot `5008669b08c1f11f9b64d52d16fddd47ca754c5a`。

| 实现 | 非 2 的幂维度怎么处理 | 归一化 | 计算精度 | 测试容差 | 证据 |
|---|---|---|---|---|---|
| fast-hadamard-transform | README 写的是 "Implicitly pad with zeros if dimension is not a power of 2"；另有 12/20/28/40 倍数的专门路径（`hadamard_mult_thread_chunk_12/20/28/40`） | 输出乘以用户传入的 `scale` | 输入载入成 `float x_vals[...]`，在寄存器里用 FP32 计算 | **`max|out−ref| < 2·max|out_pt−ref| + atol`**。ref 是 FP32 参考实现，out_pt 是同 dtype 的 PyTorch 实现；atol 在 fp32 下为 3e-3，fp16 下为 5e-3，bf16 下为 5e-2 | VERIFIED |
| QuaRot `matmul_hadU`（离线把旋转融进权重） | `get_hadK`：n = K·2^m，K 取 172/156/140/108/60/52/36/28/40/20/12，硬编码 Hadamard 矩阵 | 最后 `/ torch.tensor(n).sqrt()` | 跟随输入 dtype；随机 Hadamard 用 float64 生成 | — | VERIFIED |
| QuaRot `matmul_hadU_cuda`（在线） | 先做 FHT（`1.0/sqrt(n)` 作为 scale），再 `hadK.to(input.dtype) @ input` | 在 FHT 里完成 | 输入 dtype，通常是 FP16 | — | VERIFIED |
| QuaRot `OnlineHadamard` 模块 | — | — | 有 `force_fp32` 参数：打开时先 `x.float()` 再算，算完转回原 dtype；关闭时把 `had_rem_dim` 转成 float16 | — | VERIFIED（`quarot/nn/hadamard.py` L6–22）；`fake_quant` 中 `--fp32_had` 命令行参数的说明文字因网络超时没读到 |

关键原文：
- fast-hadamard-transform `tests/test_fast_hadamard_transform.py` L19–21 与 L38（[链接](https://github.com/Dao-AILab/fast-hadamard-transform/blob/e7706faf8d1c3b9f241e36860640ad1dac644ede/tests/test_fast_hadamard_transform.py#L19-L38)）：
  ```python
  rtol, atol = (3e-4, 3e-3) if dtype == torch.float32 else (3e-3, 5e-3)
  assert (out - out_ref).abs().max().item() < 2 * (out_pt - out_ref).abs().max() + atol
  ```
- QuaRot `quarot/functional/hadamard.py` L58–80 是 `matmul_hadU`，L91–100 是 `matmul_hadU_cuda`（[链接](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/functional/hadamard.py#L58-L100)）。**同一个仓库里离线和在线两条路径的归一化位置与计算 dtype 都不同**：离线路径最后统一除以 √n，在线路径把 scale 放进 FHT 并用 FP16 做 `hadK @`。

小结：
- 这里的测试范式是"与合理基线实现的误差相比，不超过 2 倍再加 atol"（第 iii 层），并不要求逐位一致。
- **FWHT 的舍入会传到下游量化器、导致 code 翻转**这一点，本轮**没有**在 QuaRot、SpinQuant 或 FHT 的代码与测试中找到明确讨论（UNVERIFIED，也就是没找到，不代表不存在）。QuaRot 提供 `force_fp32` 开关，说明作者把在线旋转的精度当作可调参数，但这只是推断，没有读到对应的消融结果。
- SpinQuant 本轮没有读源码（UNVERIFIED）。

---

## 5. KV cache 量化

| 实现 | 写入端与读取端的关系 | 测试 | 证据 |
|---|---|---|---|
| vLLM FP8 KV cache（`reshape_and_cache`） | 写入 kernel 用 `k_scale`/`v_scale`（测试里是按张量计算的 FP32 值，`key.amax()/64`）量化后存 FP8；读取端读同一份字节、用同一个 scale 反量化。**一致性由"读同一份数据"天然保证，不需要两边各自重新量化** | `tests/kernels/attention/test_cache.py` L161–167：把 kernel 写出的 FP8 cache 反量化成 fp16，和**未量化**的参考值比较，`assert_close(..., atol=0.001, rtol=0.1)`；非 FP8 的 `auto` 路径 L169–170 用默认 `assert_close`，实际上是精确比较 | VERIFIED |
| QServe KV4 | 写入端按每个 token、每个 head 计算 FP16 scale/zero，与 codes 一起存进 page；读取端按存下来的 metadata 解码（见本仓库 `docs/research/qserve_feature_to_contract_audit.md` §4.4，本轮没有重新拉源码） | — | PARTLY（二手） |
| KIVI（key 按 channel、value 按 token） | 本轮没读 | — | UNVERIFIED |

原文（[链接](https://github.com/vllm-project/vllm/blob/2e738227cb06edfc3a0325ff295dfda8a7d0d27b/tests/kernels/attention/test_cache.py#L161-L167)）：
```python
if kv_cache_dtype == "fp8":
    torch.testing.assert_close(
        result_key_cache, cloned_key_cache, atol=0.001, rtol=0.1
```

小结：KV cache 是典型的"跨组件边界"表示，但 vLLM 的测试**并不要求写入端产生与某个参考量化器完全相同的 FP8 code**，只要求反量化后接近原值（rtol=0.1，大致是 FP8 E4M3 的量化误差量级）。必须精确约定的是**表示的格式**：dtype、scale 的含义和 layout。读写一致之所以成立，是因为读取端直接读写入端留下的字节。

---

## 6. 规范、硬件与工具链

| 来源 | 关于量化商和舍入，规范或文档写了什么 | 证据 |
|---|---|---|
| **ONNX QuantizeLinear**（onnx main `1473e38d…`，doc ver28） | `y = saturate((x / y_scale) + y_zero_point)`；"For `(x / y_scale)`, it rounds to the nearest even."；int8 的饱和范围是 [-128, 127]；"The type of `y_scale` determines the precision of the division operation between `x` and `y_scale`, unless the `precision` attribute is specified." 规范层面写的是**除法**，并规定了除法在哪个精度上做 | VERIFIED（`onnx/defs/doc_strings.cc` L3659–3679） |
| ONNX 参考实现 | `op_quantize_linear.py` L84/L86 是 `x = x / y_scale`（numpy 的 IEEE 除法），L89 是 `xi = np.rint(x)`（RNE） | VERIFIED |
| ONNX backend 测试 | `onnx/backend/test/runner/__init__.py` L234 写 `np.testing.assert_allclose(out, ref, rtol=output_rtol, atol=atol)`，整数输出也走这一行。rtol/atol 由每个测试的模型配置决定，**默认值本轮没有读到**。只要 rtol·255 < 1，对 uint8/int8 输出就等价于精确比较，这一点是推断 | PARTLY |
| **ONNX DynamicQuantizeLinear**（ver11） | 只支持 **uint8**（`T2: tensor(uint8)`），**非对称**、按整个张量：`y_scale = (max(0,max(x)) - min(0,min(x))) / (qmax - qmin)`，范围为 [0,255]；全零输入时 `Scale = Where(X_Range_Is_Empty, One, ...)`；zero point 是 `Round(Clip(...))` | VERIFIED（`defs.cc` FunctionBody，L380–412） |
| **OCP MX v1.0**（只读到它的配套论文 arXiv:2310.10537，没读到规范 PDF） | 论文写道："the specification allows for other implementation-defined conversion recipes — i.e., conversion to MX formats is not necessarily required to follow Algorithm 1"；Algorithm 1 中 `shared_exp ← ⌊log2(max_i |V_i|)⌋ − emax_elem`；"The layout of an MX block is not prescribed"。论文自己的实验中，一处写 "Round-half-to-nearest-even was used"，另一处写 "Round-half-away-from-zero rounding was used"，**不同实验用了不同的 tie 规则，但没有做消融** | VERIFIED（论文 HTML）；规范 PDF 原文：UNVERIFIED |
| **TensorRT IQuantizeLayer**（C++ API，latest） | `output = clamp(round(input / scale) + zeroPt)`；"Rounding type is rounding-to-nearest ties-to-even"；INT8 范围 [-128, 127]，FP8 范围 [-448, 448] | VERIFIED |
| TensorRT 开发者指南（DRIVE OS 7.0.3 版，对应 TRT 10.10.10） | "quantization uses the reciprocal scale, followed by clamping and rounding (for integers) or casting (for FP8 and FP4)"。**API 文档写的是 `input / scale`，开发者指南写的是 reciprocal scale**，NVIDIA 自己的两份文档没有说明到底是哪一种浮点运算 | VERIFIED（两处原文都读到了） |
| **PTX `cvt`** | `.rni`："round to nearest integer, choosing even integer if source is equidistant between two integers"；"For float-to-integer conversions, the result is clamped to the destination range by default; i.e, .sat is redundant"；f32 转 s8 时 NaN → 0（"Zero if source is not .f64 and destination is not .s64, .u64"） | VERIFIED |
| **PTX `div.full.f32`** | "implements a relatively fast, full-range approximation ... but is not fully IEEE 754 compliant and does not support rounding modifiers. The maximum ulp error is 2 across the full range of inputs." | VERIFIED |
| **CUDA Programming Guide** §5.6.6 | 内建运算符 `/` 和 `1/` "comply with the IEEE-754 standard. They guarantee a maximum ULP error of zero using a round-to-nearest-ties-to-even rounding mode"；"-prec-div=false, also included in --use_fast_math" 时，`/` 会变成 `__fdividef(x, y)`，误差 2 ULP，`1/` 误差 1 ULP；`__fdividef` 在 \|y\| ∈ [2^-126, 2^126] 范围内误差为 2 | VERIFIED（[链接](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)） |
| **Triton fp32 `/`**（main `59231e10…`） | `ElementwiseOpToLLVM.cpp` L472–475：`arith::DivFOp` 被 lower 成 `NVVM::DivFOp(..., approx=false, full=elemTy.isF32())`，也就是 **`div.full.f32`（最大误差 2 ulp，不是 IEEE 除法）**；release/3.5.x 中对应的是 `"llvm.nvvm.div.full"`。`triton::PreciseDivFOp` 被 lower 成 `LLVM::FDivOp`（IEEE 除法） | VERIFIED |
| **Triton `tl.math.div_rn`** | `create_precise_divf`，文档写的是 "precise division (rounding to nearest wrt the IEEE standard)" | VERIFIED |
| **Triton `tl.fdiv(ieee_rounding=True)`** | **在 release/3.3.x、3.5.x、3.6.x 的 `semantic.fdiv` 中，`ieee_rounding` 参数被接收后没有使用，函数总是调用 `create_fdiv`**（例如 3.5.x 的 L325–332）。main 上已经修复：`elif ieee_rounding: ret = self.builder.create_precise_divf(...)`，同时新增了 `approx` 参数 | VERIFIED。这解释了 pilot 中"ieee_rounding 似乎什么都没改"的现象。前提是 pilot 用的是 ≤3.6 的 Triton，**pilot 的具体版本本轮没有核对** |
| **PyTorch CUDA 真除法**（v2.11.0 `BinaryDivTrueKernel.cu` L35–49） | "optimization for floating-point types: if the second operand is a CPU scalar, compute a * reciprocal(b). Note that this may lose one bit of precision compared to computing the division."；倒数先在 double 里算 `1.0 / b`，再转成 opmath_t（fp32） | VERIFIED |

---

## 7. 部署与模型质量层面（简要）

- **DeepSeek-V3**（arXiv:2412.19437v2 §3.3，VERIFIED）：
  - "the accumulation precision of FP8 GEMM on NVIDIA H800 GPUs is limited to retaining around 14 bits, which is significantly lower than FP32 accumulation precision."
  - "...the limited accumulation precision in Tensor Cores results in a maximum relative error of nearly 2%."（K=4096 时）
  - 解决办法是 "promoting to CUDA Cores at an interval of N_C=128"。
  - 在线量化部分只写了 "we calculate the maximum absolute value online ... Based on it, we derive the scaling factor"，**没有规定商的具体算法**。
  - 部分 scale 要求是 "integral power of 2"。
  - 训练层面的仲裁标准是 "the relative loss error of our FP8-training model remains consistently below 0.25%, a level well within the acceptable range of training randomness."
- **MX 论文**：不同实验分别使用 RNE 和 RHAZ，但**没有比较两者对模型质量的影响**。
- 本轮**没有找到**专门测量"量化器商的舍入方式（除法还是倒数乘）、RNE 还是 RHAZ、FP16 还是 FP32 scale"对模型质量影响的论文（UNVERIFIED，指没有找到，不是确认不存在）。

---

## 8. 关键问题综合

### Q1. "同一种"方案的不同生产实现，产生的 code 是否相同？

**不相同，而且差异分布在 L1 到 L3 各个层级。** 以动态 per-token 对称 INT8 为例：

| 层级 | 实际观察到的差异（全部 VERIFIED） |
|---|---|
| L1/L2（商的计算方式） | `127/amax` 再乘（QServe、vLLM、TRT-LLM、SGLang）；`1/scale` 再乘（torchao；vLLM 的测试参考实现）；`x/scale` 真除法（vLLM 和 QServe 的 static 路径）。这些在 .5 边界附近会让 code 差 1 |
| L3（离散的算法选择） | (a) scale 的分母：torchao 用 **127.5**，其余用 127，所有 code 都可能不同；(b) tie 规则：SGLang 的 CUDA Triton 路径用 **RHAZ**（`__nv_roundf`），其余用 RNE，**同一个 SGLang 函数的 CPU 分支也用 RNE**；(c) scale 存储：QServe 存 **FP16**，其余 FP32；QServe 生成 code 用的是未舍入的 `127/amax`，解码用的是舍入后的 FP16 scale；(d) 零行和 epsilon：0、1e-6、1e-10、float32 eps、不处理，各家都不同 |

W4A16 的权重 code 本身是离线给定的，**各实现之间只差反量化的浮点舍入（L1）**：`(q−z)·s`、`q·s−RN(z·s)`、FP32 计算后转 FP16。FP8 块缩放的商的算法和 UE8M0 取整写法也各不相同（L1/L2），UE8M0 是否会落到不同的 2 的幂，本轮没有验证。

### Q2. 测试接受什么？（第 iii 层，只描述被读到的那些测试）

- **±1 code**：vLLM int8 的 dynamic 和 static 测试（`atol=1`，注释 "big atol to account for rounding errors"）；vLLM azp 测试的 codes 允许 ±2；SGLang XPU int8 测试要求 `max|Δ|≤1` 并且至少 99.9% 完全一致。
- **逐运算复刻 kernel，从而得到精确 code**：vLLM per-token FP8 的参考实现（注释 "do exactly the same operations ... to prevent rounding errors"）。
- **宽松的整体指标**：DeepGEMM `calc_diff < 1e-3`；Marlin 的均值相对误差 < 1e-3（原版）/ < 4e-2（vLLM）；vLLM FP8 group quant 允许 `atol=rtol=0.15`；vLLM FP8 KV cache 允许 `rtol=0.1`。
- **相对基线的倍数**：fast-hadamard-transform 和 FlashAttention 都要求"误差 ≤ 2 × 同 dtype PyTorch 实现的误差"（前者另加 atol）。
- **逐位精确**：只出现在**表示或布局变换**上，例如 vLLM Marlin repack、DeepGEMM 的 SF 打包和 layout、DeepGEMM 同一 kernel 不同调用路径之间的结果。

### Q3. 有没有系统把"量化商必须正确舍入"当作正确性要求？

- **生产 kernel 和它们的测试：没有发现。** 读到的 5 个 INT8 动态量化实现，全部用倒数乘；测试也都明确容忍由此造成的 ±1。
- **规范层面最接近的是 ONNX QuantizeLinear**：它写的是 `x / y_scale`，用 RNE，并且规定除法"精度"由 `y_scale` 的类型或 `precision` 属性决定，参考实现用 numpy 的 IEEE 除法。说"按 IEEE 语义意味着正确舍入的除法"是推断，规范原文没有逐字写"correctly rounded"。TensorRT 的 API 文档也写 `round(input / scale)`，但 TensorRT 自己的开发者指南写的是 "uses the reciprocal scale"。**规范写的是数学除法，NVIDIA 的实现文档写的是倒数，两者没有被调和过。**
- OCP MX 的配套论文明确说转换算法是 "implementation-defined"。
- 结论：**"正确舍入的量化商"只在规范或参考实现层面出现（ONNX），没有在任何被读到的生产 kernel 或其测试中被当作要求。** C2 合同把它当作硬性条件，是 benchmark 自己的选择。这个选择可以辩护，例如可以说成"遵循 ONNX 式的规范语义"，但不能声称它反映了生产实践。

### Q4. 证据支持还是反对"接口边界"假设？

**部分支持，但需要修正。**

- **支持的证据**：凡是要求逐位相等的地方，都是**两个独立实现必须对同一份表示达成一致**的场合：repack 后的权重布局、给 DeepGEMM 用的 UE8M0 SF（SGLang 注释 "matching deep_gemm.ceil_to_ue8m0"）、packed SF 布局。MX 规范把**表示，也就是解码方式**定为规范性内容，把**转换算法**留给实现，正好是"接口固定、生产者自由"的结构。
- **需要修正的地方**：
  1. vLLM 的 int8 激活量化结果**确实跨越了 kernel 边界**：quant kernel 写到显存，再由 CUTLASS GEMM 读取。但测试只要求它和参考实现差在 ±1 以内。
  2. vLLM 的 FP8 KV cache 同样跨越写入端和读取端，测试也只要求反量化后接近原值。

  原因是：**只有一个生产者，消费者直接读生产者写下的字节和 scale**，所以 (codes, scale) 这一对数据天然自洽，不需要和外部 oracle 逐位一致。
- **修正后的表述**：需要精确的是 **(a) 表示格式**，即 L3 层面：dtype、scale 的含义、layout、packing、tie 规则这类离散约定；以及 **(b) 需要被独立重算的表示**，例如 checkpoint 导出和导入、两端各自计算 SF 的场景。如果只有单一生产者写、消费者读，生产者在 L2 层面（边界附近差 1）有实现自由，各项目的测试也是这样做的。至于"内部 code 只在 kernel 内部消费一次"，那更是自由的。
- 对 C2 的含义：C2 的 A8 code 不对外暴露，是内部表示，按照上面的证据它属于"有实现自由"的一类。合同要求 code 逐位唯一，比任何被读到的生产测试都严格。如果想保留严格性，可以把它定位成"规范遵从（ONNX 式）测试"，但应当和"量化语义错误"分开计分。

---

## 9. REVIEW.md §B.2 中"待核对"条目的核对结果

| §B.2 里的说法 | 核对结果 | 依据 |
|---|---|---|
| Measuring the Checker（arXiv 2609.22220）：漏检 16.9%，算术类 8.7%，精度类 78.6% | **VERIFIED** | arXiv 摘要："misses one in six witnessed faults (16.9%) ... 8.7% of arithmetic faults escape, but 78.6% of precision faults do" |
| KernelBench 默认 atol=rtol=1e-2，见 `src/eval.py` | **PARTLY** | 文件已经移到 `src/kernelbench/eval.py`（commit `423217d9`）。现在按精度取值：fp32 用 **1e-4**，fp16/bf16 用 1e-2（L94–100）。L800 的注释写着 "kernelbench v0 and v0.1 uses fp32, atol = rtol = 1e-02"，所以 1e-2 只对 v0/v0.1 成立 |
| SOL-ExecBench / KernelBenchX：量化类 0/30 | **UNVERIFIED** | 本轮没有读 |
| QServe 用 `127/amax` 求商、FP16 存 decode scale | **VERIFIED** | `fused_kernels.cu` L79、L83 @02b2925 |
| PyTorch CUDA 标量除法用倒数乘，源码注释承认精度差异 | **VERIFIED** | v2.11.0 `BinaryDivTrueKernel.cu` L35–37："may lose one bit of precision" |
| Triton 默认 `/` 是近似除法 | **VERIFIED** | fp32 `arith.divf` 被 lower 成 `div.full.f32`（PTX："not fully IEEE 754 compliant ... maximum ulp error is 2"）。补充：`tl.fdiv(ieee_rounding=True)` 在 3.3、3.5、3.6 中**不生效**，只在 main 上被修复 |
| vLLM int8 量化测试允许 ±1（atol=1） | **VERIFIED** | `tests/kernels/quantization/test_int8_quant.py` L59–60（dynamic）和 L126–127（static）；scales 用 `assert_close` 默认容差，不是 atol=1。**补充**：参考实现本身用的是 `1/scale` 再乘，和 kernel 的算法不同 |
| FlashAttention 测试要求误差 ≤ 2× 朴素实现，见 `tests/test_flash_attn.py` | **VERIFIED** | commit `cc7b69d4`，L703–705："Check that FlashAttention's numerical error is at most twice the numerical error..."，`assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item()`。fast-hadamard-transform 用同样的范式，再加 atol |
| ONNX QuantizeLinear 采用 ties-to-even | **VERIFIED** | "For `(x / y_scale)`, it rounds to the nearest even." 补充：规范还规定了除法的精度（`precision` 属性） |
| DeepSeek-V3 §3.3：FP8 累加约 14 位，每 128 个元素提升一次精度，以 loss 为最终仲裁 | **VERIFIED** | "limited to retaining around 14 bits"；"promoting to CUDA Cores at an interval of N_C=128"；"relative loss error ... consistently below 0.25%" |
| B.2 的结论"生产测试接受 ±1，事实上是集合式正确性" | **PARTLY** | 对 vLLM int8 和 SGLang XPU int8 成立；vLLM FP8 per-token 则通过逐运算复刻要求精确 code。**不能推广成行业标准** |
| B.2 的结论"没有看到任何系统把正确舍入的量化商当作正确性条件" | **PARTLY** | 生产 kernel 和测试中确实没有；但 ONNX 规范和参考实现定义的是除法语义加 RNE，加上除法精度属性，是最接近的反例 |
| B.4 中"ONNX 等规范采用 ties-to-even（待核对）" | **VERIFIED** | ONNX 和 TensorRT IQuantizeLayer 都写明 RNE；但 MX 论文不同实验分别用 RNE 和 RHAZ，SGLang 的 CUDA 路径是 RHAZ |

---

## 10. 未能核实

- TRT-LLM、torchao 的 per-token int8 量化单元测试容差。torchao 的激活路径是否确实走 `Int8Tensor.from_hp`（PARTLY）。
- vLLM 的量化 .cu 文件是否用 `--use_fast_math` 编译。只在 CMake 里看到别的文件单独加了这个选项，没有检查全局 flags。
- `log2f` 加 `ceilf` 实现的 UE8M0 与 DeepGEMM 位运算 `ceil_to_ue8m0` 在 scale 恰为 2 的幂时是否一致。
- exllamav2 最后那一步 fma 的具体形式（只读到 prep 函数）；AutoAWQ 的测试容差；act-order / g_idx 的处理。
- SpinQuant 源码；KIVI 源码；QServe KV4（只有二手材料）。
- OCP MX v1.0 规范 PDF 原文（只读到 arXiv 配套论文；本环境不能解析 PDF）。
- ONNX backend 测试的默认 rtol/atol。
- 测量"量化器舍入方式对模型质量影响"的论文：没有找到。
- pilot 实际使用的 Triton 版本（决定 `ieee_rounding` 失效这一解释是否适用）。
- SOL-ExecBench / KernelBenchX 的相关说法。
