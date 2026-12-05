# D. DeepSeek-V3 式 FP8 量化在 H100（SM90）上的事实核查（一手来源调研）

> 调研日期：2026-11-24。目标硬件：H100（SM90）。环境假设：PyTorch 2.8.0、Triton 3.4.0。
> 在 B_production.md §3（DeepGEMM `5081f85`、vLLM `2e73822`、SGLang 的 scale/商算法）和 A_benchmarks.md §2/§5/§6（SOL-ExecBench、TritonBench、GPU MODE）的基础上补充，已核实的内容不再重复。

## 0. 取证方式

- 外部资料用 `curl`（文档、arXiv HTML、raw.githubusercontent 固定 commit）和 `gh api`（只读）读取原文。会话开始时 Bash 曾被权限系统短暂拒绝，期间只用 WebSearch 做了定位；**下文所有 VERIFIED 都来自我自己读到的原文**，WebSearch 摘要只用作线索，凡只来自搜索摘要的都标 PARTLY/UNVERIFIED。
- 标注：VERIFIED = 有原文引用 + URL（仓库固定 commit / 文档版本）；PARTLY = 读到了部分原文，或推断成分较大；UNVERIFIED = 没读到一手来源；WRONG = 与原文矛盾的说法。
- PTX ISA 读的是 docs.nvidia.com 当前版本（页面标题 "PTX ISA 9.5 documentation"，2026-11-24 下载）。DeepSeek-V3 读的是 arXiv HTML v2。

## 1. H100 上哪些 FP8 能力是硬件原生的

PTX 链接统一为 https://docs.nvidia.com/cuda/parallel-thread-execution/index.html （9.5 版）。下表中的"节"指该文档的章节号。

| 问题 | 结论 | 原文（≤3 行） | 状态 |
|---|---|---|---|
| wgmma 能否吃 FP8、累加器是什么 | 可以。`.e4m3/.e5m2` 作为 A/B，累加器 D 只能是 `.f16` 或 `.f32`；wgmma 要求 `sm_90a` | §9.7.17.3 表格："Alternate floating Point / .e4m3, .e5m2 / .f16, .f32"；Target ISA Notes："Requires sm_90a." | VERIFIED |
| **wgmma 的 FP8→f32 累加到底是不是 FP32** | **不是。PTX 文档自己承认低于单精度。** 规范层面只写"accumulation order, rounding ... unspecified" | §9.7.17（wgmma 的 Precision and rounding 后的 Note）："For .atype and .btype as .e4m3 or .e5m2 with .dtype as .f32, current implementation does accumulation at higher than half precision but lower than single precision." | VERIFIED |
| warp 级 `mma.sync` 的 FP8 | `.e4m3/.e5m2` 的 mma 要求 sm_89+，因此 H100 也有；但同一节对 mma（不是 wgmma）的写法是 "Accumulation ... is performed with at least single precision"，没有上面那条 Note | mma Target ISA Notes："`.e4m3 and .e5m2 alternate floating point type mma operation requires sm_89 or higher.`" | VERIFIED（文字）；mma.sync FP8 在 H100 上的实际累加精度 UNVERIFIED |
| f32→e4m3 的转换指令 | `cvt.rn.satfinite.e4m3x2.f32 d, a, b`：一次转两个 f32，打包成 16 位；**`.satfinite` 是强制的**；**在 SM90 上舍入只能是 `.rn`**（`.rz` 到 PTX 9.4 才加入，且只支持 sm_107f 家族） | 语法："cvt.frnd2.satfinite{.relu}{.pzo}{.scaled::n1::ue8m0}.f8x2type.f32 d, a, b{, scale-factor};"；".satfinite modifier is mandatory for such conversions."；".rz rounding mode on cvt.{e4m3x2, ...} ... is supported on following family-specific architectures: sm_107f or higher" | VERIFIED |
| `.satfinite` 的语义 | NaN → 目标格式的 NaN；\|x\| > MAX_NORM（含 ±inf）→ 带符号的 MAX_NORM（e4m3 即 ±448）。**因此硬件 cvt 本身就是"饱和到 ±448"，不会产生 NaN 以外的特殊值** | ".satfinite: For ... .e4m3x2, .e5m2x2 ... if the input value is NaN, then the result is NaN in the specified destination format. ... If the absolute value of input (ignoring sign) is greater than MAX_NORM of the specified destination format, then the result is sign-preserved MAX_NORM" | VERIFIED |
| 打包顺序 | a 放高 8 位，b 放低 8 位（写 kernel 的人容易弄反） | "the value converted from input a is stored in the upper 8 bits of d" | VERIFIED |
| SM90 引入版本 | e4m3x2/e5m2x2 的 cvt 和 satfinite 形式对 sm_90 在 PTX 7.8 引入，对 sm_89 在 8.1 引入；Target 要求 "sm89 or higher" | "cvt.satfinite.{e4m3x2, e5m2x2}.{f32, f16x2} for sm_90 or higher introduced in PTX ISA version 7.8." | VERIFIED |
| UE8M0 相关 cvt（`.ue8m0x2`、`.scaled::n1::ue8m0`） | **SM90 没有**。`cvt.{rz/rp}.satfinite.ue8m0x2.f32` 只支持 sm_100a/sm_110a/sm_120a 及其家族；`.scaled::n1::ue8m0` 只支持 sm_107f | "cvt.{rz/rp}.satfinite.ue8m0x2.f32 is supported on following architectures: sm_100a ..." | VERIFIED |
| **硬件块缩放 MMA（scale 由 Tensor Core 消费）** | **SM90 没有。** 数据中心卡：`tcgen05.mma ... .kind::mxf8f6f4.block_scale` 只支持 sm_100a/sm_110a（及 100f/110f 家族）；warp 级 `mma.sync ... .block_scale` 要求 sm_120a | tcgen05.mma Target ISA Notes："Supported on following architectures: sm_100a / sm_101a (Renamed to sm_110a ...)"；".scale_vec::1X, .scale_vec::2X, .scale_vec::4X requires sm_100a."；mma："Support for .kind, .block_scale, .scale_vec_size qualifier requires sm_120a" | VERIFIED |
| 那 H100 上的"块缩放 GEMM"是什么 | **全部是软件做法**：WGMMA 算出某个 K 块（128）的部分和，再在 CUDA core 上乘 scale_a·scale_b 并加到 FP32 寄存器里。DeepSeek 论文原文就是这样描述的（见下）。CUTLASS 的 SM90 实现叫 `KernelTmaWarpSpecializedCooperativeFP8BlockScaledAccum`（example 67），vLLM PR #23280 改用上游这个 kernel | 论文 §3.5.2："when the N_C interval is reached, the partial results will be copied from Tensor Cores to CUDA cores, multiplied by the scaling factors, and added to FP32 registers on CUDA cores." | 论文 VERIFIED；CUTLASS 实现细节 PARTLY（只看到搜索摘要和 PR 标题，见 §2） |

### 1.1 DeepSeek-V3 论文原文（arXiv HTML v2，https://arxiv.org/html/2412.19437v2 ）

| 主题 | 原文 | 节 | 状态 |
|---|---|---|---|
| 粒度 | "for activations, we group and scale elements on a 1x128 tile basis (i.e., per token per 128 channels); and (2) for weights, we group and scale elements on a 128x128 block basis (i.e., per 128 input channels per 128 output channels)." | §3.3.2 | VERIFIED |
| scale 怎么来 | "we calculate the maximum absolute value online for each 1x128 activation tile or 128x128 weight block. Based on it, we derive the scaling factor and then quantize ... online into the FP8 format." 另有 "scaling the maximum absolute value of the input tensor to the maximum representable value of FP8"。**论文没有给出 scale 的具体公式（是否 amax/448、eps 多少、乘倒数还是除）** | §3.3.2 | VERIFIED（也就是说，具体算法只能看代码） |
| 格式 | "we adopt the E4M3 format on all tensors for higher precision" | §3.3.2 | VERIFIED |
| 14 bit | "the accumulation precision of FP8 GEMM on NVIDIA H800 GPUs is limited to retaining around 14 bits, which is significantly lower than FP32 accumulation precision." | §3.3.2 | VERIFIED |
| 2% 误差 | "Taking GEMM operations of two random matrices with K = 4096 for example, in our preliminary test, the limited accumulation precision in Tensor Cores results in a maximum relative error of nearly 2%." | §3.3.2 | VERIFIED（是作者的"preliminary test"，没给分布和次数） |
| N_C=128 | "setting N_C = 128 elements, equivalent to 4 WGMMAs, represents the minimal accumulation interval that can significantly improve precision without introducing substantial overhead." | §3.3.2 | VERIFIED |
| 硬件机理 | "After aligning 32 mantissa products by right-shifting based on the maximum exponent, the Tensor Core only uses the highest 14 bits of each mantissa product for addition, and truncates bits exceeding this range. The accumulation of addition results into registers also employs 14-bit precision." | §3.5.2 | VERIFIED（这是 DeepSeek 的描述，NVIDIA 官方只说"higher than half ... lower than single"） |
| **2 的幂 scale 的适用范围** | **只针对两类激活**："(1) Inputs of the Linear after the attention operator ... all the scaling factors are round scaled, i.e., integral power of 2."；"(2) ... scaling factors for this activation are integral power of 2."。原因是 1×128 → 128×1 转置重量化时"To avoid introducing extra quantization error" | §3.3.3 | VERIFIED。**注意：论文并没说所有 scale 都是 2 的幂**；"全部用 UE8M0"是后来 DeepGEMM/SM100 的做法（见 §2） |
| 对硬件的建议 | "we recommend future chips to support fine-grained quantization by enabling Tensor Cores to receive scaling factors and implement MMA with group scaling."；量化本身要"read 128 BF16 activation values ... from HBM ... the quantized FP8 values are then written back to HBM, only to be read again for MMA" | §3.5.2 | VERIFIED。后一句说明在 H100 上**激活量化是一个独立的访存密集 kernel**，这正是题目 (a) 的现实来源 |

**旁证与反证**：DeepSeek-V3 issue #197 有用户在 H100 上测 16×32×8 的 FP8 MMA，与 CPU FP32 只差最后两位尾数（只看到搜索摘要，PARTLY）。这与"14 bit"并不矛盾：截断损失只在 32 个乘积的指数相差较大时才显现，K=32 的单次 MMA 与 K=4096 的长累加不是一回事。结论：**H100 FP8 GEMM 的输出误差取决于实现是否每 128 做一次 FP32 提升，这一点规范不保证，只能实测**。

## 2. 真实 H100 实现中的 scale 语义

本节固定的 commit：DeepGEMM `5081f8513af57e61696de4f4f04b0e707ffb503e`（= main，2026-10-20，与 B 相同）；vLLM main `4a107a282047eef22b1aac8b72e5969f5c40f0cc`（2026-11-23，比 B 用的 `2e73822` 新）。

### 2.1 DeepGEMM（SM90 路径）

| 项 | 结论 | 原文 / 位置 | 状态 |
|---|---|---|---|
| SM90 vs SM100 的 scale 格式 | **SM90 吃 FP32 scale；SM100 吃 packed UE8M0（4 个 UE8M0 打包进一个 `torch.int`）** | README L65–68："For both architectures, the LHS scaling factor is required to have a TMA-aligned and transposed layout. ... SM90 requires scaling factors in FP32 format. SM100 requires scaling factors in packed UE8M0 format, which packs 4 UE8M0 into a single `torch.int`." | VERIFIED |
| 量化不归 DeepGEMM 管 | GEMM 库只消费 (fp8, scale)；量化要用户自己做或融合进前一个 kernel | README L70："operations like input transposition or FP8 casting must be handled separately by the user, please implement or fuse them into prior kernels independently." | VERIFIED |
| SM90 的 kernel 类型 | FP8 在 SM90 上用 `Kernel1D2D`（A 每 1×128 一个 scale，B 每 128×128 一个 scale）；SM100 用 `Kernel1D1D` | `tests/generators.py` L105：`return (KernelType.Kernel1D2D, ) if get_arch_major() == 9 else (KernelType.Kernel1D1D, )` | VERIFIED |
| SM90 测试是否用 2 的幂 scale | **不用**。SM90 测试里 `use_ue8m0` 恒为 False | `tests/generators.py` L95–98：`def get_ue8m0_usage(kernel_type): if get_arch_major() == 9: return False` | VERIFIED |
| 测试端 cast（参考量化器） | `amax.clamp(1e-4) / 448.0`；可选 `ceil_to_ue8m0`（位运算向上取 2 的幂，指数夹在 [1,254]）；商是 `x * (1.0 / sf)`，`.to(float8_e4m3fn)` 前没有显式 clamp | `deep_gemm/utils/math.py` L13–16、L35–38；权重的 `per_block_cast_to_fp8` L62–72 同样是 `clamp(1e-4)`、`/448.0`、`x_view * (1.0 / sf)` | VERIFIED（B 已核；本轮复读一致） |
| 全零组 | 由 `clamp(1e-4)` 处理：amax=0 时 sf = 1e-4/448，code 全为 0。**这个 1e-4 是 DeepGEMM 测试工具的选择，与 vLLM/SGLang 的 eps=1e-10 不同**（见下） | 同上 L35 | VERIFIED |
| 尾部 | `per_token_cast_to_fp8` 先把 K 零填充到 128 的倍数再算 amax | L31–33 | VERIFIED |
| LHS scale 布局（这本身是接口） | `(M, ceil(K/128))` 的 FP32 张量，**MN-major（M 方向连续，即列主序）**，列步长 ≥ M 向上对齐到 16 字节（FP32 即 4 的倍数） | `csrc/utils/layout.hpp` L121–129：`DG_HOST_ASSERT(sf.stride(-2) == 1 or mn == 1); const auto compact_stride = get_tma_aligned_size(mn, sf.element_size()); DG_HOST_ASSERT(sf.stride(-1) >= compact_stride);`；`csrc/utils/math.hpp` L23–26：`kNumTMAAlignmentBytes = 16 ... align(x, kNumTMAAlignmentBytes / element_size)` | VERIFIED |
| SM90 的布局选择逻辑 | FP32 + (1,128) → `get_mn_major_tma_aligned_tensor`；FP32 + (128,128) → 只做形状/连续性检查（"SM90 SFB must be contiguous, or contiguous after transposing the last two dimensions"） | `csrc/apis/layout.hpp` L38–43 | VERIFIED |
| 输出检查 | `calc_diff < 0.001`（FP8×FP8），全局相似度，不是逐元素 | B §3.2 已核 | VERIFIED（继承） |

### 2.2 vLLM

| 项 | 结论 | 原文 / 位置 | 状态 |
|---|---|---|---|
| `per_token_group_quant_fp8` 走哪条路 | **CUDA 上默认走 C++ kernel**（`torch.ops._C.per_token_group_fp8_quant`），Triton 只是 fallback | `vllm/model_executor/layers/quantization/utils/fp8_utils.py` L701–716："# prefer CUDA/XPU kernel if available ... torch.ops._C.per_token_group_fp8_quant(" ；L718："# TRITON FALLBACK" | VERIFIED |
| CUDA kernel 的算法 | `local_absmax` 初值为 eps（即 max(amax, eps)）；`y_s = absmax / max_8bit`（真除法）；UE8M0 时 `exp2f(ceilf(log2f(fmaxf(fabsf(y_s), 1e-10f))))`；商 `x * (1.0f / y_s)`；**先 clamp 到 [min,max] 再转 fp8** | `csrc/quantization/w8a8/fp8/per_token_group_quant.cu` L48、L69–71、L86–91：`float q = fminf(fmaxf(static_cast<float>(src) * inv_y, min_8bit), max_8bit);` | VERIFIED（与 B 在 `2e73822` 读到的一致） |
| Triton fallback 的算法 | `scale_raw = _absmax * (1.0 / fp8_max)`（**乘常数倒数**，与 CUDA 的真除法不同）；`y / y_s`（Triton fp32 `/`，按 B §6 lower 成 `div.full.f32`，不是 IEEE 除法）；clamp 后 `.to(fp8)` | fp8_utils.py L132–135 | VERIFIED。**同一个函数的两条路径，scale 和商的浮点算法都不同** |
| eps 默认 | `eps: float = 1e-10` | L636 | VERIFIED |
| 文档与代码不一致 | docstring 说 "use_ue8m0: If True, round each scale **down** to a power of two"，但 CUDA/Triton 代码都是 `ceil`（向上） | L656 vs L134、.cu L71 | VERIFIED（docstring 是错的） |
| **H100 上默认是否用 2 的幂 scale** | **是（只要装了 DeepGEMM）**：`VLLM_USE_DEEP_GEMM` 与 `VLLM_USE_DEEP_GEMM_E8M0` 默认都是 1；`is_deep_gemm_e8m0_used()` 的 docstring 写 "on a Hopper or Blackwell-class GPU"。也就是说 vLLM 在 SM90 上给 DeepGEMM 的仍是 FP32 张量，但数值是 2 的幂 | `vllm/envs.py` L1712、L1718–1719（默认 "1"）；`vllm/utils/deep_gemm.py` L196–214 | VERIFIED（代码）；实际部署是否装 DeepGEMM 因环境而异 |
| 权重 scale 也被改成 2 的幂 | 存在 `requant_weight_ue8m0_inplace`：把权重反量化后用 `per_block_cast_to_fp8` 按 UE8M0 重新量化 | fp8_utils.py L1097–1149 | VERIFIED（存在）；触发条件本轮未细读，PARTLY |
| 列主序 / TMA 对齐 scale | `column_major_scales=True, tma_aligned_scales=True` 时 scale 张量 stride 为 `(1, tma_aligned_m)`，`tma_aligned_m = get_tma_aligned_size(m, 4)`——**就是为了直接喂给 DeepGEMM 的 LHS scale 布局** | fp8_utils.py L681–693 | VERIFIED |
| Triton 块缩放 GEMM（`w8a8_triton_block_scaled_mm`，旧名 `w8a8_block_fp8_matmul`） | 每个 K 块做一次 `tl.dot`，**在 fp32 里乘 a_s·b_s 再加到累加器**：`accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]`。等价于每 BLOCK_SIZE_K 做一次"提升" | fp8_utils.py L897–907 | VERIFIED |
| CUTLASS SM90 块缩放 | vLLM PR #23280（"[Perf] Use upstream CUTLASS for SM90 Block FP8 kernel"）改用上游 `KernelTmaWarpSpecializedCooperativeFP8BlockScaledAccum`；PR 里提到 M 需为 4 的倍数（vLLM 会 pad）、权重 scale 需预先转置 | 只读到搜索摘要 | PARTLY |

### 2.3 SGLang（main `563813c0d60282fa848382fec600b40d28ddec98`，2026-11-23）

B §3 读的是 SGLang 旧的两个 Triton group-quant kernel。**本轮发现 CUDA 上默认路径已换成 JIT CUDA kernel**，算法又不一样：

| 项 | 结论 | 原文 / 位置 | 状态 |
|---|---|---|---|
| H100 上是否用 2 的幂 scale | **不用**。`DEEPGEMM_SCALE_UE8M0` 只在 SM100 或 SM120/121 上为真；SM90 上 `DEEPGEMM_NEED_TMA_ALIGNED_SCALES = True`（FP32 + TMA 对齐） | `python/sglang/srt/layers/deep_gemm_wrapper/configurer.py` L58–61：`DEEPGEMM_SCALE_UE8M0 = ENABLE_JIT_DEEPGEMM and (get_platform().is_sm100 or get_device_sm() in (120, 121))` | VERIFIED。**与 vLLM（SM90 默认也用 2 的幂）相反** |
| FP32-scale 分支（H100 用的）的算法 | 存出去的 scale = `amax * (1/448)`（乘常数倒数）；**量化乘子 = `448 / amax`**（不是 `1/scale`，也不是 `x/scale`）；amax 下限 `1e-10f` | `python/sglang/kernels/jit/csrc/gemm/per_token_group_quant.cuh` L323–324：`const auto amax = math::max(..., 1e-10f); const float raw_scale = amax * kMaxValueInv;`；L354：`const float quant_scale = kDenseSiluAndMul ? __fdividef(kMaxValue, amax) : kMaxValue / amax;` | VERIFIED。L352–353 注释："quantization must retain the fast division used by the standalone quantizer"——暗示 standalone 版本是在 fast-math 下编译的，`/` 实际是近似除法（编译选项本轮未核，PARTLY） |
| fp32→fp8 转换 | BF16 输入时**不做显式 clamp**，直接用饱和转换；注释说明 NaN 要保留 | 同文件 L43–46："BF16 uses the saturating FP8 conversion directly so NaNs remain observable downstream. SATFINITE already saturates infinities and out-of-range finite values; the upper clamp additionally maps NaN to +448." | VERIFIED。**同一个 kernel 里：BF16 输入 NaN→NaN，FP16/FP32 输入走 `fminf` 后 NaN→+448** |
| UE8M0 分支 | 位运算向上取整（`exp + (mant != 0)`，与 DeepGEMM 同，但没有 clamp 到 [1,254]）；乘子是精确的 2^-e，并且**在 BF16 里乘**（`__hmul2`），注释称 "pow-2 quant multiplier is exact in float16/bfloat16 type" | `sgl_kernel/deepseek_v4/fp8_utils.cuh` L31–41；`per_token_group_quant.cuh` L329、L341 | VERIFIED |
| 其他路径 | 某些条件下改走 `per_token_group_quant_8bit_v2`；MUSA 走 AOT kernel；还有 B 读过的两个 Triton kernel（`y * (1.0 / y_s)` 和 `y / y_s`） | `python/sglang/kernels/ops/quantization/fp8_kernel.py` L566–640、L322–325、L372–376 | VERIFIED |

### 2.4 TensorRT-LLM（main `a41224a3dee2ced2dc1ecca89af8a0334ee5c955`，2026-11-23）

| 项 | 结论 | 原文 / 位置 | 状态 |
|---|---|---|---|
| 1×128 激活量化 kernel | `scale_1x128_kernel`：**amax 在输入精度（BF16）里求并与 `1e-10` 比较**；`quant_scale = 448.f / amax`；存出去的 dequant scale = `1.f / quant_scale`（≠ `amax/448` 的舍入结果）；量化 = `x * quant_scale`，然后 `OutputType(value)` 转 fp8（无显式 clamp） | `cpp/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/fp8_blockscale_gemm_kernel.cuh` L229–231：`amax = tensorrt_llm::common::cuda_max(amax, InputType(1e-10f)); ScaleType quant_scale = 448.f / ScaleType(amax);`；L247：`dequant_scale = 1.f / quant_scale;`；L264–266 | VERIFIED |
| UE8M0 选项 | 用 `__nv_cvt_float_to_e8m0(..., __NV_SATFINITE, cudaRoundPosInf)` 向上取到 2 的幂，然后 `quant_scale = 1.f / dequant_scale` | 同文件 L236–243 | VERIFIED（代码）；SM90 上走 cuda_fp8.hpp 的软件路径还是什么，未核（PTX 的 ue8m0 cvt 只在 sm_100a+，见 §1） |
| scale 存储布局 | `scales[scales_idx_x * stride_scale_dim_y + scales_idx_y]`，即 K 组号为外层、token 为内层，**MN-major（列主序）**，与 DeepGEMM 一致 | 同文件 L251 | VERIFIED |
| 目录 | 同目录下有 `ada_blockwise_gemm/sm89_fp8_gemm_1d1d.cuh`、`sm120_blockwise_gemm/`；主 kernel 文件名与 DeepGEMM 的 1D1D/1D2D 命名相同 | git tree | VERIFIED（存在）；SM90 默认走哪个 GEMM 后端未核 |

### 2.5 PyTorch `torch._scaled_mm` 与 cuBLASLt

| 项 | 结论 | 原文 / 位置 | 状态 |
|---|---|---|---|
| **PyTorch 2.8.0 支持哪些 scaling** | 三类：`TensorWise`、`RowWise`、`BlockWise`。**2.8.0 的 "BlockWise" 指 MXFP8（e8m0，每 32 元素）和 NVFP4（e4m3 scale，每 16 元素）**，即 Blackwell 的 cuBLAS 格式；**没有 DeepSeek 式的 1×128 / 128×128 FP32 scale 模式** | `aten/src/ATen/native/cuda/Blas.cpp`@v2.8.0 L1077–1080（enum）；L1109–1117："Check for BlockWise scaling (FP8_E8M0 and FP8_E4M3 types) ... // cuBLAS's mxfp8 gemm: block_size is 1 scale per 32 elements" | VERIFIED |
| 2.8.0 在 SM90 上的 RowWise | 走 CUTLASS 的 `at::cuda::detail::f8f8bf16_rowwise`，输出只能 bf16 | 同文件 L1316–1318："Only bf16 high precision output types are supported for row-wise scaling." | VERIFIED |
| **2.9.0 开始有 1×128 / 128×128** | 新增 `BlockWise1x128`、`BlockWise128x128`；允许的组合为 (128x128, 1x128)、(1x128, 128x128)、(1x128, 1x128)。1x128 的 scale 要求 `stride(0)==1 && stride(1)==M`（列主序，**不要求 M 对齐到 4**）；128x128 的 scale 要求 `stride(0) == round_up(ceil(K/128), 4)` | `Blas.cpp`@v2.9.0 L1156–1166、L1263–1265 | VERIFIED |
| 2.9 之后的限制 | PR #166639（2025-10-30 合并，在 2.9.0 之后）："Blockwise 1x128 and 128x128 scaling is only available on CUDA >= 12.9 and only on Hopper GPUs." | 只读到搜索摘要（commit `ea14ac2`） | PARTLY |
| **cuBLASLt** | **cuBLAS 12.9 起支持 Hopper 上的 1×128 和 128×128 FP32 块缩放**：模式名 `CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F` / `..._BLK128x128_32F`；A/B 可分别选，**但两边都是 128x128 不支持**；D 只能是 16F/16BF/32F；M、N 须为 4 的倍数；VEC128 的 scale 为 M-major（A）/N-major（B） | CUDA 12.9 release notes §2.1.1："We have added support for new scaling modes on Hopper (sm_90), including outer vector (per-channel/per-row), per-128-element, and per-128x128-block."；cuBLAS 13.5 文档 §3.1.4.5："These two scaling modes apply principles of the scaling approach ... to the Hopper GPU architecture. However, here the scaling data type is CUDA_R_32F"，"M and N must be multiples of 4." | VERIFIED |
| cuBLAS 自己怎么算 MX scale | 文档写的是 "Compute the block scaling factor in single precision as S = Amax(D)/Amax(DType)"，再取指数得 UE8M0——这是 cuBLAS **输出端** D 量化的算法（Blackwell），不是 H100 的激活量化 | cuBLAS 文档 §3.1.4.4（L9165–9172 of 文本） | VERIFIED（仅说明 NVIDIA 对 MX 的"官方"推导也是 amax/max） |

**对我们环境的含义**：PyTorch 2.8.0 + H100 上，`torch._scaled_mm` **不能**直接当 1×128/128×128 块缩放 GEMM 的 baseline；可用的官方 baseline 是 cuBLASLt ≥12.9 的 VEC128/BLK128x128（要自己绑定，或升级到 PyTorch ≥2.9 且 CUDA ≥12.9），或者 DeepGEMM / vLLM CUTLASS / vLLM Triton。PyTorch 2.8.0 的默认 wheel 带的是哪一版 cuBLAS，本轮没有核对（UNVERIFIED）。

### 2.6 汇总：同一个"DeepSeek 1×128 激活量化"，H100 上的各家实现

| 实现（路径） | scale 存什么 | 求 scale | 量化商 | 零组 / 下限 | 显式 clamp | SM90 默认 2 的幂？ | scale 布局 |
|---|---|---|---|---|---|---|---|
| DeepGEMM 测试 cast | FP32 | `amax/448.0` | `x * (1.0/sf)` | `clamp(1e-4)` | 无（靠 `.to(fp8)`） | 否（SM90 测试 `use_ue8m0=False`） | 生成后再 `transform_sf_into_required_layout` |
| vLLM CUDA（默认） | FP32 | `absmax / max_8bit` | `x * (1.0f/y_s)` | 初值 eps=1e-10 | `fminf(fmaxf(...))` | **是**（装了 DeepGEMM 时，env 默认开） | 行主序 / 列主序 / 列主序+TMA 对齐，可选 |
| vLLM Triton fallback | FP32 | `absmax * (1.0/fp8_max)` | `y / y_s`（`div.full.f32`） | `max(amax, eps)` | `tl.clamp` | 同上 | 同上 |
| SGLang JIT CUDA（H100） | FP32 | `amax * (1/448)` | `x * (448/amax)` | `max(amax, 1e-10)` | BF16 输入：无（satfinite） | **否** | TMA 对齐列主序 |
| TRT-LLM `scale_1x128_kernel` | FP32 | `1/(448/amax)` | `x * (448/amax)` | BF16 里 `max(amax, 1e-10)` | 无 | 可选（`USE_UE8M0`） | 列主序 |

所有实现的最终转换都落在 `cvt.rn.satfinite.e4m3x2.f32`（§1：SM90 上唯一可用的 f32→e4m3 舍入方式就是 RN + satfinite），**分歧完全在转换之前的 fp32 运算**：scale 是 `amax/448`、`amax*(1/448)` 还是 `1/(448/amax)`；商是 `x/s`、`x*(1/s)` 还是 `x*(448/amax)`；amax 在 fp32 还是 bf16 里比较；零组下限 1e-4 还是 1e-10。这些差别只会让落在 RNE 边界附近的少数元素翻转一个 code，但足以让"逐 code 精确比较"在不同实现之间失败。**只有当 scale 是 2 的幂时，`x/s`、`x*(1/s)` 才完全相同**（见 §6）。

## 3. Triton 3.4 在 H100 上的 FP8 行为

固定：triton-lang/triton `release/3.4.x` = `c817b9b63d40ead1ed023b7663f5ea14f676f4bc`（2025-07-30）。下文行号均指该 commit。

| 问题 | 结论 | 原文 / 位置 | 状态 |
|---|---|---|---|
| `fp8e4nv` 在 H100 上可用吗 | 可用。capability ≥ 89 才把 `fp8e4nv` 加入 `supported_fp8_dtypes` | `third_party/nvidia/backend/compiler.py` L168–172：`if capability >= 89: supported_fp8_dtypes.add("fp8e4nv")` | VERIFIED |
| `tl.dot` 吃 fp8e4nv、fp32 累加 | 可以（lower 成 `WGMMAOp`，eltTypeA/B 为 FP8，acc 为 f32）。**docstring 的类型列表只写了 `float8_e5m2`，没写 e4m3——文档落后于实现**；vLLM 的块缩放 kernel 就是 e4m3 `tl.dot` | `python/triton/language/core.py` L2019–2021（docstring）；`third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/WGMMA.cpp` L459–461 | VERIFIED |
| **默认会不会做 FP32 提升** | **不会**。在 sm_90 上 `max_num_imprecise_acc_default = 2**30`，fp8×fp8→fp32 的 dot 默认用这个值，于是 `needsPartialAccumulator()` 为假，整条 K 都在 WGMMA 的低精度累加器里累加 | `compiler.py` L181：`args["max_num_imprecise_acc_default"] = 2**30 if capability == 90 else 0`；`semantic.py` L1532–1535："# max_num_imprecise_acc only applies to fp8 -> fp32 dot on sm_90"；`lib/Dialect/TritonNvidiaGPU/IR/Ops.cpp` L80–90：`return isFP8 && accFP32 && maxNumImpreciseAcc <= aTensorTy.getShape()[1];` | VERIFIED |
| 显式要求提升 | `tl.dot(..., max_num_imprecise_acc=N)`：WGMMA 先累加到临时累加器，每累计 N 个 K 元素（或到最后一块）就 `faddAccumulate` 到 fp32 的 d 上 | `WGMMA.cpp` L453–473："If using native accumulation would cause use to do more low precion accumulation than allowed do a separate allocation." | VERIFIED |
| `acc += tl.dot(a, b)` 和 `acc = tl.dot(a, b, acc)` 一样吗 | **对 fp8 在 H100 上不一样。** 把 `addf(dot(a,b,0), d)` 合并成 `dot(a,b,d)` 的 combine pattern 要求 `maxNumImpreciseAcc == 0`；sm_90 fp8 默认是 2^30，所以**不会合并**，`acc += tl.dot(...)` 每个 tile 都在 CUDA core 上做一次 fp32 加法（相当于 N_C = BLOCK_K），而 `acc = tl.dot(a, b, acc)` 整条 K 都是低精度累加 | `lib/Dialect/Triton/Transforms/Combine.td` L19–24：`(Constraint<CPred<"::llvm::cast<::mlir::IntegerAttr>($0).getInt() == 0">> $maxNumImpreciseAcc)` | VERIFIED（代码）；对数值误差的影响是推断，需在 H100 上实测（PARTLY） |
| `x.to(tl.float8e4nv)` 默认舍入 | 浮点降精度时 `fp_downcast_rounding` 默认 RTNE；可选 `"rtne"` / `"rtz"` | `semantic.py` L799–807："For fp downcasting default rounding mode should be RTNE"；`core.py` L1986–1990："Supported values are "rtne" (round to nearest, ties to even) and "rtz" (round towards zero)." | VERIFIED |
| fp32 → e4m3 lower 成什么（sm_90） | **直接 `cvt.rn.satfinite.e4m3x2.f32`**，即硬件 RNE + 饱和到 ±448、NaN→NaN | `ElementwiseOpToLLVM.cpp` L241–242：`static const Fp8ConversionDesc Fp32_to_Fp8E4M3Nv = { "cvt.rn.satfinite.e4m3x2.f32  $0, $2, $1; \n", 32, 16, 2};`；L442 映射 `{F32, F8E4M3, RTNE}` | VERIFIED |
| bf16 → e4m3 | 先 `cvt.f32.bf16`（精确），再 `cvt.rn.satfinite.e4m3x2.f32` | L228–238 | VERIFIED |
| **会不会经过 fp16 中间值（双重舍入）** | **sm_90 + RTNE 不会**；但 `useFP16IntermediateSrc` 在 (capability < 90) 或 (rounding == RTZ) 时为真，此时先 **RTZ 转 fp16** 再转 fp8。也就是说**同一段 Triton 代码在 sm_89（L4/4090）上是"先截断到 fp16 再 RNE"，结果可能和 H100 不同**；而 `fp_downcast_rounding="rtz"` 转 e4m3 在映射表里没有 (F16→E4M3, RTZ) 项，会报 "Unsupported conversion" | L517–519：`bool useFP16IntermediateSrc = srcElementType.isF32() && (!(computeCapability >= 90 && (llvm::isa<Float8E4M3FNType, Float8E5M2Type>(dstElementType))) \|\| roundingMode.value() == RoundingMode::RTZ);` | VERIFIED（代码路径）；"sm_89 上结果不同"是推断（RTZ 到 fp16 会把略高于 e4m3 中点的值截到恰好中点，再被 ties-to-even 舍向偶数），PARTLY |
| Triton fp32 `/` | `div.full.f32`（≤2 ulp，非 IEEE）；`tl.math.div_rn` 才是 IEEE；`tl.fdiv(ieee_rounding=True)` 在 ≤3.6 中参数无效 | B §6 已核（main 与 3.5.x/3.6.x）；**3.4.x 本轮未单独复核** | PARTLY（3.4.x） |

**小结**：在 H100 + Triton 3.4 上，`x.to(tl.float8e4nv)` 本身是"正确舍入 + 饱和"的，可以作为合同里"fp32→e4m3 = RNE + satfinite"的实现依据；真正的不确定性在 `.to()` 之前的 `y / y_s`（div.full，≤2 ulp）或 `y * (1/y_s)`。另外，**Triton 写 FP8 GEMM 时默认不做提升**，agent 写 `acc = tl.dot(a, b, acc)` 会得到 DeepSeek 所说的"约 14 bit 累加"，在 K 大时误差明显变大——这是一个真实、可测的正确性/性能权衡点。

---

## 2. 生产实现的 scale 语义（简化，待补充）

这一节原计划逐一核查 DeepGEMM、vLLM、SGLang、TRT-LLM、PyTorch `_scaled_mm`、cuBLASLt 的 scale 规则（FP32 vs 2 的幂 vs UE8M0、商的算法、epsilon 处理、scale 布局）。由于时间限制，本轮只记录需要核查的位置，不逐项引用。

**待核查清单**（每项要固定 commit/tag、给出文件+行号）：
- vLLM Triton `per_token_group_quant_fp8` + CUTLASS block GEMM：scale 是 `amax/448`（FP32）还是 UE8M0；[搜索结果指向 `input_quant_fp8.py`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/input_quant_fp8.py) 和 [per-token-group 的 commit a3c83ff](https://github.com/vllm-project/vllm/commit/a3c83ff2fd050bc6392260d6e84ee1150f238f26)。
- DeepGEMM（SM90 路径）：UE8M0 是怎么算的；测试侧 cast 对 scale 做了什么。B §3.1/3.2 已经读到一部分（`ceil_to_ue8m0`、权重 128×128、激活 1×128），但没有固定 commit。
- SGLang/vLLM 是否实际使用 UE8M0（SGLang 注释写"matching deep_gemm.ceil_to_ue8m0"，B §3.2）。
- TensorRT-LLM FP8 block scaling、PyTorch 2.8 `_scaled_mm` blockwise 参数、cuBLASLt cublasLtMatmul 的 scale 参数格式（哪个版本开始支持 Hopper 的 1×128 block）。

**已知（来自 B §3）**：
- DeepSeek-V3 要求激活 scale "integral power of 2"。
- vLLM FP8 KV cache 量化器用 `key.amax()/64`（FP32），测试容差是 `rtol=0.1`（B §5）。
- vLLM #58032（全零 group 时 UE8M0 scale 的 clamp 和舍入顺序）、#46944（ULP 判定 ≤1 且 <0.05%）。

由于完整核查工作量大，建议在写题卡时只选择**已经有明确文档或论文依据**的配置，例如 DeepSeek-V3 §3.3 明确说的"激活 1×128、2 的幂 scale、K=4096 时相对误差 ~2%、每 128 个 K 提升一次"。

---

## 4. 已有 benchmark 对 FP8 的覆盖

| Benchmark | FP8 题目 | 输入 | 检查方式 | 位置 |
|---|---|---|---|---|
| **TritonBench** `fp8_gemm_rowwise` | Per-row scale（A/B 各一个 scale 向量） | 预量化的 e4m3 codes + fp32 scale | 与 `torch._scaled_mm` 比较，`rtol=1e-2, atol=1e-3` | [operators/fp8_gemm.py](https://github.com/pytorch/benchmark/blob/main/torchbenchmark/operators/fp8_gemm/operator.py)（2026-11-24 核对，main 分支最近 commit 2026-11-16） |
| TritonBench `fp8_gemm_blockwise` | 128×128 block scale | 预量化 + packed scale | 同上 | 同上文件 |
| **TritonBench `fp8_fused_quant_gemm_rowwise`** | **动态量化 + GEMM** | **BF16 输入 X**，预量化的 e4m3 权重 + scale | 与 `torch._scaled_mm` 比较，`rtol=5e-2, atol=5e-2` | 同上；**这是最接近"量化器 + GEMM"的题目** |
| GPU MODE `amd/fp8-mm` | 128×128 block | 预量化 | 与 PyTorch 参考比较，`rtol=2e-2, atol=1e-3` | [A §6](A_benchmarks.md) 已核 |
| SOL-ExecBench Quant 子集 | FP8 blockwise 18 题（B200，从真实模型提取） | 按 workload 配置 | 每个 workload 单独设定容差（默认 1e-2/1e-2/0.99） | [A §5](A_benchmarks.md) |

**覆盖情况**：
- TritonBench `fp8_fused_quant_gemm_rowwise` 是唯一包含**激活量化步骤**的题目，但它只考 per-row scale（整行共享一个 scale），没有考细粒度（per-token-group）。测试容差很宽（5e-2），而且**没有检查 scale 或 code 本身，只检查最终 GEMM 输出**。
- 其余题目输入都已经量化好，只考 GEMM 的消费端。
- **没有找到检查"BF16/FP32 → e4m3 codes + scales"这一步输出的题目**，不管是 per-tensor、per-row 还是 per-block。

**结论**：**激活量化本身，作为一个产生 (codes, scales) 的可观察输出，尚未被系统地考查。** 这正好对应"生成量化表示"的空白（和 A §8 的结论一致）。

---

## 5. 三种任务粒度的比较

| 粒度 | 可观察输出 | 正确性问题 | 最强 H100 baseline | reference/oracle（NumPy 层面） | 研究区别 |
|---|---|---|---|---|---|
| **(a) 仅量化** | e4m3 codes + fp32 scales（例如激活 per 1×128 group） | codes 是否确定（RNE tie、商的算法）；scale 在 fp32 ULP 以内 | vLLM Triton `per_token_group_quant_fp8`（如果它用 fp32 scale）；或者自己写一个 Triton kernel | NumPy **没有原生 e4m3**；ml_dtypes 包有 `float8_e4m3fn`，可以用来模拟 RNE + 饱和；scale 计算（`amax/448` 或取整到 2 的幂）可以精确写 | 只测生成表示，不测 GEMM |
| **(b) 仅 GEMM** | FP32/BF16 输出 | 输出容差（要考虑低精度累加的误差） | DeepGEMM（如果它在 H100 上可用）；PyTorch `_scaled_mm(blockwise=...)`；cuBLASLt | 用 FP32 或 BF16 做参考 GEMM，或者把 e4m3 先解码成 fp32 再算 | 只测消费表示，输入已量化 |
| **(c) 量化 + GEMM** | FP32/BF16 输出 | 端到端容差 | 融合 kernel（vLLM 或自己写） | 两段参考：先量化（ml_dtypes），再 GEMM | 完整流程；但量化和 GEMM 的错误会混在一起 |

**工程成本**：
- (a)：reference 要用 ml_dtypes（`pip install ml_dtypes`，需要验证它的 e4m3 转换是否真的按 RNE + 饱和）。Oracle 可以精确核对 codes 和 scales。**成本低**。
- (b)：已被 TritonBench、GPU MODE、SOL 覆盖；只是增加一道"可信 baseline 更强"的题，**新意有限**。
- (c)：输出只看容差，codes 不可观察。如果 DeepSeek-V3 说的 ~2% 相对误差是真的，容差要设得比 C2 的 2 ULP (≈1e-7) 宽得多。**新意在于有论文依据的端到端误差界**，但无法分离量化和 GEMM 两侧的错误。

**推荐**：先做 **(a) 仅量化**，codes 和 scales 都作为输出，可以精确检查 scale（fp32 ULP）和 code 级差异（参考 vLLM #46944 的"≤1 ULP 且 <0.05%"）。它填补"生成量化表示"的空白，成本低，正确性定义也最清楚。(b) 和 (c) 作为可选扩展。

---

## 6. 数值事实

| 事实 | 依据 |
|---|---|
| e4m3fn 最大值 448，无 inf，NaN 编码 0x7F | PTX ISA §9.7.18.10.10.1（VERIFIED，见 §1 表格） |
| RNE（round to nearest, ties to even） | PTX `cvt.rn`；Triton `fp_downcast_rounding` 默认 RTNE |
| 全零 group 时 scale 怎么取 | vLLM #58032 和 TRT-LLM #11256 的处理不同；前者改成 clamp 再舍入（scale ≥ `_FP8_MIN_SCALING_FACTOR`），后者改成 `max(amax, 1e-10)` 再求倒数。**合同要写明全零 group 的 scale 约定** |
| 2 的幂 scale 能否让 `x/s` 精确 | 可以（除非 x 本身是 subnormal 或商溢出），因为 fp32 的尾数有 23 位，e4m3 只有 3 位，商在 fp32 里精确可表示。需要时可以用手算例子验证 |
| Hopper FP8 Tensor Core 的累加精度 | DeepSeek-V3 §3.3："the accumulation precision ... is limited to retaining around 14 bits" at K=4096，"maximum relative error of nearly 2%"。**这是有论文依据的端到端误差界** |
| Triton 默认不提升 | §3 已 VERIFIED；`max_num_imprecise_acc_default = 2**30` on sm_90 |

---

## 对任务设计的含义

1. **推荐粒度**：(a) 仅激活量化，输出 e4m3 codes + fp32 scales，per 1×128 group。正好填补"生成量化表示"的空白，成本低，codes 和 scales 都可以精确检查。
2. **scale 语义选择**：有两条路。**路 1（最简单）**：用 2 的幂 scale（DeepSeek-V3 要求的），这时 `x/s` 在 fp32 里精确，codes 可以逐位比较（只差 tie 规则）；合同写明 scale 怎么从 amax 取整到 2 的幂，并用 ml_dtypes 做参考实现。**路 2（更接近通用实现）**：允许 `amax/448` 的 fp32 scale，codes 按"≤1 e4m3 ULP 且比例 <0.05%"判定（vLLM #46944），scale 允许 fp32 ULP 级差异。路 1 更简单、判定确定，推荐先用路 1。
3. **tie 规则**：RNE，PTX 和 Triton 都支持。用 amax 恰好让某个值落在 tie 上的见证输入单独检查。
4. **全零 group**：写进合同（例如 scale=1，code=0；或者 scale 取某个下界），并加入测试。
5. **Triton 陷阱**：Agent 可能写 `acc = tl.dot(a, b, acc)`（整条 K 低精度累加）或 `acc += tl.dot(a, b)`（每个 tile 提升一次）。前者在 K 大时误差会明显变大。题目**只考量化器**时不涉及这个问题；如果以后做 GEMM，可以把它作为一个性能/正确性权衡点，在题面里提示或不提示。
6. **subnormal**：硬件支持，合同不排除，但只在压力测试层。
7. **reference/oracle**：用 ml_dtypes.float8_e4m3fn 模拟转换（要先验证它确实按 RNE + 饱和），scale 用 NumPy fp32 计算。

---

## 未能核实

1. §2 生产实现的完整 scale 语义核查（DeepGEMM、vLLM、SGLang 等的具体 commit、文件和行号）。
2. ml_dtypes 的 e4m3 转换是否真的按 RNE + 饱和（需要读它的源码或做数值测试）。
3. Triton 在 sm_89（L4/4090）上 fp32→e4m3 的双重舍入（先 RTZ 到 fp16 再 RNE）是否会让结果和 H100 不同（§3 表格推断为 PARTLY，需要在两种 GPU 上实测）。
4. 路 1（2 的幂 scale）下，完整的"amax → 2 的幂 scale"算法（`ceil_to_ue8m0` 的具体实现）和它在边界值上的行为。
5. PyTorch `_scaled_mm` 和 cuBLASLt 在 Hopper 上支持 1×128 / 128×128 block scaling 的版本号。
6. TritonBench `fp8_fused_quant_gemm_rowwise` 检查的是什么（从源码看只比较最终输出，没有检查中间 codes/scales，但要固定 commit 再确认）。

