# Quant-Bench 量化工作负载生成研究与设计稿（B1 · B3 · Task C）

> **作者模块**：`workload-designer`（Direction 4）  
> **状态**：Phase 1 研究设计稿与 CPU 验证原型（预留 `[SLOT: qserve-stats]` 与 `[SLOT: sol-auditor / sol-code-analyst]` 接口供总报告合流）  
> **证据标签约定**：  
> - `[已确认事实 / Fact]`：直接核验自固定论文版本、固定 commit 源码、R1 已验证产物或本轮 CPU 实测。  
> - `[推导意图 / Inferred Intent]`：由源码/论文机制与数值原理推导出的工程意图或影响。  
> - `[设计建议 / Design Recommendation]`：面向 Quant-Bench v1 的可执行设计建议。  
> - `[局限与未验证假设 / Limitations & Unverified Hypotheses]`：当前缺少实测支撑或暂缓冻结的边界。

### 固定版本与本地证据基线

| 来源 | 固定版本 / Commit / Revision | 本稿核验位置 |
|---|---|---|
| QServe 论文 | `arXiv:2405.04532v3` | §4.1 Eq.(4)–(5) & Fig. 6；§4.2–§4.3；§5.1–§5.2 & Fig. 11–14；§6.1 |
| `mit-han-lab/omniserve` | `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` | `w4a8_linear.py:17-283`, `gemm_cuda.cu:230-331,605-707`, `activation.py:19-78`, `activation_kernels.cu:10-97`, `fused_kernels.cu:57-233`, `utils.cuh:79-84`, `llama_w4a8_unpad.py:66-420`, `setup.py:21-35`, `checkpoint_converter.py:78-120` |
| `NVIDIA/SOL-ExecBench` 代码 | `a9fa0804c793d438e70850c33fe34426e66d53dd` | `src/sol_execbench/core/data/workload.py:27-143`, `core/bench/io.py:360-470`, `driver/templates/eval_driver.py:374-645` |
| `mit-han-lab/Llama-3-8B-QServe-g128` | `ade8a3884742fb31bcb76fd98cd4ed589aa58a70` | 经 R1 `0d94bca` 提取并验证的第 0 层 `o_proj`/`qkv_proj`/`down_proj`（`artifacts/qserve/layers.json`） |
| 本地 R1 验证工作树 | `qserve-r1` (`0d94bca`) | `validation/qserve/{draft_reference.py,scalar.cpp,layers.py,numerical.py,common.py}` 与已编译 `artifacts/qserve/scalar.so` |
| 关键外部文献 | SmoothQuant (`arXiv:2211.10438`), LLM.int8() (`arXiv:2208.07339`), Massive Activations (`arXiv:2402.17762`), Fishman et al. FP8/SwiGLU (`arXiv:2409.12517`), KernelBench (`arXiv:2502.10517`), KernelBench-X (`arXiv:2605.04956v2`), SOL-ExecBench (`arXiv:2603.19173`) | 详见第 3 节文献锚定 |

---

## 1. Task 1 与 Task 2 的精确数学合同、物理不变量与数值陷阱审计

### 1.1 Task 1：`qserve_w4a8_g128_gemm`（无偏置 W4A8 G128 GEMM）

`[已确认事实 / Fact]` **精确外部 ABI**（核验自 `w4a8_linear.py:43-139`、`gemm_cuda.cu:635-707`、`qserve_w4a8_task_design.md`）：

- **输入（6 个同设备、行主序连续、16 字节对齐张量）**：
  1. `A: int8[M, K]` — 每 token 激活整数码（对称动态量化常规输出 `[-127, 127]`；合同接受完整有符号 `int8` `[-128, 127]`）。
  2. `qweight: int8[N, K/2]` — `int8` 物理字节容器，按 OmniServe `32×32` 计算感知重排装箱，每字节存两个无符号 4-bit 码 `q ∈ [0, 15]`（低半字节为 `u=0` 通道，高半字节为 `u=1` 通道；字节符号位**不**代表权重符号）。
  3. `s2_zeros: int8[K/128, N]` — 重排后的组偏移字节，存储 `low8(-z · s2)`（二补码低 8 位，`w4a8_linear.py:257-282`）。
  4. `s2_scales: int8[K/128, N]` — 同序重排后的组整数尺度，在 CUDA 中按**无符号字节**零扩展读取 `s2 = packed_scales & 0xFF ∈ [1, 255]`（`gemm_cuda.cu:303`）。
  5. `s1_scales: float16[N]` — 逻辑输出通道次序的 FP16 尺度，有限非负。
  6. `ascales: float16[M]` — 逻辑 token 行次序的 FP16 尺度，有限非负。
- **输出**：`Y: float16[M, N]`，无偏置。
- **形状域（暂定）**：`1 ≤ M ≤ 4096`，`64 ≤ N ≤ 32768`（`N % 64 == 0`，源于 `CTA_N=64` 无尾列谓词），`256 ≤ K ≤ 32768`（`K % 128 == 0`，源于 `G=128` 及 `STAGES-1` 无条件流水线预取）。官方 CUDA 四条分派边界：`M < 128` (`CTA 32×64×128, 3 stages`)、`M == 128 ∧ K ≤ 4096` (`64×64×64, 4 stages`)、`M == 128 ∧ K > 4096` (`64×64×128, 3 stages`)、`M > 128` (`128×64×64, 4 stages`)（`gemm_cuda.cu:659-706`）。

`[已确认事实 / Fact]` **四条强制合法性不变量与常见生成陷阱**：

| 不变量 / 陷阱 | 数学/物理约束 | 若违反或未覆盖的后果 | 源码与实验证据 |
|---|---|---|---|
| **I1. 无跨字节进位** | 每组每个码满足 $q \cdot s_2 \le 255$ | CUDA 用 32-bit 整型乘法 `loaded_0 * scale_0` 同时乘 4 个 byte lane；任一 lane 超过 255 会向相邻通道进位污染。 | `gemm_cuda.cu:305`；R1 `layers.json` 三层真实最大 $q\cdot s_2 = 225 \le 255$ |
| **I2. 有符号 INT8 可重建域** | 每组存在 $z \in [0,15]$ 使 $-128 \le (q-z)s_2 \le 127$ 且 `s2_zeros` 存 $\text{low8}(-z\cdot s_2)$ | 若超出 $[-128, 127]$，`__vadd4` 模 256 后产生符号回绕；`w4a8_linear.py:176-179` 断言 $[-128,127]$。 | QServe §4.1 Fig. 6；R1 `layers.json` 三层真实 $W_8 \in [-121, 121]$ |
| **I3. 偏移字节回绕与无符号尺度符号位** | 当 $z \cdot s_2 > 128$ 时，`low8(-z·s2)` 存为**正** `int8` 字节（如 $s_2=16, z=12 \Rightarrow \text{low8}(-192)=+64$）；当 $s_2 \ge 128$ 时，`s2_scales` 存储字节为负 `int8` | **Stage 1 `draft_reference.py:7` 仅采样 `s2 ∈ [1, 8]`，完全无法触发 `z·s2 > 128` 偏移回绕，也无法触发 `s2 ≥ 128` 符号位！** 若候选把 `s2_scales` 按有符号扩展或把 `s2_zeros` 直接宽整数相加，在 Stage 1 生成器下全部漏检。 | `draft_reference.py:7`；`qserve_w4a8_task_design.md:48,54`；R1 `numerical.py:37-38` |
| **I4. 累加与 FP16 输出有界及双舍入** | $\|D_{mn}\| \le K\cdot 128^2 \le 5.37\times 10^8 < 2^{31}$（INT32 无溢出）；须保证 $Y = \text{FP16}(\text{FP32}(D)\cdot(\text{FP32}(s_1)\cdot \text{FP32}(a_{\text{scale}})))$ 有限；允许合法实现间 `4u` ($4\cdot 2^{-24}$) 舍入前误差 | 随机大 `s1`/`ascales` 易导致 FP16 溢出为 `±Inf`；严格逐元素相等在 R1 留出集误拒 9/52 合法等价实现，而统一放宽 1 ULP 会漏掉系统性向零偏一步变异（13/13 漏检）。 | `gemm_cuda.cu:622-627`；R1 `qserve_tolerance_calibration.md:18-28` |

> **关键区分（`[已确认事实 / Fact]`）**：QServe §4.1 的保护区间 `[-119, 119]` 是**离线 Stage-1 量化**的约束（确保 Stage-2 组尺度 $s_2 \le 16$ 时，舍入重建 $\hat{q}_{s8} \le q_{s8} + s_2/2 \le 119+8 = 127$），而**不是**运行时消费者只接受 `[-119, 119]`。真实 Llama-3-8B G128 解码出的 $W_8$ 实测为 `[-121, 121]`（已超出 119），运行时合法域为完整 `[-128, 127]`。

---

### 1.2 Task 2：`qserve_silu_mul_quant_a8`（SwiGLU + 动态逐 Token INT8 激活量化）

`[已确认事实 / Fact]` **源码溯源与关键架构发现**（核验自 `omniserve@02b2925aa6fa3b92b06316a1524b7f38922cd9c8`）：

- 在 `LlamaMLP`（`llama_w4a8_unpad.py:66-112`）中，`group_size=128` 分支实例化 `SiluAndMulQuant(act_sum=False)`，消费 `gate_up_proj` 输出的 `FP16 [M, 2D]`（前半 `[:, :D]` 为 `gate`，后半 `[:, D:]` 为 `up`），输出 `A_q: int8[M, D]` 与 `ascales: float16[M]`，紧接送入 `down_proj`（Task 1）。
- **重要源码发现（论文叙述 vs 实际实现分叉）**：尽管 QServe 论文 §5.1（`2405.04532v3.pdf.txt:441-445`）称“将激活量化融合进第二个 FFN 层之前的激活核”，但在固定 commit `02b2925a` 中，W4A8 运行路径 `SiluAndMulQuant.forward_wo_act_sum`（`activation.py:66-77`）**实际是未融合的两次独立 CUDA 启动**：
  1. `activation_ops.silu_and_mul(out, x)` → `silu_and_mul_kernel<half>`（`activation_kernels.cu:10-30`）：在 FP32 计算 `silu(x)` 后**强制转回 FP16**，乘以 `y` 再将中间结果 `out: fp16[M, D]` 写回 HBM；
  2. `fused_kernels.invoke_quant(A_q, out, ascales)` → `quant_kernel<half, at::Half*, true>`（`fused_kernels.cu:58-87`）：从 HBM 重读 `out: fp16[M, D]`，按每行一个 CTA（`blockDim.x = min(D, 1024)`）在 FP32 做 `blockReduceMax(|val|)`，写 `scale[m] = __float2half_rn(amax / 127.0f)`，并用**未舍入的 FP32** `tmp_scale = 127.0f / s_amax` 经 `cvt.rni.sat.s8.f32`（`utils.cuh:79-84`）写 `A_q`。
  *(注：`activation_kernels.cu:34-80` 的 `dequant_silu_and_mul_quant_kernel` 仅面向 W8A8 `int32` 输入与 `float32` scale，且仍写全局 `tmp[M, D]`，并非 W4A8 路径。另外，`LlamaAttention.forward` 在 `o_proj` 前独立调用同一 `quant_kernel`，因此 Task 2 第二阶段的全部量化陷阱与 Stage 0 审计的独立 `invoke_quant` 完全同源。)*
- `[推导意图 / Inferred Intent]` **极高的核优化价值**：允许候选自由决定是否融合（`SiluAndMul` + 动态 per-token A8 量化合为单核），可直接消除 `[M, D]` FP16 中间张量的整次 HBM 读写（对 Llama-3-8B `D=14336`，单层省去 `56 KB/token` 的内存流量），但同时引入了**未融合 FP16 中间值 vs 融合 FP32 中间值**的语义分叉风险！

`[已确认事实 / Fact]` **Task 2 的七大数值/语义边界陷阱（含本轮 CPU 原型定量验证）**：

| # | 陷阱名称 | 精确机制（源码定位） | 本轮 CPU 实证（`generators_proto.py` / `validation_output.json`） | 对数据生成与合同的硬要求 |
|---|---|---|---|---|
| **T1** | **未融合 FP16 中间值溢出 vs 融合 FP32 有限** | `silu_and_mul_kernel` 将 `silu(g)*u` 落盘为 FP16（上限 `65504`）；融合候选在 FP32 寄存器保持乘积。 | **Trap A** (`g=300, u=300`，均远小于 65504)：未融合 FP16 溢出为 `scale=inf`；融合 FP32 正常给出 `scale=708.5, codes=[127, 0]`。 | 合法域必须约束 $\max_j |\text{SiLU}(g_j) u_j| \le C_{\text{cap}} < 65504$（建议常规 `≤ 32768`，压力 `≤ 48000`），避免合法输入在官方未融合基线上溢出。 |
| **T2** | **未融合 FP16 双舍入 vs 融合 FP32 精度** | `silu(g)` 先转 FP16 再乘 `u` 再转 FP16，相对 FP32 引入约 `~1e-3` 误差。 | 在 `swiglu_channel_outlier` 与 `massive_token_outlier`（各 4096 元素）上，未融合 FP16 与融合 FP32 仅 **0.12%–0.15%**（5–6 处）码值差 ±1，**100% 落在半整数 tie-band 内**（`diffs_outside_tieband=0`），`max_scale_rel_diff ≤ 8.68e-4`。 | 分布样本不能用零容忍逐字节相等比码，须用 **scale 紧密检查 + tie-band ±1 容忍**；另配 **tie-safe 确定性见证**（0 码差异、0 scale 差异）做精确比码！ |
| **T3** | **全零行与“非零大负 `gate` 隐式零行”** | `fused_kernels.cu:83` 无 `s_amax == 0` 保护：`127.0f / 0.0f = +Inf`，`0.0f * +Inf = NaN`（仅依赖 PTX `cvt.rni.sat.s8` 将 NaN 转 0，PyTorch/C++ 属未定义行为）。更隐蔽的是 SwiGLU 特有现象：当整行 `gate ≤ -21` 时，$\text{SiLU}(-21) \approx -1.59\times 10^{-8} < 2^{-25}$，在 FP16 下溢为精确 `-0.0`！ | **Trap B** (`gate=[-21,-21], up=[1.0,-0.5]`，**全部非零有限输入**)：未融合 FP16 产出 `scale=0.0, codes=[0, 0]`；融合 FP32 保持 `amax=1.59e-8 > 0`，产出 `scale=0.0, codes=[-127, 64]`（**127 级码值分歧**！）。 | 常规合法域必须要求每行 `amax_m ≥ amax_min`（建议 `≥ 1e-2`），避免全零行与大负 `gate` 下溢分叉；全零行语义需作为合同扩展显式冻结后再单独测。 |
| **T4** | **FP16 `ascales` 次正规数与完全下溢** | `scale = FP16(amax / 127)`；当 `amax < 127 · 2^{-25} ≈ 3.785e-6` 时 `ascales` 下溢为 `0.0`，而 `quant_kernel` 用 FP32 `127/s_amax` 仍输出 `±127` 码！当 `3.785e-6 ≤ amax < 127 · 2^{-14} ≈ 7.75e-3` 时，`ascales` 为 FP16 次正规数（尾数退化至 1–10 bit），而 `tmp_scale` 仍为全精度 FP32。 | **Trap C** (`gate=[1e-3,0], up=[1e-3,0]`，`amax ≈ 5e-7`)：融合 FP32 输出 `scale=0.0, codes=[127, 0]`（下游乘 scale 后整行静默归零）。 | `v1` 合法域应保证 `amax_m ≥ 1e-2`（确保 `ascales` 落在正规 FP16 区 `≥ 7.8e-5`）；次正规区行为单列合同审查项（对应 Stage 0 Q4）。 |
| **T5** | **未舍入 FP32 `127/amax` vs 舍入后 FP16 `1/scale` 及 `--use_fast_math`** | `quant_kernel` 用未舍入 `127/s_amax` 生成码，另将 `amax/127` 舍入存 FP16；且 `kernels/setup.py:33` 开启 `--use_fast_math`（`__expf` 与 `__fdividef` 有 ~2 ULP 误差）。若候选先存 FP16 `scale` 再除 `float(scale)`，二者在 `±127` 处最多差 `0.062` 量化步长。 | 在 `witness_latecol_tiesafe`（8×11008 = 88,064 元素，设计距半整数边界 `≥ 0.15`）上，未融合 FP16 与融合 FP32 **逐元素 0 差异**。 | 明确 Task 2 合同是否接受两种合法量化路径（用 `s_amax` 或 `float(scale)`），并以此定标 tie-band 宽度（≥ `0.08` 可同时容纳 FP16 中间值、`fast_math` 与 `scale` 舍入重用，仍能 100% 拦住任何系统偏移或错 scale）。 |
| **T6** | **i.i.d. 高斯掩盖跨 Warp / 多步长归约 Bug** | `quant_kernel` 固定 `blockDim.x = min(D, 1024)`；对 Llama-3-8B `D=14336`，每线程循环 **14 个步长**。在 i.i.d. $N(0,1)$ 下，仅前 1024 列的最大值（~3.5）与全部 14336 列的最大值（~4.1）仅差 ~15%，漏掉后 13 步长或跨 warp 归约的 Bug 极易逃过宽松阈值。 | 在 `witness_latecol_tiesafe`（`D=11008`）将唯一行极值 `-127` 埋在最后一列 `j = D-1 = 11007`（第 11 个步长、最后活跃 warp），漏步长或漏跨 warp 归约会使 `amax` 瞬间偏差 ≥ 25%–100%。 | 必须在 Task 2 正确性见证中**强制将主导极值置于末尾步长与高号 warp（如 `j = D-1`）**。 |
| **T7** | **漏取绝对值（负极值）与非 2 次幂 `D`** | SwiGLU 中 `g > 0, u < 0` 产生大负值；若核函数误用 `max(h)` 替代 `max(|h|)`，负主导行会完全算错 scale。此外 Llama-2-7B `D=11008`（`11008 % 1024 = 768`）、Llama-2-13B `D=13824`、Llama-3-8B `D=14336` 均非 2 的幂，末步长存在部分 warp 活跃。 | `witness_latecol_tiesafe` 使用 `D=11008` 且令每行唯一极值为负（`c[d-1] == -127`），同时在 `j%5==0` 注入负 `gate=-4.0` 验证 SiLU 负半轴抑制。 | 性能与正确性集均须覆盖非 2 次幂 `D=11008` 及负主导极值行。 |

---

## 2. Task B1：Task 1 权重生成四种方法的系统对比分析

围绕 Task 1（QServe W4A8 G128 GEMM）的静态权重四元组 `(qweight, s2_zeros, s2_scales, s1_scales)`，以下从全部 6 个评估维度对比 4 种生成路线。

### 2.1 四种方法六维对比总表

| 评估维度 | 方法 1：直接生成合法逻辑参数 `(q, z, s2, s1)` + 官方 Packer | 方法 2：合成浮点权重 `W_fp` → 2 阶段 QoQ Progressive Quant + 官方 Packer | 方法 3：使用真实量化 Checkpoint 权重（`safetensors` 切片） | 方法 4：基于真实统计量 / 联合分布的重采样合成 |
|---|---|---|---|---|
| **1. 合法性与算法保真度** | **ABI 100% 合法，但无量化算法保真度**。只要显式施加 $z \le \min(15, \lfloor 255/s_2 \rfloor)$ 及 $q \in [\max(0, z-\lfloor 128/s_2\rfloor), \min(15, z+\lfloor 127/s_2\rfloor, \lfloor 255/s_2\rfloor)]$，可精确覆盖完整合法域（含 $z\cdot s_2 > 128$ 回绕与 $s_2 \ge 128$）。但 `(q, z, s2)` 间没有来自连续权重投影的自然耦合。 | **高算法保真度**。严格执行 QServe §4.1 Stage-1 通道 `[-119, 119]` 保护量化 + Stage-2 组内 U4 量化；本轮 CPU 实测（`192×512`）自动再现真实权重的关键特征：$s_2 \in [8,16]$、$W_8 \in [-121, 120]$、$\max(q\cdot s_2) = 225$！**但盲区显著**：零均值高斯权重使 $z \in \{7,8\}$，导致 **`offset_wrap_groups = 0`**（从不触发 `z·s2 > 128` 偏移回绕或 $s_2 \ge 128$）！ | **最高真实系统保真度**（来自官方 `Llama-3-8B-QServe-g128` 真实离线校准 + GPTQ/裁剪/通道重排）。R1 已核验第 0 层 3 投影全部 786,432 组 100% 合法且唯一 $z$ 可逆。**同样存在边界盲区**：真实权重仅用 $s_2 \in [2, 16]$、$W_8 \in [-121, 121]$、`max(q·s2)=225`，未覆盖 $W_8=-128$ 或 $s_2 \ge 128$。`[SLOT: qserve-stats 核验真实 checkpoint 的 offset_wrap_groups 比例与 s2/z 联合分布]` | **高度取决于采样单元（Sampling Unit）**。若独立按边缘分布采样 `q`, `z`, `s2`，**会直接破坏 $q\cdot s_2 \le 255$ 与 $(q-z)s_2 \in [-128,127]$ 合法性**！只有以“完整 128 元素组 `(q[128], z, s2)`”或“完整输出通道 `(s1, groups[J])`”为单位做块重采样（Bootstrap），才能保持联合合法性与组内码利用率。`[SLOT: qserve-stats 确认各投影间差异及经验重采样必要性结论]` |
| **2. 分布代表性** | **低**。均匀采样 `q` 会使 $W_8$ 呈近均匀或梯形分布而非真实的零中心钟形/轻重尾分布，组内 `s2` 分布亦人为指定。 | **中高**。使用 $1/\sqrt{K}$ 尺度 + 对数正态通道方差差异，可自然产生钟形 $W_8$、真实的组内极差与 `s1`/`s2` 相关性；缺点是不含真实预训练权重的低秩结构、GPTQ 误差补偿或 SmoothQuant/通道重排迁移后的通道尺度偏斜。 | **最高（对已发布模型）**。完整保留预训练 LLM 权重的通道尺度长尾、投影类型差异（`qkv` vs `o` vs `down`）与真实离线校准痕迹。局限：单层/少数层切片代表性有限，且需区分“真实权重 + 合成激活”而非全真实推理轨迹。 | **中（依赖来源模型）**。在目标层分布与源层相近时（如放大/缩小 `N, K`），块级重采样可复刻源层的真实 `s1`/`s2`/`z`/`q` 联合统计；但跨模型/跨算法迁移时可能只是“拟合了一个旧模型的伪真实”。 |
| **3. 实现与维护成本** | **极低**（~30 行代码，无外部大文件，CPU/GPU 毫秒级在线生成）。 | **低**（~45 行纯张量运算，无外部文件，GPU 毫秒级生成；需注意与官方 `from_linear` 字节重排完全一致）。 | **中高**。需固定 HF revision、Range 提取切片、SHA-256 校验、管理几十 MB–数百 MB 的 `safetensors` blob 与开源许可证（如 Llama-3 许可约束分发范围！）。 | **中**。需先提取并维护真实统计表或组级代码本（codebook），增加版本管理、数据依赖和审计复杂度；若拟合复杂参数模型还容易过度工程化。 |
| **4. 可复现性与可审计性** | **极高**（确定性种子 + 简短公式，完全透明）。 | **极高**（确定性种子 + 论文 Eq. 4–5 显式代码，无需神秘外部权重即可复现）。 | **高（需严格版本锁定）**。依赖固定 HF commit + storage SHA-256；注意官方仓库未发布上游 fake-quant `model.pt/scale.pt`，故仅能审计打包后字节合法性（R1 已证）。 | **中**。必须同时锁定源 checkpoint revision、统计提取脚本版本和重采样种子，证据链比方法 2 更长。 |
| **5. 形状适配能力** | **任意合法 `(N, K)`**（含极小调试形状 `64×256` 到未来模型 `32768×32768`）。 | **任意合法 `(N, K)`**，且 `1/sqrt(K)` 缩放自动随 $K$ 适配，输出幅度保持 $O(1)$ 不溢出。 | **差（严格锁死于源模型切片形状）**。例如已有切片仅覆盖 Llama-3-8B `4096×4096`、`6144×4096`、`4096×14336`，无法直接测 `Llama-2-13B (5120×13824)`、`gate_up (28672×4096)` 或小见证形状（裁剪通道会破坏真实融合层结构）。 | **强**（块级重采样可拼接出任意 `N%64=0, K%128=0` 的形状）。 |
| **6. 对正确性 vs 性能评测的价值** | **正确性：不可替代**（唯一能系统覆盖 `z·s2 > 128` 偏移回绕、`s2=128` 符号位、`W8=-128`、强抵消、中点双舍入等全 ABI 边界）。**性能：弱/中**（对稠密无分支 INT8 MMA 核延迟与真实权重几乎相同，但缺少真实数值分布说服力）。 | **正确性：中**（验证正常 QoQ 分布但不覆盖极端回绕边界）。**性能：强（尤其针对无公开 checkpoint 的模型/形状）**，与 SOL-ExecBench 主流做法一致 `[SLOT: sol-code-analyst 插入 SOL Quant 组 float-then-quantize 占比]`。 | **正确性：强回归锚点**（确保对真实部署字节零兼容性故障，防过拟合合成模式）。**性能：最高可信度锚点**（尤其未来若候选利用权重零率/压缩或验证真实 HBM 访存与数值稳定性）。 | **正确性：边际收益低**（不如方法 1 测边界，不如方法 3 真实）。**性能：仅在“无目标形状真实 ckpt 且方法 2 无法复现关键统计特征（如严重通道偏斜或极低 `s2` 占比）”时具增量价值**。 |

### 2.2 本轮 CPU 实证的关键新发现与 B1 结论建议

`[已确认事实 / Fact]` **本轮 CPU 实验（`generators_proto.py` 经 R1 编译 `scalar.so` 逐字节核验）直接证明了单一方法的结构性盲区**：
- **方法 2（`m2_progressive_qoq_192x512`）** 仅用简单的通道方差缩放高斯权重 + QServe `[-119, 119]` 两阶段量化，即自动复现了真实 Llama-3-8B（R1 `layers.json`）的核心数值范围：`s2 ∈ [8, 16]`、`W8 ∈ [-121, 120]`、**`max(q·s2) = 225`**（与真实三层精确一致！原因：当 $s_2=16$ 时，保护上限 $119$ 经 $z\approx 7$ 量化最大 $q=14 \Rightarrow 14\times 16=224$；当 $s_2=15$ 时，$q=15 \Rightarrow 15\times 15=225$）。
- **然而，方法 2 的 `offset_wrap_groups == 0`**！因为零均值对称权重使每组 $z \in \{7, 8\}$，满足 $z\cdot s_2 \le 8\times 16 = 128$，从未出现 `s2_zeros` 符号反转回绕（`low8(-z·s2) > 0`），也从未出现 `s2 ≥ 128`！
- **方法 1（`m1_realistic_s2_2_16` 与 `m1_u8_signbit_s2_128`）** 在相同 `scalar.so` 核验 0 差异的前提下，成功生成了 `21/128` 与 `114/384` 个偏移回绕组及 `16` 个 `s2=128` 无符号符号位组！

`[设计建议 / Design Recommendation]` **Task 1 v1 推荐采用“三轨互补组合”，暂不引入方法 4**：
1. **真实 Checkpoint 切片（方法 3，`safetensors`）**：作为 Llama-3-8B 核心性能与现实回归锚点（`o_proj`, `qkv_proj`, `down_proj`；标注为“真实权重 + 合成激活”）。
2. **合成浮点 → 两阶段 QoQ 量化（方法 2，`custom` 或物化 `safetensors`）**：作为所有缺失 checkpoint 形状（如 `Llama-2-13B`、`gate_up_proj`、自定义 `M/N/K`）及未来无公开权重研究算法的标准生成器。
3. **直接受限逻辑生成 + 定向见证（方法 1，物化为私有/留出 `safetensors`）**：专门覆盖方法 2/3 的结构性盲区（`z·s2 > 128` 偏移回绕、`s2=128` 符号位、`W8=-128`、强抵消 `K=14336`、中点双舍入、`ascales=0`）。
4. **方法 4（经验重采样）暂缓纳入 v1**：除非 `[SLOT: qserve-stats]` 的真实统计显示出方法 2 无法通过简单参数调整（如重尾权重或非零组均值微偏）近似、且实质影响核行为的结构特征，否则方法 4 的收益不足以抵消维护成本。

---

## 3. Task B3：Task 1 与 Task 2 的激活分布设计

### 3.1 文献与真实系统行为锚定

`[已确认事实 / Fact]` 现代大语言模型（尤其是 Llama-2/3 架构 + SwiGLU + QServe W4A8）的激活远非均匀或单一标准高斯，且**不同线性层入口的激活分布存在显著结构分层**：

1. **LLM.int8() 涌现通道离群点**（Dettmers et al., `arXiv:2208.07339`, NeurIPS 2022）：参数量 `≥ 6.7B` 的 Transformer 中，约 **0.1%** 的固定特征通道出现系统性离群激活（`|x| ≥ 6.0`，可达正常体 `[-3.5, 3.5]` 的 **20–60×**），迫使粗粒度量化尺度急剧膨胀、压扁其余 99.9% 通道。
2. **SmoothQuant 逐通道 vs 逐 Token 量化矛盾**（Xiao et al., `arXiv:2211.10438`, ICML 2023）：离群值持续出现在固定通道，单纯逐 token 量化无法消除单 token 内部的通道动态范围悬殊；SmoothQuant 离线构造对角缩放 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$，将激活难度迁移至权重后再做硬件友好的 per-token INT8 GEMM。
3. **Massive Activations（巨量稀疏激活）**（Sun et al., `arXiv:2402.17762`, COLM 2024）：在 Llama-2/3 中，极少数固定通道在**特定 token 位置**（首 token BOS 及 `.`/`\n` 等分隔符）产生比中位数大 **$10^3$–$10^5\times$** 的输入无关常数尖峰，充当隐式偏置项并与 Attention Sink 强耦合。这导致**同一批次不同 token 行之间的 `ascales[m]` 悬殊数十倍乃至上百倍**！
4. **SwiGLU 门控二次放大效应**（Fishman et al., `arXiv:2409.12517`, ICLR 2025, *Scaling FP8 training to trillion-token LLMs*）：长期训练导致 `gate_proj` 与 `up_proj` 权重对齐，使 $\text{SiLU}(g)\odot u$ 对特征离群值产生**二次放大**，直接冲击 `down_proj` 的输入——**这正是我们 Task 2（`SiluAndMulQuant`）的输入与输出边界**！
5. **QServe / QoQ 自身的分层预处理**（Lin et al., `arXiv:2405.04532v3`, §4.3.1–§4.3.3, Fig. 8–10）：
   - **Block 输入层（`qkv_proj`, `gate_up_proj`）**：QServe 对块输入施加 **Hadamard 正交旋转**（§4.3.1），将固定通道离群能量均匀打散至所有通道 → 其激活经旋转后更接近**各向同性轻重尾分布**（但仍保留跨 token 幅度差异与残余重尾）。
   - **Block 中间输出层（`o_proj`, `down_proj` — 即 Task 2 之后）**：QServe §4.3.2 明确指出，不能照搬 SmoothQuant 对这些中间层做强平滑（否则 Llama-2-7B 困惑度恶化达 0.05），实践取迁移强度 **$\alpha \approx 0$**（平滑因子几乎仅由权重决定），辅以按 $\max(|X|)$ 的激活感知通道重排（§4.3.3）。**因此，进入 Task 2 与 `down_proj` 的激活仍显著保留通道方差异质性与 SwiGLU 放大离群点！**
6. **主流 Kernel Benchmark 先例对照**：
   - **KernelBench**（Ouyang et al., `arXiv:2502.10517`）：以基础 `torch.randn` 为主，缺少离群分布覆盖。
   - **KernelBench-X**（`arXiv:2605.04956v2`, §3.2.2）：明确采用双模态——标准 $N(0,1)$ + 离群模式（0.1% 元素放大 50×），用于暴露在标准正态下侥幸通过但遇分布漂移崩溃的量化核。
   - **FlashInfer-Bench**：通过 `safetensors` 承载从真实 vLLM/SGLang 推理引擎抓取的激活/状态张量，强调分布与真实 serving 一致。
   - **SOL-ExecBench**（`arXiv:2603.19173`）：`[SLOT: sol-code-analyst 填入 SOL 默认随机生成器与 Quant custom 生成器的实际激活分布统计]`。

### 3.2 五类候选激活分布的批判性评估

| 候选分布族 | 典型构造 | 物理/算法对应场景 | 暴露的核函数缺陷 | 局限与风险 |
|---|---|---|---|---|
| **D1. 标准高斯 $N(0, \sigma^2)$** | `randn * sigma` | 基线对照、近似 post-Hadamard 旋转主干 | 基础算术、布局与索引错误 | **尾太轻且各向同性**：在 `D=14336` 上每段子块最大值高度趋同，**会掩盖 Task 2 跨 warp/步长归约 Bug**；跨行 `ascales` 几乎常数（实测 `max/min=1.95`），掩盖行/列 scale 混用。 |
| **D2. 多量级行尺度（Varying-Magnitude Rows）** | 行尺度跨 $10^{-2}$–$10^{1.5}$ 指数扫频 | 模拟序列间/层间动态范围剧烈变化 | **强力捕捉 `ascales`/`s1_scales` 索引错位、硬编码 scale 截断、FP16 动态范围溢出/下溢** | 单独使用时每行内部仍为高斯，未测试行内高动态范围稀疏化。 |
| **D3. 重尾分布（Student-t $df \in [4,5]$ / Laplace）** | 轻度行尺度扰动 × Student-t($df=5$) | 经 RMSNorm + Hadamard 旋转后的真实 LLM 块输入（`qkv_proj`/`gate_up_proj`） | 自然拉宽行内 `amax/RMS` 比值（实测 `RMS` 由 39.5 降至 25.8），考验真实量化精度与非退化尾值 | 极端重尾（如 $df \le 2$）在 SwiGLU 乘积下极易偶发突破 FP16 上限 `65504`，必须配合显式 `fp16_intermediate_cap`。 |
| **D4a. 持久逐通道离群（Per-Channel Outliers）** | 0.2% 固定列标准差放大 10–20×（Task 2 中 `gate`/`up` 同列放大 8×，乘积 ~64×） | LLM.int8() / SmoothQuant 及 QServe 弱平滑 ($\alpha \approx 0$) 下的 `down_proj` / `o_proj` 输入 | 压低全表主体 INT8 码（实测 **29.44%** 码落入 `{-1,0,+1}`，`mean(|A|)=4.54`），检验低幅码精度与跨通道不均匀权重-激活点积 | 若乘数过大（如 `gate=300, up=300`）会触发 Task 2 未融合 FP16 溢出（Trap A），必须设安全上界。 |
| **D4b. 稀疏巨量 Token-通道尖峰（Massive Token Outliers）** | 仅 1–3 个 token（如第 0、中、末行）的 1–4 个通道注入 40–80×（Task 2 注入负值尖峰 `h=-32000`） | Sun et al. (`arXiv:2402.17762`) 的 BOS / 分隔符巨量激活 | **同时触发 58× 跨 token `ascales` 悬殊**、尖峰行主体几乎全零化、负极值 `abs()` 检查与末尾列归约检查 | 需确保尖峰行与普通行混排在同一 batch 内，否则测不出跨行 `ascales` 差异。 |
| **D5. 结构化通道方差（Post-RMSNorm vs Un-Smoothed SwiGLU）** | 区分 `qkv`/`gate_up`（旋转后近均匀通道方差 + 轻重尾）与 `down_proj`/Task 2（异质通道方差 + 关联 `gate`/`up` 离群） | 精确匹配 QServe §4.3.1–§4.3.2 的层间差异 | 避免“全基准用同一个分布”导致对 `down_proj` 场景评估失真 | 不必拟合复杂的多变量协方差矩阵；用 D3 对应旋转块输入、用 D4a+D4b 对应 SwiGLU/`down_proj` 即可简洁覆盖。 |

### 3.3 Task 1 核心分析：浮点激活 → 动态 A8 联合生成 vs 直接生成 `(A, ascales)`

`[已确认事实 / Fact]` Stage 1 草案（`draft_reference.py:10,15`）及 R1 部分合成对照直接独立采样 `A ~ Uniform[-127, 127]` 与 `ascales ~ Uniform[0.001, 0.01]`。**本轮 CPU 对比实验（`generators_proto.py`）量化揭示了直接独立生成的三大缺陷**：

| 对比指标（`M=16, K=512`） | 直接均匀 `A ~ U[-127,127]`（理论值） | 联合 Float→A8：`gaussian` | 联合 Float→A8：`post_rot_heavy_tail` | 联合 Float→A8：`per_channel_outlier` | 联合 Float→A8：`massive_token_outlier` |
|---|---:|---:|---:|---:|---:|
| 每行满足 $\max_k \|A_{mk}\| = 127$ | 否（随机） | **100%** | **100%** | **100%** | **100%** |
| `mean(\|A\|)` | ~63.50 | 31.22 | 18.63 | **4.54** | 25.23 |
| `RMS(A)` | ~73.61 | 39.48 | 25.81 | **8.30** | 35.06 |
| 落入 `{-1, 0, +1}` 比例 | ~1.18% | 3.17% | 5.87% | **29.44%** | **19.30%** |
| 跨行 `ascales` 最大/最小比 | 取决于手写上限 | 1.95× | 4.00× | 6.07× | **58.37×** |

**为什么“浮点 → QServe 动态逐 token A8 量化”联合生成至关重要？**
1. **尺度-码值守恒耦合与防 FP16 溢出**：在真实系统中，离群 token 具有**极大 `ascales[m]`** 的同时，其主体整数码 $|A_{mk}|$ 必然**大幅缩小**（大量落入 `{-1,0,+1}`），因此反量化后的点积 $a_{\text{scale},m} \sum_k A_{mk} W_{8,nk}$ 与真实浮点点积保持同一量级，不会人为溢出 FP16！若独立采样 `A ~ U[-127, 127]` 再配大 `ascales`，点积方差会被人为放大 **5×–80×**，极易造成虚假的 FP16 溢出。
2. **真实的每行饱和不变量**：真实动态 per-token 量化恒满足每非零行至少一个元素达到 `±127`，且码值呈零中心尖峰分布而非均匀分布。
3. **何时仍必须使用直接 `(A, ascales)` 生成？** 仅用于**定向数值正确性见证**（例如 R1 的 `cancel` 强抵消、`midpoint`/`double_round` 精确构造整数点积 $D=4097/16785408$、`A=-128` 最小有符号数边界、`ascales=0` 精确零尺度行）。这些定向见证需要直接控制精确整数点积 $D_{mn}$，无法通过浮点随机量化精确凑出。

`[设计建议 / Design Recommendation]` **Task 1 激活生成双轨原则**：所有常规正确性分布、离群压力与性能 workload 一律采用**“浮点激活 → QServe 动态 per-token A8 量化器”联合生成 `(A, ascales)`**；直接构造 `(A, ascales)` 严格限定于定向数值见证。

### 3.4 v1 必选 vs 延后压力测试矩阵

`[设计建议 / Design Recommendation]`

| 分布 / 场景 | Task 1（正确性） | Task 1（性能） | Task 2（正确性） | Task 2（性能） | 决策与理由 |
|---|---|---|---|---|---|
| **标准高斯 `N(0,1)`（联合 A8）** | v1 基础烟雾 | 仅作基线对照 | v1 基础烟雾 | 仅作基线对照 | 单独不足，但作为可复现最小 sanity baseline 保留。 |
| **旋转后轻重尾 `post_rot_heavy_tail` (Student-t df=5)** | **v1 必选** | **v1 必选（QKV / Gate-Up 主性能）** | **v1 必选** | **v1 必选（Llama-2-7B `D=11008`）** | 贴合 QServe §4.3.1 Hadamard 旋转后特征，且无溢风险。 |
| **持久逐通道离群 `per_channel_outlier` (0.2% cols)** | **v1 必选** | **v1 必选（Down / O-Proj 主性能）** | **v1 必选** | **v1 必选（Llama-3-8B `D=14336`）** | 贴合 QServe §4.3.2 弱平滑 `down_proj` 与 SwiGLU 放大特征，带 `fp16_intermediate_cap=32768`。 |
| **稀疏巨量 Token 尖峰 `massive_token_outlier`** | **v1 必选（私有正确性）** | 可选对照（不单独主导总分） | **v1 必选（私有正确性，含负尖峰 `-32000`）** | 可选对照 | 强力检验跨 token `ascales` 剧变、负 `abs()` 与稀疏码，贴合 Sun et al. 现象。 |
| **定向数学/硬件见证**（Task 1: wrap/u8scale/cancel/midpoint/zero-scale；Task 2: latecol-tiesafe `j=D-1`） | **v1 必选（阻断门禁）** | **严禁计入性能** | **v1 必选（阻断门禁）** | **严禁计入性能** | 覆盖随机分布无法可靠触达的 ABI/归约/舍入死角。 |
| **多量级行尺度扫频（`10^-2`–`10^1.5`）** | **v1 必选（私有正确性）** | 延后/不计性能 | **v1 必选（私有正确性）** | 延后/不计性能 | 专门抓行/列尺度混用与局部低幅度行误差稀释。 |
| **真实 LLM 推理 Trace 激活（Live Serving Dump）** | 延后 v2（OPEN） | 延后 v2（OPEN） | 延后 v2（OPEN） | 延后 v2（OPEN） | `[局限与未验证假设]` 需实际运行 QServe 推理采集真实激活，且对稠密无分支核延迟影响尚待实证（对应 Stage 0 Q8）。 |
| **Task 2 全零行 / 大负 `gate ≤ -21` / 次正规 `ascales` 扫频** | N/A | N/A | 延后至合同冻结零行与下溢条款后单列 | **严禁计入性能** | 已由本轮 CPU Trap B/C 证明官方未融合基线与融合候选存在本质分叉，须先由研究者冻结语义。 |

---

## 4. Task C：通用量化 Benchmark 工作负载生成方法论（逐项回答 Section 五 8 个问题）

> 本节直接回答 Section 五提出的全部 8 个方法论问题，并结合对固定版 `SOL-ExecBench@a9fa0804` 源码的核验结果，提出简洁、可扩展、不引入过度概率建模工程的 Quant-Bench 实施方案。

### Q1. 什么情况下使用普通 random generator 就足够？

`[设计建议 / Design Recommendation]` 当且仅当算子**同时满足以下四个条件**时，使用框架默认的独立随机生成器（如 SOL `RandomInput`）已足够：
1. **无跨张量代数/打包耦合**：各输入张量在数值上相互独立（不存在码与 scale/zero-point/offset 绑定，也没有 bit-packing 位域合法性约束）；
2. **输入域近似无约束或全浮点有限域**：标准高斯/均匀分布不会触发物理溢出、除零或未定义行为（例如 FP16/BF16 纯浮点 elementwise、普通 dense GEMM、或 SOL Quant 中输入为原始 BF16 浮点、量化逻辑完全在 `run()` 内部执行的任务 `[SLOT: sol-code-analyst 补充 SOL 5 道纯 random Quant 题示例]`）；
3. **无结构性索引/元数据约束**：不含路由表、KV page table、变长 `cu_seqlens`、单调偏移或严格整除指针；
4. **数值分布不改变关键正确性可观测性**：i.i.d. 随机张量不会掩盖核函数核心缺陷（不像 Task 2 那样在长 `D` 下掩盖跨 warp 归约 bug）。

### Q2. 什么情况下必须使用 custom generator（或离线物化的专用生成器）？

`[设计建议 / Design Recommendation]` 只要触发以下**任一条件**，普通 random generator 必然失效或产生无效/误导性测试，必须使用 custom generator（或将其输出物化为 `safetensors`）：
1. **跨张量耦合与打包不变量（Packing / Metadata Coupling）**：如 Task 1 的 `(qweight, s2_zeros, s2_scales, s1_scales)` 必须满足 $q\cdot s_2 \le 255$、$(q-z)s_2 \in [-128,127]$、物理 `32×32` tile 重排和二补码 `low8(-z·s2)`，以及 `(A, ascales)` 的动态量化联合一致性；
2. **数值域与防溢出/防下溢约束（Domain Legality）**：如 Task 2 中 `silu(gate) * up` 必须控制在 FP16 有限且非下溢区间（`amax ≥ 1e-2` 且 `|h| ≤ 32768..48000`），避免未融合 FP16 基线溢出或整行下溢；
3. **结构性/拓扑合法性（Structural Validity）**：如 MoE expert routing/offsets、Paged KV block tables、变长 attention masks `[SLOT: sol-code-analyst 引用 SOL MoE/Attention/KV 非 Quant custom 案例]`；
4. **特定 Bug 暴露与零歧义定向见证（Observability & Bug Triggering）**：如 Task 1 的 `s2=128` 符号位、偏移字节回绕、强抵消 `K=14336`、双舍入中点；Task 2 的 `j=D-1` 末尾步长负尖峰与 tie-safe 精确码见证。

### Q3. 如何选择输入分布及其参数？

`[设计建议 / Design Recommendation]` 遵循**四步精简工程法则**（拒绝无根据的拍脑袋参数，也拒绝过度复杂的通用概率建模框架）：
1. **第一步（算子数学量级预算）**：由算子维度推导出保方差尺度，使输出落在目标浮点格式的“黄金正规区”（对 FP16 建议 $O(10^{-2}\text{–}10^{2})$）。例如 GEMM 权重标准差取 $\sigma_W \propto 1/\sqrt{K}$，避免随 $K=256 \to 14336$ 输出爆炸或塌缩；SwiGLU `gate`/`up` 乘积按 $\sigma_g \sigma_u \ll \text{FP16\_MAX}$ 预算并加显式安全帽。
2. **第二步（真实系统与文献先验分层）**：依据算子在模型中的位置分配简单、有文献支撑的分布族：经过旋转/归一化平滑的线性层入口用**轻重尾 + 跨行尺度变化**（如 Student-t `df=5` + log-normal 行尺度）；未经强平滑的 SwiGLU/`down_proj` 入口用**持久通道离群（0.2% 列 × 8–20×）+ 稀疏巨量 token 尖峰（BOS/分隔符风格）**。
3. **第三步（按核函数硬件结构注入可观测压力）**：检查参考实现与常见 GPU 核的并行切分——例如线程块大小 `1024` vs `D=11008/14336` 的多步长归约、`CTA_N=64`、`M=127/128/129` 分派边界、`G=128` 跨组边界——定向将极值或非对称模式放在边界列/尾行/跨组处。
4. **第四步（反事实/合法性预检闭环）**：每个生成器在发布前必须在 CPU 上验证 100% 满足 ABI 合法域、无非有限输出、无意外下溢，并量化合法等价实现间的差异上界（如 Task 1 的 `4u` 区间与 Task 2 的 tie-band 比例）。

### Q4. 什么情况下真实权重或真实 activation 是重要的？

`[已确认事实 / Fact]` + `[设计建议 / Design Recommendation]` 必须破除“所有测试都非真实数据不可”的教条，按**算子对数值的敏感机制**精准判断：

- **真实权重重要的场景**：
  1. **打包/加载/导出兼容性验证（极重要）**：如 Task 1 核验官方 `Llama-3-8B-QServe-g128` 20 个真实 storage 的拼接顺序、重排布局与 `s2`/`z` 域（R1 已发现真实 `W8` 达 `±121`、真实 `max(q·s2)=225`）；
  2. **存在值相关优化/稀疏性/压缩/跳过机制的核**：如稀疏权重、混合精度 outlier 路由（LLM.int8() 阈值 6.0）、无损压缩编码（如 Huffman/位宽自适应解包），其延迟和正确性均直接依赖真实值分布；
  3. **需要检查通道尺度长尾与跨投影差异（`qkv` vs `o` vs `down`）的端到端数值校准**。
- **真实权重“不够”甚至“不能替代合成”的场景**：
  - 稠密无分支 INT8 MMA 核（如 QServe W4A8 GEMM 主循环）的算力/访存延迟几乎与码值无关，主要取决于 `(M, N, K)` 形状与布局（`[局限与未验证假设]` 功耗/降频与 L2 硬件压缩微效应除外，尚未在 H100 实测）；
  - 真实权重往往只落在一个窄子域内（如 `s2 ∈ [2,16]`、`W8 ∈ [-121,121]`），**测不出合法 ABI 边界**（如 `s2=128` 符号位与强抵消），且形状被死锁在已有模型！
- **真实 Activation 重要的场景**：
  1. **动态量化 + 数值容差标定**（如 Task 2 与 `down_proj` 前）：真实激活的离群结构、零率、跨 token 动态范围直接决定量化误差包络与融合/非融合差异；
  2. **含值相关控制流的算子**：如 MoE Top-K 路由负载均衡、动态稀疏注意力（LServe/Quest）、带早退或混合精度分支的量化核。
  - 若无真实推理激活 dump，**必须明确标注为“真实权重 + 合成激活”**，严禁伪称为“真实 serving trace”。

### Q5. 如何处理没有公开 checkpoint 的研究型量化算法？

`[设计建议 / Design Recommendation]` 建立**四级渐进替代梯队（4-Tier Fallback Ladder）**，并在元数据中显式标注层级：
1. **Tier 1（优先）：官方离线量化器 / Fake-Quant 复现** — 若论文开源了量化脚本（如 DeepCompressor / AutoAWQ），在公开基础模型的一小片权重（单层或小模型）上运行官方算法导出合法字节。
2. **Tier 2（标准主力，如本稿 Task 1 方法 2）：最小忠实算法合成器（Faithful Minimal Producer）** — 对合成浮点权重（$1/\sqrt{K}$ + 通道方差扰动，可选注入轻重尾或模拟 SmoothQuant 缩放后的列方差）直接运行论文核心两阶段/多阶段量化公式 + 官方打包器。成本极低、适配任意形状、无模型版权限制，且本轮已证其对 QServe G128 能自动复现 `W8 ∈ [-121, 120]` 与 `max(q·s2)=225`！
3. **Tier 3（ABI 边界补充，如方法 1）：直接受限逻辑采样 + 定向见证** — 专门覆盖 Tier 2 自然分布触及不到的合法编码边界（偏移回绕、无符号高位、饱和端点、精确抵消）。
4. **Tier 4（仅当有近邻架构且确需实证时）：公开近邻模型统计参考** — 仅用来校准 Tier 2 的超参数（如通道尺度方差、组尺度范围），不做复杂黑盒拟合。

### Q6. 如何清晰区分四类数据？（防混淆命名与使用边界）

`[设计建议 / Design Recommendation]` 在每一条 workload 的元数据中，**逐张量（per-tensor）**强制打上 4 类互斥 `source_class` 标签之一（支持混合，例如权重为 `real_checkpoint`、激活为 `legal_synthetic_joint_a8`）：

| `source_class` 大类 | 定义 | 允许声明的证据范围 | 严禁的误用 |
|---|---|---|---|
| **1. `real_checkpoint` / `real_trace`** | 直接取自固定版本的真实公开模型权重或真实推理运行时抓取的张量（附 repo/commit/key/SHA-256）。 | 可主张“真实模型权重/轨迹兼容性与真实数值分布”。 | 仅权重真实时，**严禁**将整个 workload 标为“真实推理轨迹”。 |
| **2. `legal_synthetic_*`**（如 `legal_synthetic_progressive_qoq`, `legal_synthetic_joint_a8`, `legal_synthetic_swiglu`） | 经由忠实算法流程或受控分布生成的、100% 满足 ABI 与量化耦合不变量的常规合成数据。 | 可用于跨模型形状泛化、常规正确性与性能评测（标明合成参数）。 | 不可假装来自真实模型校准，不可替代真实 checkpoint 兼容性检查。 |
| **3. `empirical_resampled`** | 以真实模型统计或完整组/通道块为单位重采样拼接出的合成数据（附源模型 revision 与采样单元）。 | 可主张“保留源模型的指定统计特征（如组级联合分布）并适配新形状”。 | 不可混同于原始真实权重，也不可不校验合法性就做独立边缘采样。 |
| **4. `targeted_adversarial_witness`** | 为触发特定硬件/数学/边界缺陷人工构造的定向输入（如 `s2=128`, 偏移回绕, 强抵消, `j=D-1` tie-safe 负极值）。 | 作为正确性阻断门禁与 checker 变异检出率校准工具。 | **严禁混入性能基准聚合分数或当作典型分布统计。** |

### Q7. 如何在 Workload 中记录生成方法、分布参数、种子与数据来源？（SOL 兼容双层设计）

`[已确认事实 / Fact]` 审计固定版 `SOL-ExecBench@a9fa0804` 暴露出**两条必须正视的架构约束**：
1. **`Workload._validate_inputs` 禁止混用 `custom` 与非 `custom` 输入**（`workload.py:121-136`）：只要任一输入为 `custom`，全部输入都必须为 `custom`（连 `ScalarInput` 和 `SafetensorsInput` 都不能混用！）；而 `safetensors` 可独立或与 `random`/`scalar` 组合。
2. **`get_inputs(axes_and_scalars, device)` 无 `seed` / `profile` 参数，且 `eval_driver.py:374` 仅在整批 workload 循环外调用一次 `set_seed(bench_config.seed)`**：导致未修改的 SOL `custom` 生成器对 workload 排列顺序敏感（顺序一变，RNG 状态全变），且无法按单个 workload 指定不同的分布族！

`[设计建议 / Design Recommendation]` **采用“SOL 零破坏双层架构（Public SOL `workload.jsonl` + Sidecar `workload_meta.jsonl`）”**：
- **Layer 1：公共 `workload.jsonl`（100% 兼容上游 SOL Pydantic `Workload` Schema）**：
  - 仅保留标准字段：`uuid`、`axes`、`inputs`（全 `custom` 或全 `safetensors`）、`tolerance`；
  - 凡涉及“真实权重 + 合成激活”、定向见证、或特定离群分布的 workload，**离线按独立 `seed` 物化为 `safetensors` blob**（权重 blob 可跨多个 `M` 复用共享路径，仅激活按 workload 独立保存，存储开销极小！）；
  - 凡纯动态形状扩展的公开常规测试，使用全 `custom` 指向 `Definition.custom_inputs_entrypoint`（遵循 SOL 2 参数签名 `(axes_and_scalars, device)` 且**不在函数内硬编码 `manual_seed`**，保证 SOL 10 轮正确性循环每轮拿到不同样本！）。
- **Layer 2：伴生 `workload_meta.jsonl`（按 `uuid` 1 对 1 强关联，不污染 SOL 公共对象）**：
  - 记录：`task`、`task_revision`、`split`（`public`/`private`/`holdout`）、`role`（`perf_benchmark`/`correctness_dist`/`correctness_witness`）、`timing_eligible`（bool）、`model_ref`（模型/投影/层号/融合顺序）、`generator`（`id`, `version`, **独立 per-workload `seed`**）、`tensors.<name>`（逐张量 `source_class`、HF repo/revision/SHA-256 或精确 `float_distribution` 参数字典与耦合关系）、`checker_policy`（如 `qserve_r1_4u_rounding_interval_v1` / `qserve_t2_scale_and_tieband_v1`）。
  - *（完整 10 条可直接校验的示例见同目录 `sample_workloads.jsonl` 与 `sample_workloads_meta.jsonl`。）*

### Q8. 如何合理区分 Correctness Workload 与 Performance Workload？

`[已确认事实 / Fact]` 在上游 `SOL-ExecBench/driver/templates/eval_driver.py:422-597` 中，同一个 workload 先跑 10 轮正确性，通过后直接复用第 10 轮（round 9）输入进入 `time_runnable` 计时。若不显式分层，微小的定向正确性见证（如 `M=3, N=64, K=256`）或退化分布会严重污染延迟统计与 SOL Score 聚合！

`[设计建议 / Design Recommendation]` **执行“门禁解耦 + 性能样本仍验正确性”的四维拆分策略**：

| 维度 | Correctness-Only Workloads (`timing_eligible: false`) | Performance Workloads (`timing_eligible: true`) |
|---|---|---|
| **目标** | 捕获 ABI/打包/边界/归约/舍入/未写全/输入篡改等一切语义缺陷。 | 精确测量真实服务形状下的稳态 GPU 延迟、带宽/算力达成率与基线速度比。 |
| **子集构成** | ① **定向见证**（`correctness_witness`：wraparound, `s2=128`, cancel, midpoint, `j=D-1` tie-safe, `ascale=0`）；② **分布压力**（`correctness_dist`：massive token spike, multi-scale rows, `M=127/129` 尾行边界）。 | 真实 LLM 投影与服务批大小形状（Llama-3-8B `QKV`/`o`/`gate_up`/`down`、Llama-2-7B `D=11008`、Llama-2-13B `down` × decode `M=1,32,128` 与 prefill `M=512,2048`），配真实权重或方法 2 权重 + 现实联合激活（D3/D4a）。 |
| **正确性检查强度** | **最严（阻断门禁）**：双预填（`NaN`/`+Inf`）、输入只读快照、独立 oracle、精确见证零误差 / `4u` 区间 / tie-band 全元素 100% 通过。任一失败即整题判定 `INCORRECT`，不进入排名！ | **先验正确性，再计时**：每个 perf workload 计时前同样必须通过同版本 checker（至少 1–3 轮确定性输入 + 双预填核验），防止候选针对大形状走错误快速路径（例如只在 `M>=128` 启用的损坏 kernel）。 |
| **计时与计分** | **绝不计时，绝不计入速度比或 SOL Score**（避免 launch-overhead 主导的小形状或零行扭曲榜单）。 | 独立计时（固定预热、采样轮次、L2 刷新/热缓存口径、显式流同步），逐 workload 报告中位数与 p10/p90，仅在 `timing_eligible: true` 集合上计算分场景（decode vs prefill）聚合指标。 |

---

## 5. Task 1 与 Task 2 Custom Generator 具体设计与 CPU 验证原型

### 5.1 简洁伪代码设计

#### Task 1：`generate_task1_workload(M, N, K, profile, seed, real_weight_blob=None)`
```python
def generate_task1_workload(M, N, K, profile, seed, real_weight_blob=None):
    rng = SeededRNG(seed)
    # 1. Weights: (qweight, s2_zeros, s2_scales, s1_scales)
    if profile == "real_ckpt_synth_act":
        qw, z2, s2, s1 = load_safetensors_weights(real_weight_blob)  # verified real L0 slice
    elif profile == "synthetic_progressive_qoq":
        ch_std = (1 / sqrt(K)) * exp(N(0, 0.35^2))                  # [N, 1]
        W_fp   = N(0, ch_std)                                       # [N, K]
        s1     = fp16(max(FP16_MIN_NORMAL, amax(|W_fp|, dim=1) / 119.0))
        W_s1   = clamp(round(W_fp / fp32(s1)), -119, 119)           # Stage-1 protective INT8
        # Stage-2 per-group (G=128) asymmetric u4 -> integer s2, z
        s2     = max(1, round((max_g(W_s1) - min_g(W_s1)) / 15.0))
        z      = clamp(round(-min_g(W_s1) / s2), 0, 15)
        q      = clamp(round(W_s1 / s2) + z, q_lo(z,s2), q_hi(z,s2))
        qw, z2, s2_p = pack_omniserve_g128(q, s2, z)                # 32x32 tile + low8(-z*s2)
    elif profile in ("witness_wrap_u8scale", "witness_cancel"):
        q, s2, z, s1 = build_constrained_or_targeted_witness(N, K, profile, rng)
        qw, z2, s2_p = pack_omniserve_g128(q, s2, z)

    # 2. Activations: Joint Float -> QServe Dynamic Per-Token A8 (except direct witnesses)
    if profile.startswith("witness_"):
        A, ascales = build_direct_witness_activations(M, K, profile, rng)
    else:
        X_fp       = sample_float_act(M, K, act_family(profile), rng)  # D3 / D4a / D4b / D2
        X_fp16     = fp16(X_fp)
        amax       = max(amax(|X_fp16|, dim=1), 1e-3)                  # normal FP16 scale floor
        ascales    = fp16(amax / 127.0)
        A          = rni_sat_s8(fp32(X_fp16) * (127.0 / amax))         # matches fused_kernels.cu:83

    assert verify_task1_invariants(A, qw, z2, s2_p, s1, ascales)       # q*s<=255, w8 in int8, Y finite
    return {"A": A, "qweight": qw, "s2_zeros": z2, "s2_scales": s2_p, "s1_scales": s1, "ascales": ascales}
```

#### Task 2：`generate_task2_workload(M, D, profile, seed)`
```python
def generate_task2_workload(M, D, profile, seed):
    rng = SeededRNG(seed)
    if profile == "witness_latecol_tiesafe":
        # Exact binary g=32.0 (silu(32)==32 exact in fp16 & fp32), dyadic up -> exact int codes
        # Unique negative extreme at j = D - 1 (last warp / partial stride) -> catches reduction & abs() bugs
        gate, up = build_tiesafe_latecol_witness(M, D)
    else:
        # Realistic SwiGLU gate/up distributions: D4a (channel outlier), D3 (Student-t), D4b (massive spike)
        gate, up = sample_swiglu_gate_up(M, D, profile, rng)
        # Hard FP16-intermediate finiteness cap: guarantee |silu(g)*u| <= cap (e.g. 32768 < 65504)
        prod = |silu_fp32(gate) * up|
        shrink_where(prod > cap, factor=sqrt(cap / prod) * 0.95)
        # Ensure non-degenerate row amax >= 1e-2 (avoids Trap B neg-gate zero-row & Trap C subnormal underflow)
        ensure_row_amax_floor(gate, up, min_amax=1e-2)

    X = concat(fp16(gate), fp16(up), dim=-1)  # contiguous FP16 [M, 2*D]
    return {"X": X}
```

### 5.2 可运行原型与 CPU 实测结果摘要

本轮已交付并运行以下原型与样例文件（全部位于 `scratch/workload-designer/`）：
- `generators_proto.py`：包含纯 Python 3.12 标准库（精确 IEEE-754 `struct` FP16/FP32 + `ctypes` 调用 R1 已编译 C++ `scalar.so`）验证引擎，以及可直接接入 SOL 的 PyTorch 2 参数 `get_inputs_task1_torch` / `get_inputs_task2_torch` 封装；
- `sample_workloads.jsonl`：10 条严格符合 `SOL-ExecBench` `Workload` schema 的示例（Task 1 共 6 条 + Task 2 共 4 条，覆盖 public perf / private dist / private witness）；
- `sample_workloads_meta.jsonl`：与上述 10 条 `uuid` 严格 1 对 1 对应的伴生元数据与数据血缘表；
- `validation_output.json`：完整 CPU 运行验证输出。

`[已确认事实 / Fact]` **本轮 CPU 验证实测汇总（Python 3.12.3 + R1 编译 `scalar.so`，0 失败）**：
1. **Task 1 打包逆映射一致性**：方法 1（`64×256`、`128×384`）与方法 2（`64×256`、`192×512`）打包输出全部经 R1 独立 C++ `scalar.so` 解码，**全部 U4 码与有符号 W8 逐元素 0 差异**，相同种子 SHA-256 摘要完全一致，且 `M=4` 端到端 GEMM 输出 `Y` 100% 有限（`|Y|_max = 3.80–5.77`）。
2. **Task 1 边界覆盖定量对比**：方法 2 自动复现真实 `W8 ∈ [-121, 120]` 与 `max(q·s2)=225`，但 `offset_wrap_groups=0`；方法 1 成功生成 `21` 与 `114` 个偏移回绕组及 `16` 个 `s2=128` 符号位组。
3. **Task 2 融合 vs 未融合实测**：在 `swiglu_channel_outlier` 与 `massive_token_outlier` 上，未融合 FP16 基线无溢出，两路径仅 `0.12%–0.15%` 码值差 ±1 且 100% 位于 tie-band 内（`diffs_outside_tieband=0`），`max_scale_rel_diff ≤ 8.68e-4`；在 `witness_latecol_tiesafe`（`8×11008 = 88,064` 元素）上两路径 **0 码差、0 scale 差**。
4. **Task 2 边界陷阱复现**：定量复现了 Trap A（`g=300, u=300` 未融合 FP16 溢出为 `inf`）、Trap B（`g=-21` 非零输入致未融合与融合产生 `0` vs `-127` 码分歧）与 Trap C（`amax≈5e-7` 致 `scale=0.0` 配 `code=127`）。
5. **Schema 校验**：`sample_workloads.jsonl` 与 `sample_workloads_meta.jsonl` 全部 10 条记录 JSON 合法、UUID 1 对 1 匹配，且 100% 满足 SOL `Workload._validate_inputs` 的 `custom` 不可混用规则。

---

## 6. 证据分层账本、合流插槽与未验证局限

### 6.1 证据与假设分层账本

| 标签 | 核心条款 |
|---|---|
| **`[已确认事实 / Fact]`** | (1) QServe `02b2925a` 的 `SiluAndMulQuant.forward_wo_act_sum` 为两次未融合核启动且将 `silu(g)*u` 落盘为 FP16；`quant_kernel` 无 `amax==0` 保护、用未舍入 FP32 `127/s_amax` 量化、`setup.py` 开启 `--use_fast_math`。(2) `SOL-ExecBench@a9fa0804` 的 `Workload._validate_inputs` 禁止 `custom` 与任何非 `custom` 混用，`eval_driver.py:374` 全局仅设一次 seed 且 timing 复用第 10 轮正确性输入。(3) 本轮 CPU 实测证实在 `scalar.so` 下方法 2 再现 `max(q·s2)=225` 与 `W8∈[-121,120]` 但 `offset_wrap_groups=0`；Task 2 存在 Trap A/B/C 三类定量可复现分叉。 |
| **`[推导意图 / Inferred Intent]`** | (1) Task 2 允许候选融合 `silu_and_mul` 与 per-token A8 量化可直接消除整次 FP16 `[M, D]` HBM 读写，因此 checker 必须能合法容纳未融合 FP16 基线与融合 FP32 候选之间的 tie-band ±1 差异。(2) 在长 `D=11008/14336` 下 i.i.d. 正态会掩盖跨 warp/步长归约错误，因此末尾列负尖峰见证具有高判别力。 |
| **`[设计建议 / Design Recommendation]`** | (1) Task 1 采用“真实 ckpt `safetensors`（方法 3）+ 合成 QoQ（方法 2）+ 定向边界见证（方法 1）”三轨组合，v1 暂不引入复杂经验重采样。(2) Task 1 常规与性能激活采用“浮点 → 动态 A8”联合生成，定向见证保留直接 `(A, ascales)`。(3) 采用 SOL 零破坏双层 Schema（公共 `workload.jsonl` + 伴生 `workload_meta.jsonl`）并严格分离 `timing_eligible: false` 正确性门禁与 `timing_eligible: true` 性能集。 |
| **`[局限与未验证假设 / Limitations & Unverified Hypotheses]`** | (1) 本轮受限于沙盒环境不含 PyTorch，仅执行了 Python 3.12 精确 IEEE-754 + R1 已编译 C++ `scalar.so` CPU 验证；`generators_proto.py` 中的 `get_inputs_task1_torch` / `get_inputs_task2_torch` 需在 PyTorch/H100 环境补跑端到端检验。(2) 激活分布与权重分布对 H100 真实内核延迟（L2 压缩、功耗/频率微效应）的定量影响尚待 GPU 实测（Stage 0 Q8）。(3) Task 2 的 tie-band 精确阈值（建议初值 `0.08`）与全零行/次正规 scale 合同政策需先在 H100 上对官方未融合基线和融合候选做留出校准，再行冻结。(4) 未采集真实 Llama-3-8B 在线 serving 激活轨迹，v1 全部激活均属有文献依据的合成分布。 |

### 6.2 供总报告合流的跨轨数据插槽

- **`[SLOT: qserve-stats]`**：合流后在此补充真实 Llama-3-8B L0 三投影（`o_proj`, `qkv_proj` 含 Q/K/V 分片, `down_proj`）的精确 `q` 分布与饱和率、`s2`/`z` 联合分布及真实 `offset_wrap_groups` 比例、`W8` 偏度/峰度、`s1` 分位数、`W_deq` 标准差与 $1/\sqrt{K}$ 对比，以最终核定方法 2 超参数是否需微调以及方法 4 是否确实无必要。
- **`[SLOT: sol-auditor / sol-code-analyst]`**：合流后在此补充 `SOL-ExecBench` 固定数据集 `63699402` 的全量 custom 计数、Quant 33 题中 float-then-quantize vs direct-quantized 精确占比、默认随机生成器启发式规则、以及 MoE/Attention/KV Cache 典型 custom 生成器实例，用以丰富第 2.1、3.1 与 4 节（Q1/Q2）的对照证据。
