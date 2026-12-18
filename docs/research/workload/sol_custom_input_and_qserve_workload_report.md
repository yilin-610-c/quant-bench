# SOL-ExecBench Custom Input Generation 与量化 Kernel Benchmark 的 Workload 设计研究报告

> 本文保留调研时的路径。文中的 `scratch/` 指[调研快照](https://github.com/yilin-610-c/quant-bench/tree/06088ae39b287656828eac1ce1b3f16e9d2df141/docs/research/workload/scratch)。其中提到的 `sample_workloads.jsonl`、`sample_workloads_meta.jsonl` 和 `validation_output.json` 未随该快照收录。当前用[权重统计](../../../experiments/workload/weight_stats/)与[工作负载说明](../../corpus-2.md)复查实际采用的方法。

> **研究定位与证据边界约定**
> 本报告为面向 `quant-bench`（QServe W4A8 G128 GEMM、QServe SiLU+Mul+Dynamic A8 Quantization 及后续量化任务）的独立证据驱动研究，**未修改主仓库或任何工作树，未干扰并行 R2 重构**。
> 全文对所有重要结论严格区分四类认识论标签：
> - **`[已确认事实 / Fact]`**：直接核验自固定版本论文、固定 commit 源码、SHA-256 校验后的 Parquet/Checkpoint 字节，或独立 CPU 脚本的确定性重算结果。
> - **`[推导意图 / Inferred Intent]`**：基于源码实现细节、量化数学机制与统计指纹推导出的设计意图或离线校准行为。
> - **`[设计建议 / Design Recommendation]`**：针对 `quant-bench` 提出的可执行工程建议。
> - **`[未验证假设 / Unverified Hypothesis]`**：受限于纯 CPU 范围、单层切片或外部资源缺失而尚未实证的外推前提。

### 固定版本、证据基线与独立核验声明 `[已确认事实 / Fact]`

| 证据源 | 固定标识（Commit / Revision / Paper） | 本地核验路径 / 验证方式 |
|---|---|---|
| **SOL-ExecBench 源码仓库** | `NVIDIA/SOL-ExecBench` @ `a9fa0804c793d438e70850c33fe34426e66d53dd`（2026-07-15） | `artifacts/literature/s`（`git rev-parse HEAD` 精确匹配；经独立 Verifier 复核） |
| **SOL-ExecBench 固定数据集** | `nvidia/SOL-ExecBench` @ `63699402f003496acc3af4eb534a5304a8ac1ea9`（2026-04-15） | `Quant.parquet` SHA-256 `aa30e9a6...` 经方向 1/2 及独立 Verifier 三重直接解析；`L1/L2/FlashInfer-Bench.parquet` 4/4 文件 SHA-256 与 HF LFS API 逐字节一致并经方向 1 与方向 2 双路独立解析核对 100% 一致（注：独立 Verifier 阶段 `artifacts/literature/d` 符号链接失效，故独立 Verifier 仅对 `Quant.parquet` 做了二进制重解析） |
| **SOL-ExecBench 论文同期快照** | `nvidia/SOL-ExecBench` @ `7b9ba992844ebecf6d2807e6e6c728bcc09bc638`（2026-03-18） | 由方向 1 与 `63699402` 内存级逐题比对（`scratch/sol-auditor/diff_revisions.py`） |
| **SOL-ExecBench 论文** | `arXiv:2603.19173v1`（2026-03-19） | `artifacts/literature/2603.19173.pdf.txt`（经独立 Verifier 复核） |
| **QServe / OmniServe 源码** | `mit-han-lab/omniserve` @ `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` | `artifacts/literature/q`（经独立 Verifier 复核） |
| **QServe 论文** | `arXiv:2405.04532v3` | `artifacts/literature/2405.04532v3.pdf.txt`（经独立 Verifier 复核） |
| **R1 验证分支与真实权重切片** | `research/qserve-r1-validation` @ `0d94bca`；`mit-han-lab/Llama-3-8B-QServe-g128` @ `ade8a3884742fb31bcb76fd98cd4ed589aa58a70`（Layer 0） | `.worktrees/qserve-r1/artifacts/qserve/{o_proj,qkv_proj,down_proj,layer}.pt`（20/20 storage SHA-256 匹配 `manifest.json`）与 `scalar.so`（经独立 Verifier 复核） |
| **独立对抗核验** | 未参与初始调研的跨模型 Verifier（**Gemini 4 Hydrogen (XHigh)**） | `scratch/indep-verifier/{verification_report.md, verify_all.py, verification_results.json}`；全部 3 项 CRITICAL、5 项 MAJOR、7 项 MINOR 发现已在本最终稿中逐项修正 |

---

## 1. Executive Summary

### 1.1 核心研究问题的直接回答

**SOL-ExecBench 如何根据算子语义、实际应用场景和输入关联约束设计 custom input generator？**
`[已确认事实 / Fact]` 对 `NVIDIA/SOL-ExecBench@a9fa0804` 与 `nvidia/SOL-ExecBench@63699402`（235 题 / 3,957 workloads）的逐题源码审计表明，SOL 采用了一套**“在线轻量合成 + 名称启发式兜底 + 结构/耦合约束进 Python `get_inputs()` + 仅在 FlashInfer-Bench 用外部 `.safetensors` 承载拓扑轨迹”**的分层机制：
- **Quant 子集（33 题 / 518 workloads）**：凡量化码（FP8 E4M3FN / NVFP4 E2M1）或块尺度跨越算子边界的 21 道题（5 题双侧预量化 `Q-A`、13 题权重 NVFP4 预量化 `Q-B`、3 题 BF16 + 预计算 FP8 尺度 `Q-C`），SOL **100% 采用 float-then-quantize（先合成各向同性高斯浮点，再调用参考量化器产出耦合码与尺度）**，0 题直接采样量化码，0 题使用真实权重，0 题注入非高斯/离群分布，0 题涉及非对称整数零点（zero-point）。
- **非 Quant 子集（L1 / L2）**：custom generator 主要用于绕开默认随机整数 `[-1024, 1024)` 的越界崩溃（MoE 唯一路由、变长 `cu_seqlens`、多模态 `grid_thw`、静态 KV 索引）、在 `get_inputs()` 内重放前向保证反向保存张量的代数一致性、以及构造解析稳定域（RWKV / Mamba2 / Hyena）。
- **其余 145 道非 custom 题**：依赖 `core/bench/io.py` 中未写入论文的 **9 条按张量名/形状/描述匹配的启发式规则**（如 `1/sqrt(shape[-1])` 权重缩放、`ones` norm 权重、上三角因果掩码）。

**SOL 的设计对我们建设量化 Kernel Benchmark 有什么启示与警示？**
SOL 的 **float-then-quantize 耦合范式**和**轻量在线合成思路**极具价值，但**绝不能将其照搬为量化 Kernel Benchmark 的最优方案**。跨四条研究线与独立对抗核验共同揭示了四项关键发现：

1. **论文陈述 vs 固定版本源码/字节的三处决定性分叉 `[已确认事实 / Fact]`**：
   - **SOL 论文 vs 数据集**：论文 §4.1 报道 `78 (33%)` 道 custom 题并以 paged KV cache 为 `get_inputs()` 示例；实测 `63699402` 存在三组精确口径：**81 道活跃 custom 题（34.5%）**、**87 道 `custom_inputs_entrypoint` 非空（多出 6 道 L2 过期配置，运行时每轮调用 `get_inputs()` 后静默丢弃）**、**89 道 AST 定义（多出 2 道 Quant 孤儿死代码 `004`/`012`）**；且全部 6 道 paged KV cache 题都位于 `FlashInfer-Bench`，通过外部 `.safetensors` 轨迹而非 Python `get_inputs()` 提供。
   - **QServe 论文 §5.2.3 vs 真实字节与 CUDA 源码**：论文称初始乘法 $q \cdot s_2$“不超过 INT8 范围”，实测真实 Llama-3-8B `qkv_proj` 有 **94.22% 的组（10.16% 权重）出现 $q \cdot s_2 > 127$（峰值 225）**；硬件真正不可突破的是 32-bit 4-lane 标量乘法的**无符号 8-bit 字节上界 255**（`gemm_cuda.cu:303-330`）。
   - **QServe 论文 §5.1 vs Task 2 实际代码**：论文称激活量化已融合进第二个 FFN 层前的激活核，但在 `omniserve@02b2925a` 中，W4A8 运行路径 `SiluAndMulQuant.forward_wo_act_sum`（`activation.py:66-77`）实际连续启动**两次未融合 CUDA 核**并把 `silu(gate)*up` 落盘为 FP16 中间张量——这使未融合 FP16 基线与允许融合的 FP32 候选在溢出、大负 gate 下溢与极小尺度下溢处产生本质分叉。

2. **真实 QServe 权重 CPU 统计的两项核心发现 `[已确认事实 / Fact]`**：
   - **发现 A（`qkv_proj` 大量真实 FP16 次正规数 `s1_scales` 与 Checker 盲区）**：真实 Llama-3-8B Layer 0 `qkv_proj`（`6144×4096`）中，**`v_proj` 1,024 / 1,024（100.0%）通道与 `k_proj` 469 / 1,024（45.8%）通道的 `s1_scales` 均为 FP16 次正规数（`< 2^-14 = 6.10e-5`，最低 `1.31e-6`）**，单矩阵 `s1` 跨度达 **5,867.6×**。若错误内核把 `FP16(s1) * FP16(ascale)` 提前在 FP16 域相乘（而非按 `gemm_cuda.cu:622-627` 在 FP32 中相乘）：当 `ascale <= 0.00467` 或开启硬件 FTZ 时，整个 `v_proj` 输出切片直接下溢归零；在 `ascale = 0.01` 时 `52.64%` 通道归零；在典型 `ascale ∈ [0.021, 0.115]`（如 `t1-pub-perf-l3-8b-qkv-m128-real`）下虽仅 `0.0031%` 精确归零，但产生严重 1–5 bit 尾数截断（`max_abs_err = 0.004646`）——独立 Verifier 实测证实，该错误在宽松 `atol=0.01` 下 **0 / 786,432 漏检通过**，唯有 R1 的 `4u` 舍入区间能以 **99.81%（130,823 / 131,072）** 的检出率拦截！
   - **发现 B（真实权重与保护量化共享同一 ABI 边界盲区）**：对 1.006 亿真实权重与 786,432 个组的解码从字节级证实了 Stage-1 保护区间 `[-119, 119]` 与偶舍入：跨三层汇总（及 `o_proj`、`down_proj` 各自），$s_2 \in [10..16]$ 的实测最大零点严格等于 $z_{\max}(s_2) = \operatorname{round\_even}(119/s_2)$（`qkv_proj` 在 `s2=10` 处为 `11`），从而锁死了 $|W_8|_{\max} = 11 \times 11 = 121$ 与 $z \cdot s_2 \le 121 < 128$。因此**真实权重（0 / 786,432 组）与合成两阶段保护量化（方法 2，0 组）都永远不会触发 `s2_zeros` 正字节回绕（$-z s_2 < -128$）、`s2_scales >= 128` 无符号符号位或 $W_8 \in \{-128, \pm 127\}$**。

3. **SOL 默认启发式与单一容差模型的双警示 `[已确认事实 / Fact]`**：
   - **名称启发式静默污染**：SOL `io.py` 不检查算子语义与阶数，直接导致 **8/8 FlashInfer-Bench GEMM** 的左矩阵 `A` 被误判为严格负值 SSM 衰减、`L2/069` 的 `9216×1536` 投影权重被填成全 `1.0`、`L1/046` 发生 softmax-of-softmax、`FIB/020` 的 FP32 scale 变成 50% 负值无耦合随机张量。
   - **单一 `ToleranceSpec` 无法安全校验异构多输出量化算子**：SOL `eval_driver.py:546` 对同一算子的全部输出套用同一个 `ToleranceSpec`。若对 Task 2（输出 `codes: int8` + `ascales: fp16`）设 `max_atol=1.0` 以容纳码值 ±1，独立 Verifier 实测证明**把 `ascales` 全部填 0（`max_err = 0.31 <= 1.0`）或把全部 `codes` 全局偏移 +1 都能 100% 通过校验**！因此多输出量化算子**必须执行逐输出张量校验（per-output checker）**。

### 1.2 对 `quant-bench` v1 的一句话总建议 `[设计建议 / Design Recommendation]`

采用**“三轨权重 + 联合 Float→A8 激活 + 逐输出语义 Checker + 双层显式元数据（SOL 公共层 + 伴生 `workload_meta.jsonl`）+ 正确性/性能物理拆分”**的精简体系（拒绝复杂参数拟合，也拒绝隐式按名猜分布）：
- **Task 1 权重**：原生形状用真实权重切片（`safetensors`，天然覆盖 `v_proj` 100% 次正规 `s1` 与 `down_proj` K 组重排指纹）；缺失形状与研究算法用轻量 **Float → 2-Stage 保护 QoQ 量化 → 官方打包**（支持多尺度/次正规 `qkv` 档位）；ABI 边界（`z·s2 > 128` 正回绕、`s2=128 & z=1`、`W8=-128`、次正规 `s1`、强抵消、中点双舍入、`ascales=0`）用**定向受限见证**单独阻断门禁，严禁计入性能。
- **Task 1 & Task 2 激活**：常规与性能 workload 均由文献锚定的浮点分布（旋转后轻重尾 Student-t `df=5`；弱平滑/SwiGLU 0.2% 持久通道离群 + 严格线性 `up`-only 溢出安全帽 + 避开 `g<=-15` 配超大 `|up|` 的 FP16 下溢区）生成，Task 1 再经 QServe 动态 per-token A8 量化器联合产生 `(A, ascales)`；私密正确性集补齐 BOS 巨量 token 尖峰与能真正区分 `SiLU` vs `ReLU`、且正负极值交替/跨步长轮换的 Task 2 tie-safe 见证。

---

## 2. SOL-ExecBench Custom Tasks 清单与版本核对（Task A1）

### 2.1 论文统计 vs 固定数据集实际统计的精确核对 `[已确认事实 / Fact]`

在固定版本 `nvidia/SOL-ExecBench@63699402` 上，“custom input generation 任务数”按操作定义存在**三个精确口径**，全部高于论文 §4.1 报道的 `78 (33%)`：

| 子集 | 总题数 | 总 Workloads | **活跃 Custom 题** (`ep!=null` 且 WL `type=="custom"`) | `custom_inputs_entrypoint` 非空 | 过期 `ep`（WL 实为 `random`/`scalar`） | 孤儿死代码 `def get_inputs` (`ep==null`) | AST 定义总计 | 外部 `safetensors` 题 | 纯 `random` / `random+scalar` / `scalar` | Forward / Backward | 独立 `hf_id` 数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **L1** | 94 | 1,480 | **22** (23.4%) | 22 (`20 get_inputs`, `2 gen_inputs`) | 0 | 0 | 22 | 0 | 39 / 31 / 2 | 69 / 25 | 66 |
| **L2** | 82 | 1,299 | **33** (40.2%) | 39 | **6** | 0 | 39 | 0 | 15 / 34 / 0 | 61 / 21 | 56 |
| **Quant** | 33 | 518 | **26** (78.8%) | 26 | 0 | **2** | 28 | 0 | 5 / 2 / 0 | 33 / 0 | 11 |
| **FlashInfer-Bench** | 26 | 660 | **0** (0.0%) | 0 | 0 | 0 | 0 | **9** | 17 / 0 / 0 | 26 / 0 | 0 |
| **总计** | **235** | **3,957** | **81** (34.5%) | **87** (37.0%) | **6** | **2** | **89** (37.9%) | **9** | **76 / 67 / 2** | **189 / 46** | **96** |

#### 论文（`arXiv:2603.19173v1`）与两版公开数据集（`7b9ba992` vs `63699402`）差异核对表

| 核对维度 | 论文报道（含章节） | 论文同期快照 `7b9ba992` (2026-03-18) | 固定版本 `63699402` (2026-04-15) | 核对结论 |
|---|---|---|---|---|
| **总题数与分类** | 235（L1=94, L2=82, Quant=33, FIB=26），§4 Table 2 (p.6) | 235（94 / 82 / 33 / 26） | 235（94 / 82 / 33 / 26） | **精确一致** |
| **Custom Input 题数** | `78 (33%)`，§4.1 (p.7) | **81** 活跃 / 87 `ep` / 89 AST | **81** 活跃 / 87 `ep` / 89 AST | **不一致（+3 活跃 / +9 `ep`）**；`7b9ba992` → `63699402` 未增删 custom 题 |
| **Paged KV Cache 机制** | §4.1 (p.7) 列为 78 道 custom 题示例 | 0 道 custom 题为 paged KV；全部 6 道在 FIB 用 `safetensors` | 同左（`L1/018, 062` 仅为稠密静态 KV 索引） | **机制错位**：实际由外部 `.safetensors` 轨迹而非 Python `get_inputs()` 提供 |
| **总 Workload 数** | 3,955（1,479 / 1,298 / 518 / 660），§5.4 Fig 10(a) (p.16) | 3,968（1,484 / 1,306 / 518 / 660） | 3,957（1,480 / 1,299 / 518 / 660） | **微幅漂移**：`63699402` 仅改 3 题（`L1/018` ref、`L1/053` -4 WLs、`L2/029` -7 WLs）；Quant/FIB 逐字节未变 |
| **计算精度分布** | BF16=107, FP32=79, FP8=19, NVFP4=15, FP16=12, Mixed=3（Fig 2(d) p.7） | 与论文计数完全一致 | 与论文计数完全一致 | **计数一致但正文矛盾**：p.7 称 FP8 (19)“exclusively in the Quant category”，实际为 **18 Quant + 1 `FIB/020`** |
| **来源模型数** | 124 个（提取前原始模型池，§3.1 p.5） | 209 题含 **96** 个唯一 `hf_id`（26 FIB 为空） | 209 题含 **96** 个唯一 `hf_id`（L1=66, L2=56, Quant=11） | **口径差异**（提取前 124 vs 筛选后 96；FIB 源自 Llama-3.1-8B / Qwen3-30B-A3B / DeepSeek-V3/R1） |

> `[未验证假设 / Unverified Hypothesis]` 因 `7b9ba992`（arXiv 投稿前 1 天）之前的内部快照未公开，无法证实论文 `78 (33%)` 究竟源自早期冻结统计还是某项 3 题过滤口径。所有基于 `63699402` 的工程引用均应以 **81 活跃 / 87 `ep!=null` / +9 FIB `safetensors`** 为准。

#### 固定源码（`a9fa0804`）与数据集仓库（`63699402`）的 Schema/运行时漂移 `[已确认事实 / Fact]`
1. **6 道 L2 过期 `ep` 每轮空跑丢弃**：`eval_driver.py:417` 与 `io.py:434-465` 见 `custom_inputs_entrypoint != None` 即每轮执行 `get_inputs()`，但 `L2/015, 033, 055, 057, 069, 078` 的 workload 声明为 `random`/`scalar`，其返回值被静默忽略；其中 5 题硬编码 `g.manual_seed(42)`（全库唯一 5 例，`[推导意图]` 疑似因破坏 10 轮多样本测试切回 `random` 时忘记清空 `entrypoint`）。
2. **`op_type` 在公开 Parquet 中整体缺失**：**HF 数据集仓库 `nvidia/SOL-ExecBench@63699402`** 的 `scripts/convert_to_parquet.py:16-25`（注：该脚本位于 HF 数据集仓库而非 GitHub 代码仓库 `a9fa0804`）未导出 `op_type`，且代码仓库 `scripts/download_solexecbench.py:24-36` 也不填充它，导致 `io.py:144-145, 477-478` 的 `is_sampling_operation` 后处理在公开数据集上完全不可达。因此下表 `算子类型` 为基于题名、描述与 `reference` 源码的归纳。
3. **L2 容差键名拼写错误被静默忽略**：全部 1,299 条 `L2.parquet` workload 使用 `required_match_ratio`，而 `ToleranceSpec`（`core/data/workload.py:91`）与 `Quant.parquet` 使用 `required_matched_ratio`；Pydantic 默认 `extra='ignore'`（`core/data/base_model.py:30`）静默丢弃了全部 L2 定制匹配率。
4. **文档与校验器矛盾**：`docs/workload.md:153-167` 展示 `custom` 与 `random` 混用，但 `Workload._validate_inputs`（`workload.py:121-136`）硬性禁止任何 `custom` 与非 `custom` 混用。`L2/032` 为此将未在 `definition.axes` 声明的 `is_joint_block` 塞入 `workload.axes` 透传；其余 custom 题则被迫把标量常数硬编码进 Python 代码。

---

### 2.2 Quant 类别完整 33 题清单（26 活跃 Custom + 7 默认 Random 含 2 孤儿死代码）`[已确认事实 / Fact]`

> 机器可读清单见 `scratch/sol-auditor/sol_custom_tasks_inventory.json` 与 `scratch/sol-code-analyst/sol_quant_code_index.json`。33 题全为 Forward，共 518 workloads（`023` 为 6 WLs，其余 32 题各 16 WLs），**100% workload 仅改变 `axes` 形状、共享平坦容差 `atol=0.005, rtol=0.02, matched_ratio=0.99, max_error_cap=None`**。

#### 表 2-A：Quant 类别 26 道活跃 Custom Tasks 逐题清单

| # | Task Name | 精度 | 来源模型 (`hf_id`) | 算子类型（源码归纳） | 边界模式 | 权重初始化缩放 | Custom Generator 主要用途（逐题读码确认） |
|---:|---|---|---|---|---|---|---|
| 1 | `003_fp8_mlp_gate_up_projection` | FP8 | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | MLP Gate/Up | **Q-A** | `1/sqrt(3584)` | 生成 FP32 `x` 与权重 → `BlockwiseScaler`（1×128 / 128×128）量化为 FP8 并预转置权重 scale 为 cuBLAS 布局 |
| 2 | `005_fp8_moe_router_projection` | FP8 | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | MoE Router | **Q-A** | 无缩放 `N(0,1)` | 64 专家零填充至 128 满足 BlockWise128×128 → 量化激活与权重为 FP8 + 预转置 FP32 scales |
| 3 | `015_fp8_mla_attention_output_projection` | FP8 | `deepseek-ai/DeepSeek-V3` | MLA Out Proj | **Q-A** | 无缩放 `N(0,1)` | BF16→FP32 激活与权重 → 量化为 3D FP8 激活、2D FP8 权重 + 耦合 FP32 scales（`run()` 内转置） |
| 4 | `022_fp8_mamba2_out_projection` | FP8 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | Mamba2 Out Proj | **Q-A** | 无缩放 `N(0,1)` | BF16→FP32 `x`/`w` → `BlockwiseScaler` 量化为 FP8 + cuBLAS 预转置 FP32 scales |
| 5 | `026_nvfp4_mamba2_out_projection` | NVFP4 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | Mamba2 Out Proj | **Q-A** | 无缩放 `N(0,1)` | **唯一激活+权重双侧预量化 NVFP4 题**（`BlockWiseScalerNVFP4.quantize` 输出 FP4x2 + FP8 1×16 scale + FP32 global）；注：描述写 `2688/2816` 但代码硬编码 `1920` |
| 6 | `008_nvfp4_multimodal_embedding_projection` | NVFP4 | `cybermotaz/Qwen3-VL-32B-Instruct-NVFP4` | Multimodal Proj | **Q-B** | 无缩放 `N(0,1)` | 量化视觉投影权重为 NVFP4 三元组 + 合法词表 `text_input_ids [0,151936)` + `randperm` 精确基数 `vision_token_mask` |
| 7 | `009_nvfp4_vision_temporal_patch_merge_with_projection` | NVFP4 | `cybermotaz/Qwen3-VL-32B-Instruct-NVFP4` | Vision Patch Proj | **Q-B** | Xavier `sqrt(2/(N+K))` | 量化 Xavier 权重为 NVFP4 三元组（`global_scale` 为 0-D FP32 Tensor）+ BF16 激活与零 bias |
| 8 | `018_nvfp4_attention_output_projection_with_residual` | NVFP4 | `mratsim/Nova-70B-NVFP4` | Attn Out + Res | **Q-B** | `1/sqrt(8192)` | 量化 `1/sqrt(proj_dim)` 权重为 NVFP4 三元组 + BF16 `attn_output`/`residual` |
| 9 | `019_nvfp4_grouped_query_attention` | NVFP4 | `mratsim/Nova-70B-NVFP4` | GQA (4×Linear) | **Q-B** | `1/sqrt(8192)` | 量化 Q/K/V/O 四套 NVFP4 权重三元组；**缺陷**：`cos`/`sin` 为原始 `randn`（非三角函数） |
| 10 | `020_nvfp4_linear_layer` | NVFP4 | `mratsim/Nova-70B-NVFP4` | Linear | **Q-B** | 无缩放 `N(0,1)` | 量化无缩放 FP32 权重为 NVFP4 三元组 + BF16 `x` |
| 11 | `024_nvfp4_attention_output_projection` | NVFP4 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | Attn Out Proj | **Q-B** | `* 0.02` | 量化 `*0.02` 填充权重 `[2816,4096]` 为 NVFP4 三元组 + FP32 `hidden_states` |
| 12 | `025_nvfp4_attention_qkv_projection` | NVFP4 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | QKV Proj | **Q-B** | 无缩放 `N(0,1)` | 量化 Q/K/V 三套 NVFP4 权重三元组 + FP32 `hidden_states` |
| 13 | `027_nvfp4_moe_router_projection` | NVFP4 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | MoE Router | **Q-B** | 无缩放 `N(0,1)` | 量化路由权重为 NVFP4 三元组 + FP32 `hidden_states` + 全零 `e_score_correction_bias` |
| 14 | `028_nvfp4_attention_qkv_projection_with_rope` | NVFP4 | `nvidia/Qwen3-8B-NVFP4` | QKV + QK-Norm + RoPE | **Q-B** | `* 0.02` | 量化 Q/K/V 三套 `*0.02` NVFP4 权重 + 全 `1` norm 权重 + `eps=1e-6`；**缺陷**：`cos`/`sin` 为原始 `randn` |
| 15 | `029_nvfp4_fused_mlp_silu_gating` | NVFP4 | `nvidia/Qwen3-8B-NVFP4` | Fused SwiGLU MLP | **Q-B** | `* 0.02` | 量化 Gate/Up/Down 三套 `*0.02` NVFP4 权重（保留首维 1）+ BF16 `x` |
| 16 | `030_nvfp4_fused_decoder_layer_pre_norm_attention` | NVFP4 | `nvidia/Qwen3-14B-NVFP4` | Pre-Norm Attn Block | **Q-B** | `1/sqrt(5120)` | 量化 Q/K/V/O 四套 NVFP4 权重 + 全 `1` norm + `eps`；**双重缺陷**：`cos`/`sin` 为 `randn`、`attention_mask` 全零（丧失因果掩码！） |
| 17 | `032_nvfp4_moe_expert_linear_with_gating` | NVFP4 | `nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4` | MoE Expert SwiGLU | **Q-B** | `* 0.02` | 量化 Gate/Up/Down 三套 `*0.02` NVFP4 权重 + BF16 `hidden_states` |
| 18 | `033_nvfp4_moe_routing_with_topk_selection` | NVFP4 | `nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4` | MoE Router + TopK | **Q-B** | `* 0.02` | 量化 `*0.02` 路由权重为 NVFP4 三元组 + BF16 `hidden_states` |
| 19 | `006_fp8_vision_attention_output_projection` | FP8 | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | Vision Attn Out | **Q-C** | 无缩放 `N(0,1)` | 返回**未量化** BF16 激活与权重 + 预计算耦合 FP32 `scale_attn`/`scale_weight`（`run()` 内执行 FP8 cast） |
| 20 | `011_fp8_moe_gate_routing` | FP8 | `deepseek-ai/DeepSeek-R1-0528` | MoE Router | **Q-C** | 无缩放 `N(0,1)` | 返回未量化 BF16 `hidden_states`/`weight`/`0.1*bias` + 预计算耦合 FP32 scales + 标量 `2.5` |
| 21 | `017_fp8_shared_expert_mlp` | FP8 | `deepseek-ai/DeepSeek-V3` | Shared Expert MLP | **Q-C** | `1/sqrt(fan_in)` | 返回未量化 BF16 `x` 与 `fan_in^-0.5` Gate/Up/Down 权重 + 仅预计算权重 FP32 scales（激活在 `run()` 内动态算尺度） |
| 22 | `014_fp8_yarn_rope_embedding` | FP8 | `deepseek-ai/DeepSeek-V3.1-Terminus` | YaRN RoPE | **Q-D** | 无权重 | 生成确定性顺序 `position_ids = arange(seq_len)` + 标量 `mscale=1.0`（10 轮测试输入完全相同！） |
| 23 | `023_fp8_mamba2_ssm_discretization` | FP8 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | Mamba2 SSM Disc. | **Q-D** | 无缩放 `N(0,1)` | 生成 `dt_bias=ones`、解析 `A_log=log(1..128)` 防 `exp` 溢出 + `time_step_limit_max=float('inf')`（JSON 无法表达 `inf`） |
| 24 | `010_fp8_attention_output_projection` | FP8 | `deepseek-ai/DeepSeek-R1-0528` | Attn Out Proj | **Q-D (冗余)** | 无缩放 `N(0,1)` | **纯冗余**：仅两行无缩放 BF16 `randn`，反而丢失默认启发式的 `1/sqrt(16384)` 缩放 |
| 25 | `013_fp8_mla_kv_compression_projection` | FP8 | `deepseek-ai/DeepSeek-V3.1-Terminus` | MLA KV Comp. | **Q-D (冗余)** | 无缩放 `N(0,1)` | **纯冗余**：与采用 `random+scalar` 的 `016` 接口同构，却手写无缩放 `randn` 丢掉 `1/sqrt(fan_in)` |
| 26 | `021_fp8_mamba2_in_projection` | FP8 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | Mamba2 In Proj | **Q-D (冗余)** | 无缩放 `N(0,1)` | **纯冗余**：注释声称“proper FP8 scaling”，实际仅两行无缩放 BF16 `randn` |

#### 表 2-B：Quant 类别其余 7 道非 Custom Tasks（Pattern Q-E，全部量化发生在 `run()` 内部）

| # | Task Name | 精度 | 来源模型 (`hf_id`) | WL 类型 | 孤儿死代码？ | 依赖的默认启发式与备注 |
|---:|---|---|---|---|---|---|
| 27 | `001_fp8_attention_output_projection` | FP8 | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | `random` | 否 | `o_proj_weight` 自动获 `1/sqrt(7680)` |
| 28 | `002_fp8_attention_qkv_projection` | FP8 | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | `random+scalar` | 否 | QKV 权重 `1/sqrt(7680)`、norm 权重 `ones`、`eps=1e-5` |
| 29 | `004_fp8_moe_expert_linear` | FP8 | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | `random` | **是**（L244–260） | 孤儿 `get_inputs()` 从未调用；**缺陷**：单数 `routing_weight [T,1]` 命中 `_is_weight_matrix(fan_in=1)` 变成 50% 负值！ |
| 30 | `007_fp8_vision_attention_qkv_projection` | FP8 | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | `random` | 否 | `qkv_weight` 自动获 `1/sqrt(1536)` |
| 31 | `012_fp8_shared_expert_mlp` | FP8 | `deepseek-ai/DeepSeek-R1-0528` | `random` | **是**（L244–260） | 孤儿 `get_inputs()` 从未调用；默认启发式产生相同的 `1/sqrt(fan_in)` |
| 32 | `016_fp8_multi_latent_attention_qkv_projection` | FP8 | `deepseek-ai/DeepSeek-V3` | `random+scalar` | 否 | 4 个权重获 `1/sqrt(fan_in)`、2 个 LN 权重获 `ones`、`eps=1e-6` |
| 33 | `031_nvfp4_grouped_query_attention_with_kv_repeat` | NVFP4 | `nvidia/Qwen3-14B-NVFP4` | `random` | 否 | `attention_mask` 命中 `_is_causal_attention_mask` 生成上三角极小值因果掩码 |

---

### 2.3 非 Quant 活跃 Custom Tasks 全景清单（L1: 22 题、L2: 33 题）及特殊边界清单 `[已确认事实 / Fact]`

55 道非 Quant 活跃 custom 题的用途分布：**有界离散索引与 MoE 路由（19 题）**、**反向传播前向重放一致性（10 题）**、**位置/频率/掩码/变长注意力元数据（15 题：位置频率 6 + 变长 `cu_seqlens` 4 + 因果/滑窗/空间掩码 5）**、**多模态 3D 网格分解（4 题）**、**纯权重缩放（3 题）**、**稠密静态 KV Cache 索引（2 题）**与**数值稳定域初始化（2 题）**。

#### 表 2-C：L1 活跃 Custom Tasks（22 / 94）

| # | Task Name | 来源模型 (`hf_id`) | 算子类型 | 入口 | Custom Generator 主要用途 |
|---:|---|---|---|---|---|
| 1 | `001_attention_softmax_dropout_value_matmul_backward` | `ByteDance/Seed-Seed-OSS-36B-Instruct` | Attention (Bwd) | `get_inputs` | 耦合 `attn_weights = softmax`、`dropout_mask`、`attn_weights_dropped` + `p=0.1` |
| 2 | `003_lm_head_projection_with_logit_slicing` | `LGAI-EXAONE/EXAONE-4.0-1.2B` | Linear | `get_inputs` | 仅对投影权重做 `1/sqrt(hidden_size)` 缩放 |
| 3 | `008_expert_output_weighted_index_add_accumulation` | `MiniMaxAI/MiniMax-M2` | MoE Scatter | `get_inputs` | 合法 `token_indices ∈ [0, B*S)` + 非零初始化累加缓冲（注释：防 no-op 漏检） |
| 4 | `009_expert_token_scatter_with_weighted_forward_backward` | `MiniMaxAI/MiniMax-M2` | MoE (Bwd) | `get_inputs` | `randperm` 唯一排序 `token_indices` + 前向 SwiGLU 保存张量耦合 |
| 5 | `011_rotary_position_embedding` | `NousResearch/Hermes-4-70B` | RoPE | `get_inputs` | 顺序 `position_ids` + Llama-3 波长插值 `inv_freq` (`theta=500000`) |
| 6 | `017_moe_expert_swiglu_with_down_projection_backward` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | MoE (Bwd) | `gen_inputs` | 前向重放 SwiGLU MLP 生成 5 个代数一致保存中间张量 |
| 7 | `018_fused_rope_with_qk_norm_and_kv_cache_update` | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | KV-Cache Update | `get_inputs` | 连续 `cache_position = arange(cache_len, cache_len+seq_len)` + `inv_freq` + `ones` norm |
| 8 | `020_vision_patch_merger_spatial_shuffle_mlp` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | Vision Patch | `get_inputs` | 分解 `num_patches` 为满足 `sum(T*H*W)==N` 且 `H,W%2==0` 的 `grid_thw` |
| 9 | `021_vision_cu_seqlens_variable_length_attention` | `Qwen/Qwen3-VL-8B-Instruct` | Varlen Attn | `get_inputs` | 严格单调变长 `cu_seqlens`（首 0 尾 `total_seq_len`，随机划分） |
| 10 | `023_multimodal_rope_position_computation_with_grid_based_indexing` | `Qwen/Qwen3-VL-235B-A22B-Instruct` | 3D MRoPE | `get_inputs` | 合法偶数高宽 `grid_thw` 分解 + 解析 `inv_freq` |
| 11 | `024_vision_rotary_position_embedding_generation_backward` | `Qwen/Qwen-Image-Edit-2509` | Vision RoPE (Bwd) | `get_inputs` | 合法 2D 网格索引 `pos_ids ∈ [0, max_grid_size)` |
| 12 | `027_video_spatial_attention_with_rope_3d` | `Wan-AI/Wan2.2-T2V-A14B` | Video 3D RoPE | `get_inputs` | 解析 3D RoPE `temporal_freqs`/`spatial_freqs` + `*0.02` 权重 + `scale` |
| 13 | `042_moe_expert_load_balancing_and_token_capacity_backward` | `deepseek-ai/DeepSeek-R1-0528` | MoE (Bwd) | `get_inputs` | 合法 `topk_idx` 派生一致二值 `expert_mask` 与 `tokens_per_expert` |
| 14 | `044_moe_expert_computation` | `deepseek-ai/DeepSeek-V3` | MoE Expert | `get_inputs` | 每 token `randperm` 唯一 `expert_ids` + 归一化正路由权重 + `*0.02` 专家权重 |
| 15 | `057_mtp_shifted_embedding_with_dual_rms_norm_fusion` | `inclusionAI/Ling-flash-2.0` | Embedding + Norm | `get_inputs` | 合法词表 `input_ids ∈ [0, 157184)` + 近 1 RMSNorm 权重 + `eps=1e-6` |
| 16 | `058_moe_expert_token_radix_sort_with_prefix_sum` | `inclusionAI/Ling-mini-2.0` | MoE Sort/Scan | `get_inputs` | 有界 `int32 topk_idx ∈ [0, num_experts)` 供基数排序与前缀和 |
| 17 | `062_kv_cache_update_with_rope_backward` | `mistralai/Devstral-Small-2507` | KV-Cache (Bwd) | `get_inputs` | 顺序有界 `cache_position = arange(new_seq_len) < max_seq_len` |
| 18 | `072_cross_attention_qkv_projection_with_gqa_repeat_backward` | `nvidia/parakeet-tdt-0.6b-v3` | Cross-Attn (Bwd) | `gen_inputs` | 仅对 Q/K/V 权重、隐状态与上游梯度做 `1/sqrt(fan_in)` 缩放 |
| 19 | `075_grouped_query_self_attention_with_rope` | `nvidia/parakeet-tdt-0.6b-v3` | GQA + RoPE | `get_inputs` | 顺序 `position_ids` + 解析 `inv_freq` + `*0.02` 权重 + `is_causal=False` |
| 20 | `087_embedding_with_initial_layernorm_backward` | `taozi555/jamba-mini-1.7-rp` | Embed+LN (Bwd) | `get_inputs` | 合法词表 `input_ids` + 严格正 `rstd = rsqrt(U(0.1, 2.1) + 1e-6)` |
| 21 | `093_grouped_topk_moe_routing_backward` | `zai-org/GLM-4.7` | MoE Router (Bwd) | `get_inputs` | 耦合 `scores=sigmoid(logits)`、`randperm topk_indices`、归一化分母与权重 |
| 22 | `094_time_decay_exponential_stabilization` | `zhiyuan8/RWKV-v7-1.5B-G1-GGUF` | RWKV SSM | `get_inputs` | 稳定态 `max_state=-1e38`, `num/den=0`, `time_decay/first * 0.5` 防 `exp` 溢出 |

#### 表 2-D：L2 活跃 Custom Tasks（33 / 82）

| # | Task Name | 来源模型 (`hf_id`) | 算子类型 | Custom Generator 主要用途 |
|---:|---|---|---|---|
| 1 | `006_multimodal_rope_position_calculation` | `Qwen/Qwen2.5-VL-7B-Instruct` | 3D MRoPE | 构造嵌入 Qwen2.5-VL 视觉哨兵 token ID 且与 `image/video_grid_thw` 精确匹配的 `input_ids` |
| 2 | `009_decoder_layer_with_residual_connections` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | Decoder + MoE | 上三角 `-inf` 因果掩码 + `ones` Q/K norm + `*0.02` 权重 + `eps=1e-6` |
| 3 | `010_moe_expert_computation_with_weighted_accumulation` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | MoE Dispatch | `randperm` 唯一 `selected_experts` + 归一化权重 + `*0.02` 专家权重 |
| 4 | `011_moe_sparse_routing_and_dispatch_backward` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | MoE (Bwd) | 前向 softmax→topk 耦合 `routing_probs`/`selected_experts`/`routing_weights_sum` |
| 5 | `012_moe_expert_batched_execution_with_capacity_factor` | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | MoE Capacity | `randperm` 唯一 `selected_experts` + softmax 路由 + 沿 `dim=1` 的 `1/sqrt(fan_in)` 专家权重 |
| 6 | `013_expert_weighted_aggregation_with_shared_expert` | `Qwen/Qwen3-Next-80B-A3B-Instruct` | MoE + Shared | `randperm` 唯一 `selected_experts` + 归一化权重 + `*0.02` 路由与共享专家权重 |
| 7 | `014_audio_encoder_varlen_attention_with_chunking_backward` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | Varlen Audio (Bwd) | 等分单调 `int32 cu_seqlens`（首 0 尾 `total_seq_len`） |
| 8 | `017_fused_vision_cu_seqlens_attention_with_2d_rope_backward` | `Qwen/Qwen3-VL-4B-Instruct` | Varlen Vision (Bwd) | 等分单调 `int32 cu_seqlens` + `*0.02` 权重 + `scaling=d^-0.5` |
| 9 | `018_cu_seqlens_variable_length_vision_attention` | `Qwen/Qwen-Image-Edit-2509` | Varlen Vision | 不含前导 0 的等分 `int64 cu_seqlens` (`cumsum`) + `*0.02` 权重 |
| 10 | `024_moe_expert_parallel_execution` | `XiaomiMiMo/MiMo-V2-Flash` | MoE (256 Experts) | `randint` 有界 `topk_indices`（允许重复）+ softmax 权重 + `*0.02` 权重 |
| 11 | `025_moe_expert_parallel_execution_backward` | `XiaomiMiMo/MiMo-V2-Flash` | MoE (Bwd) | `randperm` 唯一 `topk_indices` + softmax 权重 + `*0.02` 权重 |
| 12 | `026_moe_expert_parallel_execution_with_weighted_aggregation` | `ai21labs/AI21-Jamba-Large-1.7` | MoE Parallel | `randperm` 唯一 `selected_experts` + 归一化权重 + `*0.02` 权重 |
| 13 | `027_grouped_query_attention_with_yarn_rope_and_qk_norm` | `allenai/Olmo-3-32B-Think` | GQA + YaRN + SWA | 4096 滑窗因果 `-inf` 掩码 + YaRN `inv_freq` + `ones` Q/K norm |
| 14 | `031_flux_timestep_guidance_projection_embedding` | `black-forest-labs/FLUX.1-dev` | Diffusion Timestep | `timestep ~ U(0,1)` + 解析正弦频率 `exp(-log(10000)*2i/d)` + `*0.02` MLP |
| 15 | `032_dual_stream_attention_with_conditional_cross_attention` | `briaai/FIBO` | Dual-Stream Attn | 有界 3D RoPE 索引 + 精确三角 `cos/sin` 表 + 从 `axes` 偷渡 `is_joint_block` |
| 16 | `034_vision_language_cross_attention_fusion` | `cybermotaz/Qwen3-VL-32B-Instruct-NVFP4` | VLM Cross-Attn | 顺序 `language_position_ids` + 结构化 3D `vision_grid_thw` 坐标 |
| 17 | `036_convnextv2_layer_with_nhwc_persistence_backward` | `facebook/convnextv2-base-22k-224` | ConvNeXtV2 (Bwd) | 完整前向重放生成 15 个代数一致反向保存张量 |
| 18 | `037_qk_norm_rope_attention_core_backward` | `google/gemma-3-4b-it` | Attn (Bwd) | Kaiming 权重 + Gemma 近零 `(1+w)` RMSNorm + 精确三角 `cos/sin` + `softcap=50` |
| 19 | `038_audio_relative_position_attention` | `google/gemma-3n-E2B` | Audio RelPos Attn | 10% 布尔 padding 掩码 + 对数间距 `inv_timescales` + `softcap=50` |
| 20 | `039_kv_shared_attention_with_rope` | `google/gemma-3n-E2B` | KV-Shared GQA | 顺序 `position_ids` + 因果 `-inf` 掩码 + `ones` norm + `softcap=30` |
| 21 | `041_kv_shared_attention_with_dual_rope` | `google/gemma-3n-E4B` | KV-Shared Dual RoPE | 顺序 `position_ids` + 因果掩码 + `1/sqrt(fan_in)` 权重 + 固定 `use_shared_kv=False` |
| 22 | `042_ffn_gelu_projection_fused_backward` | `hexgrad/Kokoro-82M` | FFN+GELU+LN (Bwd) | 完整前向重放 FFN→tanh-GELU→Residual→LN 生成耦合保存张量 |
| 23 | `045_audio_encoder_to_language_model_multimodal_fusion` | `ibm-granite/granite-speech-3.3-8b` | Audio-LM Q-Former | 每 batch `randperm` 唯一排序 `audio_token_positions` |
| 24 | `047_moe_training_token_repeat_and_expert_computation` | `inclusionAI/Ling-1T` | MoE Train Fwd | `randperm` 唯一 `topk_idx` + 归一化 FP16 权重 + `*0.02` 专家权重 |
| 25 | `048_moe_expert_inference_batched_dispatch` | `inclusionAI/Ling-flash-2.0` | MoE (256 Experts) | `randperm` 唯一 `topk_idx` + 归一化 BF16 权重 + `*0.02` 专家权重 |
| 26 | `051_seqlen-finetuned-reconstructed_hyena_complete_forward_block` | `magicslabnu/Hyena-small-32k` | Hyena Block | `linspace` 负指数衰减 `exp_mod_deltas` 防止 Hyena 滤波爆炸 |
| 27 | `056_language_model_decoder_prenorm_attention_ffn_residual_backward` | `mistralai/Voxtral-Small-24B-2507` | Decoder Layer (Bwd) | 完整前向重放整层 Decoder 生成 20+ 代数一致保存张量 |
| 28 | `065_sparse_expert_dispatch_and_combine` | `openai/gpt-oss-120b` | MoE Dispatch | 有界 `router_indices` (`randint`) + softmax 路由权重 + `*0.02` 权重 |
| 29 | `068_gelu_approximate_feedforward_backward` | `stabilityai/stable-diffusion-3.5-medium` | GELU FFN (Bwd) | 前向重放保证 `tanh_inner ∈ [-1, 1]` 与 `gelu_out` 严格一致 |
| 30 | `071_edit_consistency_loss_with_perceptual_weighting` | `stepfun-ai/Step1X-Edit-v1p2` | Perceptual Loss | 二值空间 `edit_mask ∈ {0,1}` + `*0.1` 卷积权重 + 均分 `scale_weights=1/3` |
| 31 | `072_region_aware_self_attention_with_edit_bias_backward` | `stepfun-ai/Step1X-Edit-v1p2` | Region Attn (Bwd) | 完整前向重放区域自注意力生成 10+ 耦合反向保存张量 |
| 32 | `076_sam_hq_vision_attention_with_relative_position_backward` | `syscv-community/sam-hq-vit-base` | Vision Attn (Bwd) | 仅 Kaiming / `*0.02` / `*0.1` 幅度缩放 + `scale=d^-0.5` |
| 33 | `080_moe_complete_layer_with_shared_expert_backward` | `zai-org/GLM-4.5-Air` | MoE Layer (Bwd) | 前向重放路由（sigmoid→topk）+ 共享专家生成耦合保存张量 |

> **两类关键边界清单 `[已确认事实 / Fact]`**：
> - **6 道过期 `ep="get_inputs"` 的 L2 题（运行时调用但静默丢弃）**：`L2/015`（seed 42）、`L2/033`（seed 42）、`L2/055`、`L2/057`（seed 42）、`L2/069`（seed 42——回退至 `random` 导致 2D `norm1_weight` 被误填全 1）、`L2/078`（seed 42）。
> - **9 道 FlashInfer-Bench 外部 `safetensors` 题（0 道 Python custom）**：6 道 paged KV cache（`FIB/012–015, 018–019`）与 2 道 ragged prefill（`FIB/016–017`）仅从 `.safetensors` 载入 `kv_indptr`/`kv_indices`/`qo_indptr`，密集 `q/k/v` 为 `random`；`FIB/020_moe_fp8_block_scale_...` 仅从 `.safetensors` 载入真实 `routing_logits`/`routing_bias`，FP8 权重、激活及 FP32 block scale 全落回默认 `random`。这些 `.safetensors` 文件未随 HF `nvidia/SOL-ExecBench` 分发，需另从 `flashinfer-ai/flashinfer-trace` 获取。

---

## 3. SOL 输入生成策略分类、默认生成器审计与具体案例（Task A2 & A3）

### 3.1 Task A2 八项核心问题逐条源码回答 `[已确认事实 / Fact]`

| 问题 | 直接基于 `a9fa0804` & `63699402` 源码的实证回答 |
|---|---|
| **1. 哪些输入需要 custom？为何普通随机不够？** | 六类不可替代场景：① **耦合量化表示**（21 道 Quant 题：`_rand_tensor` 把 FP8 截断在 `[-2,2]`、把 FP4 末维折半、并给 FP32 scale 填 50% 负值）；② **有界整数索引与唯一性**（`_rand_tensor` 给 `int32/int64` 生成 `[-1024, 1024)` 负越界值）；③ **单调前缀和/页表/网格分解**（`cu_seqlens`, `grid_thw`）；④ **反向保存张量代数一致性**（`tanh_inner ∈ [-1,1]` 等）；⑤ **数值稳定域**（RWKV `-1e38`、Mamba2 `A_log`、JSON 不可表达的 `inf` 标量、滑窗掩码）；⑥ **非末维 `fan_in` 卷积缩放与规避错误名称启发式**（`io.py` 仅除 `shape[-1]`）。此外 `Workload._validate_inputs` 禁止混用 `custom` 与非 `custom`，迫使有 1 个 custom 张量的题目把全部标量与张量迁入 `get_inputs()`。 |
| **2. 直接生成量化数据，还是先浮点再量化？** | **Quant 子集 33/33 为 100% float-then-quantize（0 题直接生成量化码）**：18 题在 `get_inputs()` 合成浮点并量化（`Q-A`/`Q-B`），3 题预计算耦合 FP32 scale 并在 `run()` 内 cast（`Q-C`），12 题在 `run()` 内动态量化。全库唯一“无耦合直接生成”反例是 `FIB/020`（走默认 `random`），直接产生 50% 负值的非法 FP32 scale。 |
| **3. 如何保证码、scale、zero-point 与 metadata 关联？** | ① **Zero-point 为 0 例**：全部 33 道 Quant 题均为对称浮点格式（FP8/NVFP4），无非对称整数零点。② **FP8**：`BlockwiseScaler` 先零填充再算 `scale = clamp(block_amax/448, min=1e-12)`，随后量化 `clamp(x/scale, -448, 448).to(e4m3fn)`。③ **NVFP4**：`BlockWiseScalerNVFP4` 先求 `global_decode = global_amax/(448*6)` 与 FP8 块尺度 `decode_scale_fp8`，再**用已舍入为 FP8 的 `decode_scale_fp8`** 反算 `encode_scale` 量化 E2M1 码并每字节压两码。④ **结构 metadata**：在 `get_inputs()` 内联动构造，或在 FIB 中载入同源 `.safetensors`。 |
| **4. 使用了什么分布、缩放、截断、归一化与异常值控制？** | 连续分布**仅各向同性高斯 `randn` 与均匀 `rand`**；全库 235 题 **0 例重尾、0 例通道/token 离群注入、0 例零块/次正规尺度压力**。截断仅限格式边界（`[-448,448]`、`[-6,6]`、scale 下限 `1e-12`、`_rand_tensor` FP8 `[-2,2]`）。归一化仅用于 norm `1/0` 与路由 `softmax`。 |
| **5. 是否使用真实权重、真实运行数据或经验统计？** | **真实权重：0 / 235 题**。**真实运行轨迹：仅 9 / 26 `FlashInfer-Bench` 题**（`012–020` `.safetensors`），且**仅限离散拓扑/路由 logits**，密集激活、KV 缓存与 FP8 权重/尺度仍是合成 `random`。**经验统计拟合：0 / 235 题**。 |
| **6. 是否按 fan-in / hidden_size 缩放幅度？** | **默认生成器系统执行，custom 生成器高度分裂**：`io.py:_is_weight_matrix` 给 381 个随机权重（含 6/7 默认随机 Quant 题）自动除 `sqrt(shape[-1])`；但在 26 道 custom Quant 题中仅 **6 题** 用 `1/sqrt(fan_in)`/Xavier、**5 题** 用固定 `*0.02`、**14 题** 为无缩放 `N(0,1)`（其中 `010, 013, 021` 丢掉了默认缩放）、1 题无权重。 |
| **7. 同题不同 workload 仅变 shape 还是也变分布？** | **Quant 33 题（518 WLs）：100% 仅变 `axes` 形状**，分布、标量与容差完全恒定（`K` 皆为常量）。L1/L2 仅分别有 6 题 / 4 题变动标量，0 题变概率分布（但 53/94 L1 与 80/82 L2 按 shape 离线标定独立容差）。仅 FIB 9 道 `safetensors` 题随 workload 切换轨迹文件。 |
| **8. 生成规则的依据是什么？** | ① 论文（§3.2–3.3）仅泛提结构输入需 `get_inputs()`，**全文 0 次提及 `io.py` 的 9 条名称启发式**；② 耦合约束来自算法合同（如 `BlockWiseScalerNVFP4` 注释 `# matches nvfp4_tekit.py logic`）；③ 少量源码注释明示 `1/sqrt(fan_in)` 与非零初始化防 no-op；④ `[推导意图]` 跨题风格割裂、冗余/孤儿/过期 `get_inputs()` 及 `gen_inputs` 异名，高度吻合论文 §3.2 所述的 LLM 自动提取驱动加局部人工修补产物。 |

### 3.2 SOL 默认 Random Generator（`io.py`）与运行时种子机制审计 `[已确认事实 / Fact]`

核验 `src/sol_execbench/core/bench/io.py`（L1–716）、`eval_driver.py`（L374–657）与 `timing.py`（L281–361）：

1. **按类型回退（`_rand_tensor`, `io.py:110-138`）**：`fp32/fp16/bf16` → `N(0,1)`；`fp8` → `randn.clamp(-2, 2)`；`fp4` → `_cast_to_fp4x2(randn)`（**形状折半 Bug**：直接将末维减半为 `shape[-1]//2` 而非匹配请求 `shape`）；`int8` → `[-128,127]`；`int16/32/64` → `[-1024, 1024)`；**`float64` 遗漏抛 `ValueError`**；schema 无 `uint8`。
2. **9 条严格按优先级执行的名称/形状/描述启发式（`_generate_heuristic_tensor`, `io.py:148-330`）**（整数、`bool`、FP8、FP4 一律跳过）：
   1. `_is_norm_weight` → `ones`（全库命中 77 次）
   2. `_is_norm_bias` → `zeros`（38 次）
   3. `_is_causal_attention_mask`（末两维方阵）→ 上三角 `finfo.min`（8 次）
   4. `_is_binary_mask` → `{0, 1}`（2 次）
   5. `_is_rope_cos_sin` → 独立对 `cos` 与 `sin` 各自抽样 `t`（30 次 / 15 对，**破坏 $\cos^2 + \sin^2 = 1$**）
   6. `_is_positive_tensor`（`rstd/std/var`）→ `|randn| + 0.1`（7 次）
   7. `_is_ssm_decay`（`A, A_log, A_cumsum, g`）→ 负均匀分布（13 次）
   8. `_is_softmax_output`（`attn_weights, routing_weights`）→ `softmax(randn)`（8 次）
   9. `_is_weight_matrix`（阶数 `>=2` 且后缀含 `weight/proj`）→ `randn / sqrt(shape[-1])`（381 次）
3. **语料实证的 6 大默认生成器缺陷**：
   - **8/8 FlashInfer-Bench GEMM 题（`004`–`011`）左矩阵 `A` 被误判为 SSM 衰减**：`_is_ssm_decay("A")` 仅匹配变量名 `"A"`，把全部 GEMM 的 `A[M,K]` 生成成严格负值 `uniform(-1.0, -0.001)`。
   - **`L2/069` 的 `9216×1536` 投影权重被填成全 `1.0`**：过期 `ep` 回退 `random`，`_is_norm_weight("norm1_weight")` 不检查 1D 阶数抢在 `_is_weight_matrix` 前命中。
   - **`L1/046` 发生 softmax-of-softmax**：`attn_weights` 实为 softcap 前 logits，被 `_is_softmax_output` 提前 softmax。
   - **`FlashInfer-Bench/020` 产生 50% 负值无耦合 FP8 scale**：FP8 权重落入 `[-2,2]`，FP32 scale 落入无启发式 `randn`。
   - **卷积权重错按 `shape[-1]=Kw` 缩放**：忽略 `C_in * Kh`。
   - **全局单次设种与单轮计时复用**：`eval_driver.py:374` 仅在整批 workload 循环外调用一次 `set_seed(200)`，导致第 $k$ 条 workload 的输入受顺序与提前失败轮次影响；计时复用第 10 轮（round 9）输入并经 `ShiftingMemoryPoolAllocator`（`io.py:559-716`）做 256B 对齐地址偏移拷贝（防地址记忆，但不跨分布采样）。

### 3.3 基于源码归纳的八类输入生成策略与代表性案例（Task A3）`[已确认事实 / Fact]`

直接从 235 题源码与 `io.py` 归纳出 **8 类正式策略 + 1 类反模式**：

| 策略 | 名称 | 核心机制 | 覆盖范围与典型案例 |
|---|---|---|---|
| **S1** | **纯类型回退随机（+ 标量）** | `_rand_tensor()` + `ScalarInput` | 145 道非 custom 题中未命中启发式的常规激活/偏置 |
| **S2** | **名称/形状/描述启发式随机** | `io.py` 9 条有序规则（权重 `1/sqrt(K)`、norm `1/0`、因果掩码等） | 145 非 custom 题共 564 个张量（如 `Quant/001, 002, 016, 031`） |
| **S3** | **先浮点再量化耦合合成** | `get_inputs()` 合成高斯浮点 → 调用精确量化器产出耦合码与尺度 | **18 道 Quant 题**（`Q-A` 5 题 + `Q-B` 13 题，如 `Quant/003, 008, 026`） |
| **S4** | **浮点 + 预计算耦合尺度混合** | `get_inputs()` 返回未量化 BF16 + 耦合 FP32 `compute_scales()` | **3 道 FP8 Quant 题**（`Q-C`：`Quant/006, 011, 017`） |
| **S5** | **离散拓扑与结构约束合成** | `randperm` 唯一路由、单调 `cu_seqlens`、有界 `cache_position`、`grid_thw` 分解、基数匹配掩码 | ~32 题（`L1/008, 018, 020, 021, 044`；`L2/006, 012`；`Quant/008, 014`） |
| **S6** | **反向传播前向重放合成** | `get_inputs()` 在 `torch.no_grad()` 下重放部分或完整前向生成一致保存张量 | ~13 道反向题（`L1/001, 017, 093`；`L2/036, 056, 068, 080`） |
| **S7** | **解析公式与数值稳定域合成** | 精确 YaRN/Llama-3 `inv_freq`、滑窗掩码、RWKV `-1e38`、Mamba2 `A_log=log(1..H)` + `inf` | ~10 题（`L1/011, 094`；`L2/027, 051`；`Quant/023`） |
| **S8** | **真实轨迹元数据 + 随机密集张量** | `SafetensorsInput`（页表/路由）+ `RandomInput`（密集 QKV/权重）+ `ScalarInput` | 9 道 `FlashInfer-Bench` 题（`012–020`，304 workloads） |
| *(反模式)* | **冗余 / 错配 Custom 生成器** | 仅写无缩放 `randn` 丢掉 `1/sqrt(K)`、或 `ep` 过期空跑丢弃、或孤儿死函数 | 11 题（`Quant/010,013,021`、`Quant/004,012`、`L2/015,033,055,057,069,078`） |

#### 六个精选代表性案例（简化源码与设计原因）

**案例 1（S3 / Q-A）：`Quant/003_fp8_mlp_gate_up_projection` — 双侧 FP8 预量化 + `1/sqrt(fan_in)` 缩放**
```python
# Quant.parquet :: 003_fp8_mlp_gate_up_projection (L244-299)
x_fp32 = torch.randn(M, hidden_size, dtype=torch.float32, device=device)
gate_w = torch.randn(inter_size, hidden_size, dtype=torch.float32, device=device) * (hidden_size ** -0.5)
scale_x = BlockwiseScaler(BlockWise1x128).compute_scales(x_fp32)          # clamp(amax/448, min=1e-12)
scale_g = BlockwiseScaler(BlockWise128x128).compute_scales(gate_w.T)      # [K//128, N//128]
qx = BlockwiseScaler(BlockWise1x128).apply_scaling(x_fp32, scale_x, clamp_to_fp8_range=True).to(torch.float8_e4m3fn)
qg = BlockwiseScaler(BlockWise128x128).apply_scaling(gate_w.T, scale_g, clamp_to_fp8_range=True).T.to(torch.float8_e4m3fn)
return {"x": qx, "scale_x": scale_x, "gate_proj_weight": qg, "scale_gate": scale_g.T.contiguous(), ...}
```
- **设计原因 `[已确认事实]`**：保证 FP8 码与正 FP32 块尺度精确匹配、提前转置为 cuBLAS 布局，并用 `hidden_size**-0.5` 控制后续 SwiGLU 幅度在 $O(1)$。

**案例 2（S3 + S5 / Q-B）：`Quant/008_nvfp4_multimodal_embedding_projection` — NVFP4 两级耦合 + 词表与掩码约束**
```python
# Quant.parquet :: 008_nvfp4_multimodal_embedding_projection (L336-378)
text_input_ids = torch.randint(0, vocab_size, (B, S), dtype=torch.int64, device=device)
w_fp4, w_scale, w_global = BlockWiseScalerNVFP4().quantize(torch.randn(1, H, V_H, device=device))
vision_token_mask = torch.zeros(B, S, dtype=torch.bool, device=device)
for b in range(B):
    vision_token_mask[b, torch.randperm(S, device=device)[:min(num_vision_tokens, S)]] = True
```
- **设计原因 `[已确认事实]`**：同时满足词表不越界、NVFP4 打包码与 FP8 块尺度及 FP32 全局尺度两级精确耦合、以及每行掩码 `True` 基数匹配。

**案例 3（S4 / Q-C）：`Quant/017_fp8_shared_expert_mlp` — 未量化权重 + 预计算耦合尺度**
```python
# Quant.parquet :: 017_fp8_shared_expert_mlp (L244-283)
gate_w = torch.randn(inter_size, hidden_size, dtype=torch.bfloat16, device=device) * (hidden_size ** -0.5)
gate_scales = BlockwiseScaler(BlockWise128x128).compute_scales(gate_w.T.to(torch.float32))
return {"x": torch.randn(T, hidden_size, dtype=torch.bfloat16, device=device), "gate_proj_weight": gate_w, "gate_proj_weight_scales": gate_scales, ...}
```
- **设计原因 `[推导意图]`**：分离静态权重尺度校准（`get_inputs`）与动态激活量化（`run`），避免默认 `random` 给 FP32 尺度生成负值与脱钩数值。

**案例 4（S5 — MoE）：`L2/012_moe_expert_batched_execution_with_capacity_factor` — 唯一 Top-K 路由与转置权重 `fan_in`**
```python
# L2.parquet :: 012_moe_expert_batched_execution_with_capacity_factor
selected_experts = torch.stack([torch.randperm(num_experts, device=device)[:k] for _ in range(T)])
routing_weights = F.softmax(torch.randn(T, k, device=device), dim=-1).to(dtype)
expert_gate_w = torch.randn(E, H, I, dtype=dtype, device=device) / math.sqrt(H)  # fan_in 为 dim=1 而非 shape[-1]
```
- **设计原因 `[已确认事实]`**：防同 token 重复选中同一专家，并规避 `_is_weight_matrix` 对 `[E, H, I]` 错按 `shape[-1]=I` 缩放的缺陷。

**案例 5（S5 — 变长注意力 & S6 — 反向重放）：`L1/021`（变长 `cu_seqlens`）与 `L2/056`（完整 Decoder 反向重放）**
- `L1/021` 通过 `sort(unique(randint(1, total_seq_len)))` 拼首 `0` 尾 `total_seq_len` 生成真正变长前缀和（而 `L2/014, 017, 018` 退化为确定性均分）；
- `L2/056` 在 `torch.no_grad()` 下完整运行整层 Decoder 前向填充 34 个反向输入，杜绝数学上不可能的中间态组合。

**案例 6（S8 — 混合真实轨迹）：`FlashInfer-Bench/014`（Paged Prefill）vs `FlashInfer-Bench/020`（FP8 MoE）**
- `FIB/014` 从真实轨迹 `.safetensors` 加载 `qo_indptr`/`kv_indptr`/`kv_indices` 复现页表碎片，密集 QKV 用 `random` 节省存储；
- `FIB/020` 套用同一模式却把 FP8 权重与 FP32 block scale 丢给默认 `random`，暴露了“对量化张量不做耦合生成”的直接危害。

---

## 4. SOL 设计原则的证据与局限

### 4.1 值得吸收的四项正向原则 `[已确认事实]` + `[推导意图]`
1. **在线合成保持基准轻量**：226/235 题零二进制资产，便于开源分发与扩展形状。
2. **耦合量化严格走 float-then-quantize**：以精确参考量化器维持码–尺度内在自洽（`Quant/003, 008` 与 `FIB/020` 构成直接正反对照）。
3. **仅在拓扑主导性能处引入真实 Serving 轨迹**：`FIB/012–019` 证明了“元数据真实 + 常规密集张量合成”的高性价比边界。
4. **计时期地址漂移防记忆**：`ShiftingMemoryPoolAllocator` 以近 $1\times$ 显存开销阻断基于地址的缓存作弊。

### 4.2 决定我们不能照搬 SOL 的七大结构局限 `[已确认事实 / Fact]`

1. **零非高斯/零离群/零极端边界覆盖**：Quant 33 题全为各向同性高斯，从未覆盖通道离群、巨量 token 尖峰、次正规尺度或零块（甚至未测出 SOL 自身 `BlockWiseScalerNVFP4` 定义了 `E4M3FN_MIN_POS = 2^-9` 却忘记调用的零块除零隐患）。
2. **完全缺失非对称整数打包量化先例**：33 道 Quant 题均为无零点浮点格式（FP8/NVFP4），不含 QServe `W8 = (q - z) * s2`、补码偏移 `low8(-z*s2)` 或 `32×32` 计算感知重排等复杂整数打包。
3. **隐式按名猜分布导致静默数据污染**：已实证污染 8/8 FIB GEMM、`L2/069`、`L1/046`、`FIB/020`、`Quant/004`。
4. **Schema 刚性与缺失数据血缘/分布字段**：`Workload._validate_inputs` 禁止 `custom` 与非 `custom` 混用；`custom_inputs_entrypoint(axes_and_scalars, device)` 不接收 `uuid`/`seed`/分布参数，导致 Quant 518 条 workload 只能变 shape、不能按条指定分布与独立种子。
5. **缺少 `custom` 返回值校验、顺序依赖全局设种与静态 `safetensors` 10 轮空重复**：`gen_inputs()` 不校验 `custom` 形状类型；`eval_driver.py:374` 全局单次 `seed=200` 造成顺序依赖；静态 `safetensors` 与确定性 `Quant/014` 在 10 轮循环中重复执行 10 次完全相同的输入。
6. **平坦容差且单一 `ToleranceSpec` 无法适配异构多输出**：Quant 全 518 条共用 `0.005/0.02/0.99`（无 `max_error_cap`，连 `int64 topk_idx` 都套 99% 匹配率）；更关键的是 `eval_driver.py:546` 对同一算子所有输出施加同一个 `ToleranceSpec`，无法同时严格校验 Task 2 的 `codes: int8` 与 `ascales: fp16`。
7. **正确性与性能未解耦**：`eval_driver.py:578-597` 会对每一条通过正确性的 workload 计时，未修改的上游驱动无法通过元数据忽略 `timing_eligible: false` 的微小见证样本。

---

## 5. QServe Task 1 权重与 Task 1/Task 2 Activation 生成方法比较（Task B1, B2, B3）

### 5.1 QServe W4A8 G128 物理合同与论文语义纠偏 `[已确认事实 / Fact]`

核验 `mit-han-lab/omniserve@02b2925a`（`w4a8_linear.py:43-283`, `gemm_cuda.cu:278-331, 605-707`, `llama_w4a8_unpad.py:581-677`）与 R1 `0d94bca`（`validation/qserve/{scalar.cpp,layers.py,draft_reference.py}`）：
- **逻辑公式**：$W_8[n,k] = (q[n,k] - z[n,g]) \cdot s_2[n,g] \in [-128, 127]$，$W_{\mathrm{deq}}[n,k] = W_8[n,k] \cdot s_1[n]$，$G=128$，$q, z \in \{0,\dots,15\}$。
- **物理存储与重排**：`qweight: int8[N, K/2]` 按 `32×32` 计算感知 tile 重排，每字节低/高半字节分别存 `u=0`/`u=1` 两个无符号 U4 码（字节符号位不是权重符号）。将逻辑输出通道索引分解为 $n = 32b + 16u + 8v + w$（其中 $u \in \{0,1\}, v \in \{0,1\}, w \in \{0,\dots,7\}$），则 `s2_scales: int8[K/128, N]` 按物理列 $\mathrm{meta}(n) = 32b + 4w + 2u + v$ 重排，CUDA 以**无符号字节** `(packed_scales >> 8*i) & 0xFF ∈ [1, 255]` 解出；`s2_zeros: int8[K/128, N]` 同序重排并**预乘取负存低 8 位补码** $\mathrm{offset} = \mathrm{low8}(-z \cdot s_2)$；Epilogue 将 INT32 累加转 FP32 后乘以 `FP32(s1_scales) * FP32(ascales)` 再舍入为 FP16。
- **四条硬合法性不变量**：
  - **I1（无跨字节进位）**：每组实际码满足 $q \cdot s_2 \le 255$（纠正论文 §5.2.3 “INT8 range” 宽松措辞——实测 94.22% `qkv_proj` 组出现 $q\cdot s_2 > 127$，峰值 225；真正限制是 32-bit 4-lane 标量乘法 `loaded_j * scale_i` 不向相邻字节进位，`gemm_cuda.cu:303-330`）。
  - **I2（INT8 可重建域）**：$-128 \le (q - z)s_2 \le 127$ 且 `offset ≡ -z*s2 (mod 256)`。
  - **I3（偏移回绕与无符号尺度高位）**：当 $z \cdot s_2 > 128$ 时 `s2_zeros` 存为**正** `int8` 字节（如 $s_2=16, z=12 \Rightarrow \mathrm{low8}(-192)=+64$）；当 $s_2 \ge 128$ 时 `s2_scales` 存为**负** `int8` 字节（须配合 $z=1, q\in\{0,1\}$ 避免退化为全 0，用来捕获未按无符号扩展直接宽整数运算的错误）。
  - **I4（有限输出与 `4u` 舍入带）**：INT32 累加在 $K \le 32768$ 下无溢出，但须保证最终 FP16 $Y$ 有限，且按 R1 校准采用 `4u`（$4 \cdot 2^{-24}$）舍入前区间而非粗糙 `atol=0.01`。

---

### 5.2 真实 Llama-3-8B G128 权重 CPU 统计（Task B2）`[已确认事实 / Fact]`

经独立 CPU 脚本 `scratch/qserve-stats/compute_qserve_stats.py`（并经 `indep-verifier/verify_all.py` 独立复算），对 R1 已验证的 Layer 0 三投影（`o_proj`, `qkv_proj` 及 Q/K/V 子切片, `down_proj`）共 **100,663,296** 个逻辑权重、**786,432** 个 G=128 组进行全量解码（C++ `scalar.so` vs 向量化逆置换 vs `.pt["weight"]` 全部 **0 差异**；786,432 组均存在唯一合法 $z \in [3, 13]$ 且 0 例回绕溢出）。

#### 1. 跨投影核心统计与不变量总览

| 投影 / 子切片 | 形状 `[N, K]` | `q` 均值 / std / 熵 / 两端饱和 (`q=0\|15`) | `W8` 范围 / std / 精确 `0` 占比 / 峰度 | `s2` 范围 / 均值 / p05-p50-p95 | `z` 范围 / `z∈{7,8}` 占比 | `q·s2 > 127` 组占比 (峰值) | `s2_zeros` 正回绕 / `s2≥128` / `W8=-128` | 非全码本安全组数 |
|---|---|---|---|---|---|---|---|---:|
| **`o_proj`** | `4096×4096` | 7.505 / 3.007 / 3.618b / 2.30% | `[-121,121]` / **27.22** / 14.55% / +0.571 | `[3,16]` / **9.48** / 6-9-13 | `[3,13]` / 69.3% | 61.69% (225) | **0 / 0 / 0** | 244 (0.186%) |
| **`qkv_proj`** | `6144×4096` | 7.503 / 3.061 / 3.644b / 2.34% | `[-121,121]` / **31.90** / 13.53% / -0.003 | `[6,16]` / **10.88** / 9-11-13 | `[4,11]` / 74.9% | **94.22%** (225) | **0 / 0 / 0** | 381 (0.194%) |
| **`down_proj`** | `4096×14336` | 7.511 / 3.053 / 3.639b / 2.38% | `[-121,121]` / **23.96** / 13.80% / +0.794 | `[2,16]` / **8.00** / 5-8-12 | `[4,12]` / 73.2% | 37.15% (225) | **0 / 0 / 0** | 251 (0.055%) |

- **逻辑 UINT4 码 `q`（非打包字节直方图）**：三层高度一致，呈关于 7.5 对称的单峰钟形（`q=7,8` 各占 ~13%，`q=0,15` 各仅占 ~1.15%），熵占 4-bit 上限的 90.5%–91.1%，与均匀分布（`std=4.61`, `H=4.0`）差异显著；69.4%–76.3% 的组用满跨度 `q_span=15`。
- **字节级反演证明保护区间 `[-119, 119]`**：跨三层汇总（以及 `o_proj`、`down_proj` 各自；`qkv_proj` 在 `s2=10` 处最大为 `11`），所有 $s_2 \in [10..16]$ 的实测最大 $z$ 严格匹配 $\operatorname{round\_even}(119/s_2)$（`16→7, 15→8, 14→8, 13→9, 12→10, 11→11, 10→12`，其中 $119/14=8.5$ 按偶舍入取 8），直接推得 $|W_8|_{\max} = 11 \times 11 = 121$（$|W_8|>119$ 仅出现 $\{-121,-120,120,121\}$，共 6,304 权重 = 0.0063%）且 $z \cdot s_2 \le 121 < 128$。876 组（0.111%）非全码本安全组全部位于 `(s2,z) ∈ {(12,4),(13,5),(16,7)}`，其中 `s2=16` 全部 297 组唯一取 `z=7` 且 `q=15` 出现率为 **0.0000%**。

#### 2. 通道尺度 `s1_scales` 分位数、`W_deq` 与次正规数重大发现

| 投影 / 子切片 | `s1` `min` / `p05` / `p50` / `p95` / `max` | `s1` `max/min` | **FP16 次正规数 (`<2⁻¹⁴`)** | `std(W_deq)` | **`std(W_deq)·√K`** | `W_deq` 峰度 |
|---|---|---:|---:|---:|---:|---:|
| `o_proj` | `1.30e-3 / 1.47e-3 / 1.69e-3 / 2.05e-3 / 2.84e-3` | 2.18× | 0 / 4,096 | 0.04606 | **2.948×** | +0.485 |
| **`qkv_proj`** | **`1.31e-6` / `2.21e-6` / `2.93e-4` / `1.10e-3` / `7.69e-3`** | **5,867.6×** | **1,493 / 6,144 (24.30%)** | 0.01901 | 1.216× | **+68.36** |
| ↳ `q_proj` `[0:4096]` | `8.04e-5 / 1.78e-4 / 4.25e-4 / 1.29e-3 / 7.69e-3` | 95.7× | 0 / 4,096 | 0.02325 | 1.488× | +44.78 |
| ↳ `k_proj` `[4096:5120]` | `3.40e-6 / 2.57e-5 / 6.39e-5 / 1.03e-4 / 1.34e-4` | 39.4× | **469 / 1,024 (45.80%)** | 0.00215 | **0.138×** | +1.16 |
| ↳ `v_proj` `[5120:6144]` | **`1.31e-6 / 1.67e-6 / 2.80e-6 / 4.77e-6 / 6.38e-6`** | 4.86× | **1,024 / 1,024 (100.0%)** | 0.000100 | **0.0064×** | +1.17 |
| `down_proj` | `2.47e-3 / 2.75e-3 / 3.04e-3 / 4.11e-3 / 6.78e-3` | 2.74× | 0 / 4,096 | 0.07412 | **8.874×** | +0.670 |

- **物理机制 `[推导意图]`**：`q_proj` 与 `k_proj` 头内 128 维位置平均 $\log s_1$ 呈显著负相关（`r = -0.4292`），印证 SmoothAttention（§4.2，$Q'=Q\Lambda, K'=K\Lambda^{-1}$）；`v_proj` 权重极小（`std=1e-4`）而 `o_proj` 放大 460 倍，导致 `v_proj` 100% 落入 FP16 次正规区。这证明不能假定所有投影都服从单一 $1/\sqrt{K}$ 尺度——实测 `std(W_deq)·√K` 横跨三个数量级（`0.0064×` 至 `8.874×`）。

#### 3. 强联合关联与跨维空间结构

| 结构指标 | `o_proj` | `qkv_proj` | `down_proj` | 物理/算法解释 |
|---|---:|---:|---:|---|
| `Pearson(log s1, mean_g(s2))` | **-0.9323** | -0.0547 | **-0.9884** | `o`/`down` 通道真方差恒定，单点极值撑大 `s1` 直接压缩整通道全部组 `s2`；`qkv` 通道方差跨 5,400×，整行缩放被 $W/s_1$ 约去 |
| `s2` 双向方差分解：K 组间占比 | **45.81%** | 1.81% | **68.66%** | `down_proj` 112 组 `mean_n(s2)` 从 `g=0` 的 **4.58 单调爬升至 `g=111` 的 12.70**（Spearman **`+0.99990`**，`r=+0.9998` 对应 K 组浮点 RMS），是 QServe §4.3.3 **Activation-Aware Channel Reordering** 的直接指纹；`o_proj` 32 组对应 32 个注意力头 |
| `Pearson(group_q_mean, z)` | **+0.9687** | **+0.9397** | **+0.9605** | 零中心权重使每组 `mean(q) ≈ z`（差值 std 仅 0.26–0.31） |
| `Pearson(group_q_std, s2)` | **-0.3816** | **-0.6800** | **-0.3423** | 组内单点极值撑大 `s2` 后压扁其余码的离散度 |

#### 4. 经验采样单元五路定量消融与判断（`seed=20261211`, 目标 `N=1024`, 除 Unit 4a 用原生 `K` 外其余 `K=4096`）`[已确认事实 / Fact]`

| 采样单元策略 | INT8 溢出组率 (`o` / `qkv` / `down`) | `W8` 范围 | `W8 std` 相对偏差 (`o` / `qkv` / `down`) | `W_deq std` 相对偏差 (`o` / `qkv` / `down`) | 保留 `r(s1, mean_s2)`? | 保留 `r(g, s2)`? |
|---|---|---|---|---|---|---|
| **Unit 1**：独立边际采样 `(q, s2, z, s1)` | **0.54% / 0.40% / 0.16%（非法！）** | `[-165, 160]` | +13.3% / +10.0% / +11.4% | +14.9% / +18.9% / +15.1% | 丧失 | 丧失 |
| **Unit 2**：联合 `(s2, z)` + 独立 `q, s1` | **0.12% / 0.12% / 0.04%（非法！）** | `[-121, 132]` | +13.6% / +10.1% / +11.4% | +16.2% / +1.5% / +15.4% | 丧失 | 丧失 |
| **Unit 3**：原子 128-组 `(q[0:128], s2, z)` + 独立 `s1` | **0.00% / 0.00% / 0.00%（最小合法单元）** | `[-121, 121]` | +0.1% / 0.0% / -0.2% | +2.6% / +5.2% / +4.1% | 丧失 | 丧失 |
| **Unit 4a**：原子输出通道（原生 `K`: `4096`/`4096`/`14336`） | **0.00% / 0.00% / 0.00%（合法）** | `[-121, 121]` | -0.3% / +0.3% / -0.3% | **-0.02% / -6.3%* / 0.00%** | **保留 (-0.93 / -0.975)** | **保留 (-0.45 / +0.995)** |
| **Unit 4b**：通道耦合 + K 组分位匹配（任意 `K=4096`） | **0.00% / 0.00% / 0.00%（合法）** | `[-121, 121]` | -0.2% / -0.4% / 0.0% | **+0.11% / +7.4%* / +0.15%** | **保留 (-0.93 / -0.951)** | **保留 (-0.45 / +0.991)** |

*\*注：`qkv_proj` 在 `N=1024` 抽样下出现 `-6.3% / +7.4%` 的 `W_deq std` 抽样涨落，系其 4096:1024:1024 跨子投影尺度方差跨 5,400× 所致；若对 `qkv_proj` 按 Q/K/V 分层抽样（stratified sampling）可消除该方差。*

- **明确工程判断 `[设计建议 / Design Recommendation]`**：**不建议将经验重采样或复杂参数拟合（如 Copula）作为主力生成器**。原因：(1) 原生形状直接加载真实权重即可；(2) 上述几乎全部强统计耦合都是两级保护量化算法本身的数学推论，浮点合成 + 两级保护量化即可零外部资产地复现并适配任意 `(N, K)`；(3) 经验重采样同样 0% 覆盖 `s2_zeros` 回绕与 `s2 >= 128`。若确需从真实层缩放为新形状，最小合法单元是 **Unit 3（原子 128-组）**，高保真单元是 **Unit 4a/4b（通道级/K 组分位匹配，异构融合层须按子投影分层抽样）**，严禁 Unit 1/2。

---

### 5.3 Task 1 四种权重生成方法的六维系统比较（Task B1）

整合真实统计、CPU 打包实测（经 R1 `scalar.so` 验证 0 差异）与独立 Verifier 核验：

| 评估维度 | 方法 1：直接受限逻辑生成 `(q, z, s2, s1)` + 官方 Packer | 方法 2：合成浮点 → 两阶段保护 QoQ 量化 + 官方 Packer | 方法 3：真实量化 Checkpoint 切片（`safetensors`） | 方法 4：基于真实权重的联合块重采样（Unit 4a/4b） |
|---|---|---|---|---|
| **1. 合法性与算法保真度** | ABI 100% 合法；**唯一能覆盖 `z·s2 > 128` 偏移回绕、`s2=128 & z=1`、`W8 = -128` 全合法域**；但无真实量化算法耦合。 | 高算法保真：CPU 实测（`192×512`）自动复现真实 `s2 ∈ [8,16]`、`W8 ∈ [-121,120]`、**`max(q·s2)=225`**；**盲区**：零均值对称权重使 `offset_wrap=0`、`s2≥128` 为 0；若一刀切把 `s1` 截断在正常 FP16 会漏掉次正规 `s1`（且非零均值组需额外处理 `z` 截断）。 | 最高现实系统保真（含真实校准/重排/SmoothAttention 与 `v_proj` 100% 次正规 `s1`）；**与方法 2 共享盲区**：786,432 组中 `offset_wrap=0`、`s2≥128` 为 0、`W8=-128` 为 0。 | 仅 Unit 3/4 保证 0 溢出（Unit 1/2 产生 0.04%–0.54% 非法组）；Unit 4b 可复现源层统计（融合层须按 Q/K/V 分层），但仍 0% 覆盖 ABI 回绕与 `s2≥128`。 |
| **2. 分布代表性** | 低（均匀 `q` 使 `W8` 偏离钟形，`s1`/`s2` 人工指定）。 | 中高；增配多尺度/次正规 `s1` 分片（模拟 QKV）与 K 组 salience 梯度（模拟 `down_proj`）后即可贴近三类真实投影。 | 最高（已发布模型）；当前仅覆盖 Layer 0 三投影，跨层外推标为 `[未验证假设]`。 | 中（受限于源层，跨模型迁移易沦为“旧模型伪真实”）。 |
| **3. 实现与维护成本** | 极低（~30 行，零二进制资产）。 | 低（~55 行纯张量运算，零二进制资产）。 | 中高（需锁定 HF revision、Range 切片、SHA-256 校验、管理 ~150 MB `safetensors` 与 Llama-3 许可边界）。 | 中（需绑定源 checkpoint 与重采样代码版本，边际收益低于方法 2+3 组合）。 |
| **4. 可复现性与可审计性** | 极高（独立种子 + 透明公式）。 | 极高（独立种子 + 论文 Eq. 4–5 显式实现）。 | 高（锁定 HF commit + SHA-256；注意官方未公开原始 `model.pt/scale.pt`）。 | 中（证据链更长）。 |
| **5. 形状适配能力** | 任意合法 `(N%64=0, K%128=0)`。 | 任意合法 `(N, K)`，保方差缩放随 `K` 自动适配。 | 差（死锁在源模型切片：`4096×4096`、`6144×4096`、`4096×14336`）。 | 强（Unit 4b 可拼接任意合法 `N, K`）。 |
| **6. 正确性 vs 性能价值** | **正确性不可替代（门禁见证）**；性能参考价值弱。 | **正确性中、性能强**（覆盖缺失形状与无公开权重研究算法，与 SOL Quant 100% float-then-quantize 共鸣并补齐多尺度）。 | **真实兼容性锚点 + 最高可信性能锚点**（天然检验 `v_proj` 次正规 `s1` 在 epilogue 的精度，需配 R1 `4u` 校验）。 | 边际收益低；v1 不推荐。 |

**B1 综合结论 `[设计建议 / Design Recommendation]`**：Task 1 v1 采用 **方法 3（真实切片锚点）+ 方法 2（通用形状主力，增配多尺度/次正规 QKV 档位）+ 方法 1（私密 ABI 边界见证）** 三轨互补，暂不引入方法 4。

---

### 5.4 Task 1 与 Task 2 的 Activation Distribution 设计（Task B3）

#### 1. 文献与 QServe 架构分层依据 `[已确认事实 / Fact]`
- **LLM.int8()**（Dettmers et al., `arXiv:2208.07339`）：`≥6.7B` 模型约 0.1% 固定通道涌现 20–60× 持久离群激活。
- **SmoothQuant**（Xiao et al., `arXiv:2211.10438`）：固定通道离群导致单纯 per-token 量化受损，需按通道迁移难度。
- **Massive Activations**（Sun et al., `arXiv:2402.17762`）：BOS 及分隔符等极少数 token 在固定通道出现 $10^3$–$10^5\times$ 尖峰，造成同一 batch 内不同 token 行 `ascales[m]` 悬殊数十至上百倍。
- **SwiGLU 二次放大**（Fishman et al., `arXiv:2409.12517`）：`gate` 与 `up` 对齐使 $\text{SiLU}(g)\odot u$ 对离群点二次放大，直击 **Task 2 输入与 `down_proj`（Task 1）入口**。
- **QServe 自身分层处理**（`arXiv:2405.04532v3` §4.3.1–§4.3.3）：`qkv_proj`/`gate_up_proj` 入口经 **Hadamard 旋转**打散固定通道离群，激活呈近各向同性轻重尾；而 `o_proj`/`down_proj` 入口平滑强度 **$\alpha \approx 0$**，故 **Task 2 输出与 `down_proj` 输入仍显著保留通道离群与 SwiGLU 放大特征**。
- **Benchmark 先例对照**：KernelBench（`arXiv:2502.10517`）与 SOL-ExecBench（`2603.19173`）以 $N(0,1)$ 为主；**KernelBenchX**（Wang et al., `arXiv:2605.04956v2` §3.2.2）已采用双模态——标准 $N(0,1)$ + 离群模式（0.1% 元素放大 50×）；FlashInfer-Bench 则用真实轨迹承载拓扑。

#### 2. Task 1 关键机制：浮点激活 → 动态 A8 联合生成 vs 直接独立采样 `(A, ascales)` `[已确认事实 / Fact]`

本轮 CPU 实测（`M=16, K=512`，`validation_output.json`）与精确离散均匀 `Uniform{-127..127}` 对照如下：

| 指标 | 独立离散均匀 `A ~ U{-127..127}`（精确理论） | 联合 Float→A8：`gaussian` | 联合 Float→A8：`post_rot_heavy_tail` (Student-t df=5) | 联合 Float→A8：`per_channel_outlier` (0.2%×15×) | 联合 Float→A8：`massive_token_outlier` (80× BOS) |
|---|---:|---:|---:|---:|---:|
| 每行满足 $\max_k \|A_{mk}\| = 127$ | 否 | **100%** | **100%** | **100%** | **100%** |
| `mean(\|A\|)` / `RMS(A)` | 63.75 / 73.61 | 31.22 / 39.48 | 18.63 / 25.81 | **4.54 / 8.30** | 25.23 / 35.06 |
| 落入 `{-1, 0, +1}` 比例 | 1.18% | 3.17% | 5.87% | **29.44%** | **19.30%** |
| 跨行 `ascales` max/min 比 | 人工设定 | 1.95× | 4.00× | 6.07× | **58.37×** |

- **物理结论**：离群激活下 `ascales[m]` 暴涨 58× 的同时主体整数码同步收缩（近 30% 落入 `{-1,0,+1}`），维持反量化点积有界；独立均匀 `A` 叠加大 `ascales` 会人为放大点积 5×–80× 触发虚假 FP16 溢出。因此**常规与性能激活必须走“浮点激活 → QServe 动态 A8 量化”联合生成**；直接构造 `(A, ascales)` 仅用于精确控制整数点积 $D_{mn}$ 的定向见证（强抵消、`midpoint` 双舍入、`A=-128`、`ascales=0`）。

#### 3. Task 2（`SiluAndMulQuant`）源码审计与七大边界陷阱（含独立 Verifier 数学反例修订）`[已确认事实 / Fact]`

核验 `omniserve@02b2925a`（`activation.py:66-77`, `activation_kernels.cu:10-30`, `fused_kernels.cu:58-87`, `utils.cuh:79-84`, `setup.py:33`）：W4A8 运行路径 `SiluAndMulQuant.forward_wo_act_sum` 实际连续启动**未融合**的 `silu_and_mul_kernel<half>`（将 `silu(g)` 先转 FP16 再乘 `u` 写回 FP16 HBM）与 `quant_kernel<half, at::Half*, true>`（每行一 CTA `blockDim.x = min(D, 1024)`，无 `amax==0` 保护，用未舍入 FP32 `127.0f/s_amax` 经 `cvt.rni.sat.s8` 量化，编译开启 `--use_fast_math`）。允许候选融合可省去 `56 KB/token`（Llama-3-8B `D=14336`）的 HBM 读写，但存在 **7 个数值陷阱**（已整合独立 Verifier 的 3 项数学反例）：

1. **T1（未融合 FP16 中间溢出 vs 融合 FP32 有限，及非线性 `silu` 缩放反例）**：CPU 实证 Trap A（`g=300, u=300`）：未融合 FP16 溢出得 `scale=inf`，融合 FP32 得 `scale=708.5`。**关键修订**：独立 Verifier 证明不能对 `gate` 和 `up` 同时乘 `sqrt(cap/prod)`——不仅对 `g=1e5, u=0.5` 会使缩放后 `g'=76907` 仍溢出 `fp16` 为 `+inf`，而且对负门控 `g=-3, u=60000, cap=5000` 因 `|silu(g)|` 在 `g < -1.278` 递减，缩小 `g` 反而使乘积从 `8536.7` **增至 `9653.4`**！**正确对策**：先分别截断 `|gate| <= gate_max`（如 `1000`）与 `|up| <= 32768`，再在 `|silu(g)*u| > cap` 处**仅线性缩放 `up`**（`up *= (cap / prod) * 0.99`），对任意正负 `g` 均严格单调有界。
2. **T2（未融合 FP16 双舍入 vs 融合 FP32 精度，及负门控次正规反例）**：在常规加帽离群分布（4,096 元素）上，两路径仅 **0.12%–0.15%** 码值差 ±1 且 100% 落在半整数 tie-band 内（`max_scale_rel_diff ≤ 8.68e-4`）。**关键修订**：独立 Verifier 构造出反例 `gate=[1.0, -18.0], up=[0.03, 60000.0]`（行 `amax = 0.0219 >= 1e-2` 满足常规下限！），因 `activation_kernels.cu:12` 先把 `silu(-18)` 舍入为 FP16 次正规数再乘巨量 `up=60000`，导致未融合与融合产生 **9 级 INT8 码值分歧（`-104` vs `-95`）**！因此 `±1` tie-band 等价性的前提是**无列同时出现强负 `gate <= -15` 与超大 `|up|`（如 `> 100`）**，须在 `verify_task2_contract` 中显式拦截该危险配对。
3. **T3（全零行与大负 `gate` 隐式零行）**：`quant_kernel` 无 `amax==0` 保护；Trap B（`gate=[-21,-21], up=[1.0,-0.5]` 全非零有限输入）使 `fp16(silu(-21)) = -0.0`，未融合出 `codes=[0,0]` 而融合 FP32 出 `codes=[-127, 64]`（127 级分歧）。**对策**：常规合法域保证每行 `amax >= 1e-2`，且保底方法须通过**植入一个干净正门控锚点列**（如 `gate=1.0, up=min_amax/silu(1.0)`）实现，不可盲目放大零行或负行。
4. **T4（FP16 `ascales` 下溢为 0 但码仍为 ±127）**：Trap C（`amax≈5e-7 < 127·2^-25 ≈ 3.785e-6`）产出 `scale=0.0` 配 `codes=[127,0]`。同由 `amax >= 1e-2` 隔离，全零行与次正规区留待合同冻结后单列。
5. **T5（未舍入 FP32 `127/amax` vs 舍入后 `1/FP16(scale)` 及 `--use_fast_math`）**：两者在 `±127` 处最大偏移 `0.062` 步，需在合同与 tie-band 宽度（建议初值 `0.08`）中显式定标，且**严禁使用单一 `max_atol=1.0` 覆盖 `ascales`（须逐输出校验）**。
6. **T6（i.i.d. 高斯掩盖多步长/跨 warp 归约 Bug）**：在 `D=14336`（14 步长）上，前 1024 列与全列的高斯最大值仅差 ~15%。须在见证中跨步长/跨 warp 轮换极值位置（`D-1`, `D-33`, `D-768`, `1024`, `0`）。
7. **T7（`SiLU` vs `ReLU` 退化、漏取 `abs()` 与非 2 次幂 `D`）**：独立 Verifier 发现初版见证在 `gate=32`（`silu=relu`）与 `gate=-4, up=row_scale`（量化后均舍入为 0）下会**100% 放过把 `SiLU` 错写成 `ReLU` 的内核**，且 8 行全负 `amax` 会**100% 放过把 `max(|h|)` 错写成 `-min(h)` 的内核**！修订版见证通过提高负门控列 `up` 幅度（产生明确非零负码 `-18` vs `ReLU` 的 `0`）、加入 `gate=+1.0` 非饱和列（`silu(1)=0.731` vs `relu(1)=1.0`）以及行间交替 `+127`/`-127` 极值，彻底封堵上述两类反例。

#### 4. 首版（v1）必选 vs 后续压力测试矩阵 `[设计建议 / Design Recommendation]`

| 激活分布 / 场景 | Task 1 正确性 | Task 1 性能 | Task 2 正确性 | Task 2 性能 | 纳入理由 |
|---|---|---|---|---|---|
| **标准高斯 `N(0,1)`（联合 A8）** | v1 烟雾 | 仅对照 | v1 烟雾 | 仅对照 | 最小基线，绝不可单独使用 |
| **旋转后轻重尾 `post_rot_heavy_tail` (Student-t df=5)** | **v1 必选** | **v1 主力 (`qkv`/`gate_up`)** | **v1 必选** | **v1 主力 (`D=11008`)** | 贴合 QServe §4.3.1 Hadamard 旋转层 |
| **持久通道离群 `per_channel_outlier` (0.2% 列)** | **v1 必选** | **v1 主力 (`down`/`o_proj`)** | **v1 必选** | **v1 主力 (`D=14336`)** | 贴合 QServe §4.3.2 弱平滑与 SwiGLU 放大，带 `up`-only 安全帽 |
| **稀疏巨量 Token 尖峰 `massive_token_outlier`** | **v1 必选（私有）** | 不主导总分 | **v1 必选（私有，正负尖峰）** | 不主导总分 | 测 58× 跨行 `ascales`、`abs()` 与稀疏主体码 |
| **多量级行尺度扫频（`10^-2..10^1.5`）** | **v1 必选（私有）** | 不计性能 | **v1 必选（私有）** | 不计性能 | 抓行/列 scale 混用与低幅行误差稀释 |
| **定向数学/硬件见证**（T1 回绕/`s2=128 & z=1`/次正规 `s1`/`W8=-128`/抵消/中点/`ascale=0`；T2 修订版 `SiLU+abs+多步长` tie-safe） | **v1 阻断门禁** | **严禁计时** | **v1 阻断门禁** | **严禁计时** | 覆盖随机与真实数据均 0% 覆盖的 ABI、舍入与归约死角 |
| **真实 Serving 激活 Dump & Task 2 零行/次正规扫频** | 延后 v2 | 延后 v2 | 合同冻结后单列 | **严禁计时** | 前者需实机采集；后者需先冻结融合 vs 未融合零行语义 |

---

## 6. 对我们 Benchmark 的通用 Workload Generation 方法论（Task C）

本节逐项回答 Section 五的 8 个方法论问题，坚持**简单、可扩展、有证据支撑、不引入过度概率建模系统**。

### Q1. 什么情况下使用普通 random generator 就足够？`[设计建议]`
仅当算子**同时满足全部四条**时方可使用默认独立随机生成器：
1. **无跨张量代数或位打包耦合**（无码–scale–zero-point 绑定、无 nibble/tile 重排）；
2. **无硬域约束与下溢/溢出分叉**（标准有限浮点不会触发除零、溢出或语义分叉，如 SOL `Quant/001, 002, 007, 016, 031` 中边界全为 BF16、量化在 `run()` 内动态完成）；
3. **无离散索引或拓扑元数据**（无路由表、页表、`cu_seqlens`、词表 ID）；
4. **分布各向同性不掩盖关键缺陷**（不像 Task 2 长 `D` 那样掩盖跨 warp 归约 bug）。
**附加铁律**：即使使用普通随机生成器，也**严禁采用 SOL `io.py` 的隐式按张量名猜分布**，必须显式声明每个张量的初始化分布。

### Q2. 什么情况下必须使用 custom generator（或离线物化的专用生成器）？`[设计建议]`
触发以下**任一条**即必须使用 custom generator（或将其确定性输出物化为 `safetensors`）：
1. **跨张量耦合与打包不变量**：如 Task 1 的 `(qweight, s2_zeros, s2_scales, s1_scales)` 与 `(A, ascales)`，或 SOL 的 NVFP4/FP8 耦合三元组；
2. **数值安全域护栏**：如 Task 2 的 `up`-only 溢出帽、避开 `g<=-15` 配超大 `|up|` 以及 `amax >= 1e-2` 锚点保底；
3. **离散拓扑与反向一致结构**：如 MoE 唯一路由、变长 `cu_seqlens`、Paged KV、反向重放；
4. **高判别力定向见证**：覆盖真实与合成常规分布均无法触及的 ABI/舍入/归约死角。

### Q3. 如何选择输入分布及其参数？`[设计建议]`
采用**四步精简参数预算流程**：
1. **量级预算**：按算子维度定标保方差基线，使输出稳居目标浮点格式的黄金正规区（FP16 建议 $O(10^{-2}\text{–}10^2)$；线性层权重参考 $1/\sqrt{K}$ 与实测层倍率 `0.02..0.075`，SwiGLU 乘积加 `up`-only 硬帽 `< 65504`）。
2. **架构位置分层**：平滑/旋转入口选 `post_rot_heavy_tail`（Student-t `df=5`），弱平滑/SwiGLU 入口选 `per_channel_outlier`（0.2% 列 × 8–15×）+ `massive_token_outlier`，融合异构投影增配多尺度/次正规 `s1` 档位。
3. **核硬件边界对齐**：检查参考核切分（CTA 维度、`M=31/33/127/128/129` 与 `M==128 ∧ K>4096` 分派边界、`G=128` 组界、`blockDim=1024` vs 非 2 次幂 `D=11008/14336`），在边界处定点布设极值与见证。
4. **CPU 预检与反例回归闭环**：入库前在 CPU 上校验 100% 满足 ABI 不变量、确定性 SHA-256，并用变异内核（如 `early_half_gain`、`ReLU` 替换 `SiLU`、`-min(h)` 替换 `max(|h|)`、错误 `s2` 有符号扩展）验证见证与 checker 检出率。

### Q4. 什么情况下真实权重或真实 activation 是重要的？`[已确认事实]` + `[设计建议]`
- **真实权重不可替代处**：① **真实打包/加载/数值域兼容性**（如实证发现 `v_proj` 100% FP16 次正规 `s1` 与 `qkv_proj` 5,868× 跨度）；② **含值相关分支/稀疏/压缩/离群路由的核**（如 LLM.int8() 混合精度路由或权重稀疏跳过）。
- **真实权重不足之处**：稠密无分支 INT8 MMA 主循环延迟主要由 `(M, N, K)` 与布局主导（`[未验证假设]` 功耗/L2 压缩与次正规 epilogue 微效应待 H100 实测），且真实权重 0% 覆盖 `s2_zeros` 回绕与 `s2>=128`，并死锁在源模型形状。
- **真实 Activation 重要处**：动态量化容差标定（Task 2 / `down_proj`）、MoE 路由负载均衡与动态稀疏注意力。仅权重真实而激活合成时，**必须逐张量标注“真实权重 + 合成激活”**。

### Q5. 如何处理没有公开 checkpoint 的研究型量化算法？`[设计建议]`
实行**四级渐进替代梯队（4-Tier Fallback Ladder）**：
1. **Tier 1**：若论文开源离线量化脚本，在公开基础模型单层运行导出合法字节切片。
2. **Tier 2（主力）**：构建**最小忠实算法合成器**（如 Task 1 方法 2：合成多尺度浮点 → 严格执行论文核心量化公式 → 官方打包器），零外部资产、适配任意 `(N, K)`、自动保留全部内在耦合。
3. **Tier 3（必备补丁）**：配套受限逻辑/定向边界见证（方法 1），覆盖算法保护区间永远触及不到的 ABI 边界。
4. **Tier 4（按需）**：借用近邻架构公开 checkpoint 的粗粒度量纲（通道尺度跨度、次正规比例）校准 Tier 2 超参，不做黑盒拟合。

### Q6. 如何清晰区分四类数据？`[设计建议]`
在元数据中实行**逐张量（per-tensor）互斥 `source_class` 四分法**，允许单条 workload 按张量组合：
1. **`real_checkpoint` / `real_trace`**：直接源自固定版本真实模型权重或真实推理采集（附 HF repo/commit/key/SHA-256）。
2. **`legal_synthetic_*`**（如 `legal_synthetic_progressive_qoq`, `legal_synthetic_joint_a8`, `legal_synthetic_swiglu`）：经忠实量化流程或受控分布生成的常规合法合成数据。
3. **`empirical_resampled`**：以完整组或输出通道（Unit 4a/4b，融合层分层）重采样拼接的数据（附源 revision 与采样单元）。
4. **`targeted_adversarial_witness`**：为触发特定 ABI/归约/舍入缺陷人工构造的定向见证，**严禁混入性能聚合分数**。

### Q7. 如何在 Workload 中记录生成方法、分布参数、种子与数据来源？（兼顾上游 SOL 边界）`[设计建议]`
必须正视 `SOL-ExecBench@a9fa0804` 的**三条硬约束**（经独立 Verifier 复核）：① `Workload._validate_inputs` 禁止 `custom` 与非 `custom` 混用；② `custom_inputs_entrypoint(axes_and_scalars, device)` **不接收 `uuid`、`seed` 或分布参数**，因此未改动的 SOL 无法让同一道题的两条 `type: "custom"` workload 分别使用不同分布族或独立固定种子；③ `eval_driver.py:546` 对同一算子全部输出套用单一 `ToleranceSpec`。

因此采用**显式双层设计 + 运行器口径澄清**：
- **Layer 1：公共 `workload.jsonl`（严格遵守 SOL Pydantic Schema）**：
  - **在上游未改动 SOL 运行器下**：凡需指定不同分布族、独立固定种子、真实权重或定向见证的 workload，**一律离线按独立 `seed` 物化为 `safetensors`**（同一真实权重 blob 跨多个 `M` 共享路径，仅轻量激活独立保存）；`type: "custom"` 仅保留给“单一默认动态分布族、随运行器多轮刷新”的纯形状扩展 workload（且函数内严禁硬编码 `manual_seed`）。
  - **在 `quant-bench` 扩展运行器下**：支持从伴生 `workload_meta.jsonl` 读取 `(generator.id, seed, float_distribution)` 传入扩展生成器实现按条差异化在线生成，并按 `checker_policy` 路由至**逐输出张量自定义 Checker**（替代 SOL 的单一 `ToleranceSpec`）。
- **Layer 2：伴生 `workload_meta.jsonl`（按 `uuid` 1:1 强关联）**：
  - 记录 `task`, `task_revision`, `split` (`public`/`private`/`holdout`), `role` (`perf_benchmark`/`correctness_dist`/`correctness_witness`), `timing_eligible`, `model_ref`, `generator.{id, version, seed}`, 逐张量 `tensors.<name>.{source_class, provenance/float_distribution, coupled_with}` 及 `checker_policy`（含逐输出容差定义）。

### Q8. 如何合理区分 Correctness Workload 与 Performance Workload？`[设计建议]`
实行**“门禁解耦 + 性能样本仍先验正确性 + 物理文件拆分兼容未改 SOL”**：
- **`correctness_only` 集合（`timing_eligible: false`，若跑未改动 SOL 须单独存放于 `workloads_correctness.jsonl`，否则 `eval_driver.py:578` 会照常计时！）**：包含全部 `correctness_witness`（ABI 回绕、`s2=128 & z=1`、次正规 `s1`、`W8=-128`、强抵消、中点双舍入、`ascale=0`、修订版 Task 2 tie-safe 见证）与极端分布压力（`M=31/33/127/129` 尾行、BOS 巨量尖峰、多量级扫频）。执行最严阻断门禁（双预填 `NaN`/`+Inf`、输入只读快照、独立 oracle、100% 通过），**任一失败即整题 `INCORRECT`，绝不参与计时与榜单速度比聚合**。
- **`perf` 集合（`timing_eligible: true`，独立存放于 `workloads_perf.jsonl`）**：仅包含真实 LLM 投影与典型批大小（decode `M=1, 32, 128` 与 prefill `M=512, 2048`，覆盖全部 CUDA 分派分支含 `M==128 ∧ K>4096`），搭配真实权重或方法 2 + 现实联合激活（D3/D4a）。**计时前仍须先过同版本正确性校验**（防候选仅在大形状走损坏快路径），按 decode/prefill 分口径报告中位数与 p10/p90。注：若采用离线物化 `safetensors` 配合未改 SOL，因 `eval_driver.py:422` 会对静态文件空跑 10 轮相同检查，`quant-bench` 驱动可对静态见证跑 1 轮（加双预填），仅对在线随机分布跑多轮刷新。

---

## 7. Task 1 与 Task 2 具体 Custom Generator 设计与示例（独立 Verifier 修订版）

> **实现状态透明说明**：核心打包逆映射、Task 1 方法 1/2 及 Task 2 常规分布与 Trap A/B/C 已在 `scratch/workload-designer/generators_proto.py`（纯 Python 3.12 + R1 `scalar.so`）完成 CPU 实测（`validation_output.json`）。以下伪代码已吸收独立 Verifier 的全部 `CRITICAL`/`MAJOR`/`MINOR` 修订（含 `synthetic_qkv_subnormal_s1` 参数化比例、`s2=128` 强制 `z=1`、Task 2 `up`-only 线性帽与 `g<=-15` 护栏、以及能 100% 抓 `ReLU` 与 `-min(h)` 的修订版 Task 2 见证），其中标注 `[待落地封装]` 的辅助函数尚未合入 `generators_proto.py` 的 PyTorch 封装中。

### 7.1 Task 1 (`qserve_w4a8_g128_gemm`) Generator 伪代码

```python
def generate_task1_workload(M, N, K, profile, seed, real_weight_blob=None, qkv_split=(2/3, 1/6, 1/6)):
    rng = SeededRNG(seed)  # 独立 per-workload 种子，消除顺序依赖

    # --- 1. 权重四元组 (qweight, s2_zeros, s2_scales, s1_scales) ---
    if profile == "real_ckpt_synth_act":
        # 方法 3：加载经 SHA-256 校验的真实 Llama-3-8B L0 切片 (o_proj / qkv_proj / down_proj)
        qw, z2, s2_p, s1 = load_safetensors_weights(real_weight_blob)
    elif profile in ("synthetic_progressive_qoq", "synthetic_qkv_subnormal_s1"):
        # 方法 2：零均值合成浮点 -> 2-Stage 保护 QoQ ([-119, 119] + G=128 U4) -> 官方 32x32 打包
        # 注：方法 2 假设组均值近零 (w_min <= 0 <= w_max)；若未来模拟强偏置权重需另行处理 z 截断
        if profile == "synthetic_qkv_subnormal_s1":
            # [待落地封装] 参数化 qkv_split：GQA Llama-3-8B 用 (2/3, 1/6, 1/6)，MHA Llama-2 用 (1/3, 1/3, 1/3)
            ch_std = build_fused_qkv_channel_stds(N, K, split=qkv_split,
                                                  q_std=0.023, k_std=0.0021, v_std=1.0e-4, rng=rng)
            s1_floor = FP16_MIN_SUBNORMAL  # 5.96e-8，允许真实 v_proj/k_proj 级别的合法次正规 s1
        else:
            ch_std = (1.0 / sqrt(K)) * exp(rng.normal(0.0, 0.35, size=(N, 1)))
            s1_floor = FP16_MIN_NORMAL     # 6.10e-5
        W_fp = rng.normal(0.0, ch_std, size=(N, K))
        s1   = fp16(maximum(s1_floor, amax(abs(W_fp), axis=1) / 119.0))
        W_s1 = clip(round_even(W_fp / fp32(s1)[:, None]), -119, 119)       # Stage 1 保护 INT8
        W_g  = W_s1.reshape(N, K // 128, 128)
        s2   = maximum(1, round_even((W_g.max(-1) - W_g.min(-1)) / 15.0))  # uint8
        z    = clip(round_even(-W_g.min(-1) / s2), 0, 15)                  # uint4
        q    = clip(round_even(W_g / s2[..., None]) + z[..., None],
                    q_lo(z, s2)[..., None], q_hi(z, s2)[..., None])        # 显式广播，硬保 q*s2<=255 & W8∈INT8
        qw, z2, s2_p = pack_omniserve_g128(q, s2, z)                       # 对齐 w4a8_linear.py:142-283
    else:
        # 方法 1：定向 ABI 见证（均用精确二进有理 s1/ascales 以支持零歧义校验，或配 R1 4u 区间）
        # - s2=128 符号位组：强制 z=1 且同时植入 q=0 (W8=-128) 与 q=1 (W8=0)，杜绝 z=0 退化全零！
        # - offset_wrap 组：s2∈[9..16], z∈[9..15] 使 z*s2>128 (s2_zeros 存正字节) 且满足 q*s2<=255
        # - subnormal_s1 组：s1=2^-19 (~1.9e-6), ascale=2^-8 (~3.9e-3) 直接放大早乘 FP16 下溢清零
        # - cancel / midpoint / ascales=0 见证：复用 R1 numerical.py 定向构造
        q, s2, z, s1 = build_targeted_weight_witness(N, K, profile, rng)
        qw, z2, s2_p = pack_omniserve_g128(q, s2, z)

    # --- 2. 激活二元组 (A, ascales) ---
    if profile.startswith("witness_"):
        A, ascales = build_direct_activation_witness(M, K, profile, rng)
    else:
        X_fp16  = fp16(sample_float_activation(M, K, act_family(profile), rng))  # D3 / D4a / D4b / D2
        amax    = maximum(amax(abs(X_fp16), axis=1), 1e-3)
        ascales = fp16(amax / 127.0)
        A       = rni_sat_s8(fp32(X_fp16) * (127.0 / amax[:, None]))             # 对齐 fused_kernels.cu:83

    assert verify_task1_contract(A, qw, z2, s2_p, s1, ascales)  # [待落地封装] 校验形状/dtype/I1/I2/Y有限
    return {"A": A, "qweight": qw, "s2_zeros": z2, "s2_scales": s2_p, "s1_scales": s1, "ascales": ascales}
```

### 7.2 Task 2 (`qserve_silu_mul_quant_a8`) Generator 伪代码（修正 `up`-only 护栏与抗 `ReLU` 见证）

```python
def generate_task2_workload(M, D, profile, seed):
    rng = SeededRNG(seed)
    if profile == "witness_silu_abs_multistride_tiesafe":
        # 修订版确定性无歧义见证（堵住 ReLU 替换、-min(h) 替换与 warp-0 丢弃三大反例）：
        # 1. 每行交替主导极值符号：偶数行 -127，奇数行 +127（彻底拦截 -min(h) 与 max(h)）
        # 2. 主导极值列跨步长/跨 warp 轮换：col_r ∈ {D-1, D-33, D-768, 1024, 0, ...}（拦截尾步长与 warp-0 bug）
        # 3. 设三类非退化 gate 测试真正 SiLU 曲线：
        #    - j % 5 == 0: gate = -4.0, up = 64.0 * row_scale -> silu(-4)*64 = -4.604 -> 码约 -18 (ReLU 得 0，必抓！)
        #    - j % 5 == 1: gate = +1.0, up = 16.0 * row_scale -> silu(1)*16 = 11.70  -> 码约 +47 (ReLU 得 +64，必抓！)
        #    - 其余列:     gate = +32.0, dyadic up -> 精确整数码
        # 4. 每元素经 CPU 校验在未融合 FP16 与融合 FP32 两条路径下距半整数边界均 >= 0.15（0 码差 0 scale 差）
        gate, up = build_revised_tiesafe_witness(M, D)
    else:
        # [待落地封装] D4a (swiglu_channel_outlier) / D3 (Student-t df=4) / D4b (BOS 正负尖峰)
        gate, up = sample_swiglu_gate_up(M, D, profile, rng)
        # 护栏 1：先将 gate 与 up 自身硬截断在安全 FP16 范围内，杜绝 fp16(gate) 溢出为 ±inf
        gate = clip(gate, -12.0, 1024.0)   # 兼顾护栏 3：阻断 g <= -15 与超大 |up| 引发 9 级次正规分歧！
        up   = clip(up, -32768.0, 32768.0)
        # 护栏 2（修正自独立 Verifier 反例）：仅线性缩放 up，对任意正负 gate 均保证 |silu(g)*u| <= cap
        cap  = 48000.0 if profile == "massive_token_outlier" else 32768.0
        prod = abs(silu_fp32(gate) * up)
        up   = where(prod > cap, up * ((cap / prod) * 0.99), up)
        # 护栏 3（防 Trap B/C 零行与次正规 scale）：对 amax < 1e-2 的行，植入干净正门控锚点列而非盲目乘缩放
        gate, up = plant_positive_anchor_if_tiny(gate, up, min_amax=1e-2)

    X = concat([fp16(gate), fp16(up)], axis=-1)  # 连续 FP16 [M, 2*D]
    assert verify_task2_contract(X, cap=cap, min_amax=1e-2, min_gate=-12.0)  # [待落地封装]
    return {"X": X}
```

### 7.3 修订版示例 Workload（彻底消除 `CRITICAL-1/2/3` 冲突）

以下示例严格做到：① **凡带独立 `seed` 与差异化分布的 workload 在上游 SOL 层均采用 `safetensors` 物化**（仅单一默认动态族才用 `custom`）；② **所有 `tolerance` 均与 `checker_policy` 自洽**（Task 1 由 R1 `4u` 区间校验而非宽松 `0.01`，Task 2 声明逐输出 `per_output_checker` 而非危险的全局 `max_atol=1.0`）；③ 补齐 CUDA 第 3 条分派分支 `M == 128 ∧ K > 4096`：

```json
// [1] Task 1 Public Perf（真实 Llama-3-8B L0 qkv_proj，原生含 24.3% 次正规 s1 + 合成旋转后轻重尾联合 A8）
// workloads_perf.jsonl (SOL 公共层；由 quant-bench 路由至 qserve_r1_4u_rounding_interval_v1 校验):
{"uuid":"t1-pub-perf-l3-8b-qkv-m128-real","axes":{"M":128,"N":6144,"K":4096},"inputs":{"A":{"type":"safetensors","path":"blobs/qserve_w4a8_g128/t1-pub-perf-l3-8b-qkv-m128-real.safetensors","tensor_key":"A"},"qweight":{"type":"safetensors","path":"blobs/qserve_w4a8_g128/llama3_8b_l0_qkv_proj.safetensors","tensor_key":"qweight"},"s2_zeros":{"type":"safetensors","path":"blobs/qserve_w4a8_g128/llama3_8b_l0_qkv_proj.safetensors","tensor_key":"s2_zeros"},"s2_scales":{"type":"safetensors","path":"blobs/qserve_w4a8_g128/llama3_8b_l0_qkv_proj.safetensors","tensor_key":"s2_scales"},"s1_scales":{"type":"safetensors","path":"blobs/qserve_w4a8_g128/llama3_8b_l0_qkv_proj.safetensors","tensor_key":"s1_scales"},"ascales":{"type":"safetensors","path":"blobs/qserve_w4a8_g128/t1-pub-perf-l3-8b-qkv-m128-real.safetensors","tensor_key":"ascales"}},"tolerance":{"max_atol":0.0,"max_rtol":0.0,"required_matched_ratio":1.0,"max_error_cap":null,"allow_negative_inf":false}}
// workload_meta.jsonl:
{"uuid":"t1-pub-perf-l3-8b-qkv-m128-real","task":"qserve_w4a8_g128_gemm","split":"public","role":"perf_benchmark","timing_eligible":true,"generator":{"id":"task1_hybrid_real_w_synth_a","version":"0.2.0","seed":20260101},"tensors":{"qweight":{"source_class":"real_checkpoint","hf_repo":"mit-han-lab/Llama-3-8B-QServe-g128","hf_revision":"ade8a3884742fb31bcb76fd98cd4ed589aa58a70"},"s1_scales":{"source_class":"real_checkpoint","subnormal_frac":0.243},"A":{"source_class":"legal_synthetic_joint_a8","float_distribution":{"family":"post_rot_heavy_tail","student_t_df":5.0,"base_std":0.5,"row_scale_log_std":0.25},"quantizer":"qserve_per_token_sym_a8_v1"},"ascales":{"source_class":"legal_synthetic_joint_a8","coupled_with":"A"}},"checker_policy":{"name":"qserve_r1_4u_rounding_interval_v1","bypass_sol_flat_tolerance":true,"pre_round_ulps":4,"required_matched_ratio":1.0}}

// [2] Task 1 Public Perf（覆盖 CUDA 第 3 分派分支 M==128 && K>4096：Llama-3-8B down_proj 真实权重 + 通道离群 A8）
// workload_meta.jsonl (对应 workloads_perf.jsonl 为 safetensors):
{"uuid":"t1-pub-perf-l3-8b-down-m128-real","task":"qserve_w4a8_g128_gemm","axes":{"M":128,"N":4096,"K":14336},"split":"public","role":"perf_benchmark","timing_eligible":true,"generator":{"id":"task1_hybrid_real_w_synth_a","version":"0.2.0","seed":20260104},"tensors":{"qweight":{"source_class":"real_checkpoint","projection":"mlp.down_proj"},"A":{"source_class":"legal_synthetic_joint_a8","float_distribution":{"family":"swiglu_channel_outlier","base_std":0.6,"outlier_channel_frac":0.002,"outlier_mult":15.0}}},"checker_policy":{"name":"qserve_r1_4u_rounding_interval_v1","bypass_sol_flat_tolerance":true}}

// [3] Task 1 Private Correctness Witness（独立存放于 workloads_correctness.jsonl，严禁进入计时！）
// workload_meta.jsonl:
{"uuid":"t1-priv-corr-witness-abi-full","task":"qserve_w4a8_g128_gemm","axes":{"M":33,"N":192,"K":512},"split":"private","role":"correctness_witness","timing_eligible":false,"generator":{"id":"task1_witness_abi_dyadic","version":"0.2.0","seed":20260202},"tensors":{"qweight":{"source_class":"targeted_adversarial_witness","invariants":["offset_wrap_z_times_s2_gt_128","s2_eq_128_with_z_eq_1_and_q0_q1","w8_includes_minus128","all_q_times_s2_le_255"]},"s1_scales":{"source_class":"targeted_adversarial_witness","exact_dyadic":true,"includes_fp16_subnormal_2e_neg19":true},"A":{"source_class":"targeted_adversarial_witness","includes_int8_min_minus128":true},"ascales":{"source_class":"targeted_adversarial_witness","exact_dyadic":true,"includes_zero_row":true}},"checker_policy":{"name":"qserve_r1_4u_rounding_interval_v1","bypass_sol_flat_tolerance":true}}

// [4] Task 2 Public Perf（离线物化 safetensors，逐输出语义 checker 彻底杜绝全局 max_atol=1.0 漏检！）
// workload_meta.jsonl (对应 workloads_perf.jsonl 为 safetensors):
{"uuid":"t2-pub-perf-l3-8b-m128-swiglu","task":"qserve_silu_mul_quant_a8","axes":{"M":128,"D":14336},"split":"public","role":"perf_benchmark","timing_eligible":true,"generator":{"id":"task2_swiglu_realistic","version":"0.2.0","seed":20260301},"tensors":{"X":{"source_class":"legal_synthetic_swiglu","layout":"concat(gate[M,D], up[M,D])","float_distribution":{"family":"swiglu_channel_outlier","gate_std":1.0,"up_std":1.0,"gate_clip":[-12.0,1024.0],"up_clip":[-32768.0,32768.0],"outlier_channel_frac":0.002,"gate_outlier_mult":8.0,"up_outlier_mult":8.0,"fp16_intermediate_cap_up_only":32768.0,"min_row_amax":0.01}}},"checker_policy":{"name":"qserve_t2_per_output_scale_and_tieband_v1","bypass_sol_flat_tolerance":true,"outputs":{"ascales":{"dtype":"float16","max_atol":1e-5,"max_rtol":2e-3,"required_matched_ratio":1.0},"codes":{"dtype":"int8","tie_band_halfwidth":0.08,"max_diff_in_tieband":1,"max_diff_outside_tieband":0,"required_matched_ratio":1.0}}}}
```

---

## 8. 推荐立即实施的最小方案（MVP）与后续可选实验

### 8.1 可立即并行落地的最小可行方案（v1 MVP）`[设计建议 / Design Recommendation]`

无需改动 R2 主架构，仅在工作负载资产、生成脚本与校验配置层落地 **5 项最小动作**：
1. **建立伴生 `workload_meta.jsonl` + 物理拆分 `workloads_correctness.jsonl` / `workloads_perf.jsonl`**：按 `uuid` 1:1 锁定独立 `seed`、`source_class`、`timing_eligible` 与 `checker_policy`；在未改上游 SOL 驱动时，通过离线物化 `safetensors` 与物理分文件彻底防止见证样本混入计时或因单入口 `custom` 丧失多分布能力。
2. **复用 R1 已验证的 3 个真实权重切片（`o_proj`/`qkv_proj`/`down_proj`）为共享 `safetensors`**：覆盖 `M ∈ {1, 32, 128, 512, 2048}`（显式含 `M=128, K=14336` 覆盖全部 4 条 CUDA 分派分支），搭配联合 Float→A8 激活（`qkv` 用 D3，`down`/`o` 用 D4a），并强制启用 R1 `4u` 校验（严禁退回 `atol=0.01`）。
3. **部署 Task 1 方法 2 合成器 + 完整私密 ABI 见证组**：方法 2 覆盖 `gate_up_proj` 与 `Llama-2-13B` 等缺失形状（增配参数化 `synthetic_qkv_subnormal_s1` 档位）；`workloads_correctness.jsonl` 必须完整覆盖全部 6 项不可省略的边界见证：**① `z·s2>128` 正回绕 + `s2=128 & z=1` + `W8=-128` + `ascales=0`、② 次正规 `s1`（`2^-19` 配 `ascale=2^-8`）、③ `K=14336` 强抵消、④ `midpoint/double_round` 双舍入、⑤ `M ∈ {31, 33, 127, 129}` tile 尾行边界、⑥ BOS 巨量 token 尖峰**。
4. **部署修订版 Task 2 生成器与逐输出 Checker**：所有常规/离群分布采用 `gate ∈ [-12, 1024]` + `up`-only 线性帽（`32768..48000`）+ 正门控锚点保底（`amax >= 1e-2`），覆盖 `D=11008` 与 `D=14336`；配 1 条修订版 `witness_silu_abs_multistride_tiesafe`（验证 100% 拦截 `ReLU`、`-min(h)` 与跨步长/warp 丢失）；强制使用**逐输出 Checker**（`ascales` 紧容差 + `codes` tie-band 限制）。
5. **加装生成后不变量预检与变异烟雾门禁（禁止隐式按名启发式）**：每批生成的资产入库前自动执行 CPU 合法性断言，并针对 `early_half_gain`、`ReLU` 替换、`-min(h)` 替换、有符号 `s2` 扩展四个变异做 100% 检出率回归测试。

### 8.2 后续可选实证实验清单（按优先级排序）`[未验证假设 / Unverified Hypothesis]`

| 优先级 | 拟验证实验 | 要解决的未验证假设 | 预期产出 |
|---:|---|---|---|
| **P0** | **Task 2 H100 合同冻结与逐输出 tie-band 校准** | 官方未融合基线（`--use_fast_math`）与融合 FP32 候选在真实 H100 上的精确最大相对误差、`tie_band_halfwidth`（拟 `0.08`）以及全零行/次正规 `ascales` 合同语义。 | 冻结 Task 2 合同与逐输出 checker。 |
| **P1** | **补全并端到端核验 `generators_proto.py` 修订版与 PyTorch 封装** | 将独立 Verifier 修订的 `synthetic_qkv_subnormal_s1`、`s2=128 & z=1`、`up`-only 护栏、修订版 Task 2 见证及全部 `[待落地封装]` 函数合入并在 PyTorch/H100 环境通过 R1 reference 校验。 | 产出可接入 R2 的生产级生成脚本。 |
| **P1** | **次正规 `s1_scales` 在 H100 Epilogue 上的错误捕获与延迟实测** | 真实 `v_proj` 100% 次正规 `s1` 在 H100 CUDA/Triton 核（含 `--use_fast_math` / FTZ）上是否引发额外微码延迟或静默清零？ | 验证次正规 `s1` 见证与真实 `qkv_proj` 的实测价值。 |
| **P2** | **扩展真实权重统计至第 1–31 层与 `gate_up_proj`** | 验证 Layer 0 的 `v_proj` 100% 次正规 `s1` 与 `down_proj` K 组单调性（`ρ=0.9999`）在深层与其它模型家族（Llama-2/Qwen）是否普遍成立。 | 决定是否需按层深配置多套权重参数。 |
| **P2** | **真实 Serving 激活采样与分布延迟敏感度实测（v2）** | 在真实 QServe 推理时 dump `down_proj`/`qkv_proj` 真实激活，实测权重/激活分布对稠密 W4A8 GEMM 与融合 SwiGLU+Quant 稳态延迟的影响（L2 压缩、功耗频率效应）。 | 决定 v2 是否有必要采集真实激活轨迹进入性能集。 |

---

### 附录：可追溯中间证据与独立核验索引

所有脚本、机器可读 JSON、中间分析与对抗核验报告均保存于独立研究目录（主仓库 `kernel-agent-bench` 与 `.worktrees/qserve-r1` 经 `git status` 确认零改动，`.worktrees/qserve-r2` 全程零接触）：
- **方向 1（SOL 固定版本清单与版本核对）**：`scratch/sol-auditor/{sol_custom_tasks_inventory.md, sol_custom_tasks_inventory.json, build_inventory.py, diff_revisions.py, reconcile_stats.py}`
- **方向 2（SOL Quant 逐题源码、`io.py` 与策略分类）**：`scratch/sol-code-analyst/{sol_quant_custom_generators_audit.md, sol_quant_code_index.json, sol_default_random_generator_audit.md, sol_nonquant_and_taxonomy.md}`
- **方向 3（QServe 语义审计与真实权重 CPU 统计）**：`scratch/qserve-stats/{compute_qserve_stats.py, qserve_real_weight_stats.json, qserve_real_weight_stats.md}`
- **方向 4（B1/B3/Task C 设计与 CPU 原型）**：`scratch/workload-designer/{b1_b3_c_design_draft.md, generators_proto.py, sample_workloads.jsonl, sample_workloads_meta.jsonl, validation_output.json}`
- **独立跨模型对抗核验（Gemini 4 Hydrogen XHigh）**：`scratch/indep-verifier/{verification_report.md, verify_all.py, verification_results.json}`
