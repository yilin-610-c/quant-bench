> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# 从低比特量化研究特征到 GPU Kernel-Agent Benchmark

**导师汇报背景文稿 / 团队共同参考 / PPT 制作底稿（v0.1）**  
**整理日期：2026-10-14**  
**汇报场景：**导师已知项目大方向为 Kernel Agent；本次汇报最近的文献与源码探索、首个 pilot 设计、评价体系和后续里程碑。建议 18–20 分钟主体讲述，另留答疑。  
**当前状态：研究与基础设施设计已推进；C1/C2 语义合同仍是草案，正式 GPU/agent/energy 实验结果尚未构成已验证结论。**

> **本文件用法**：第 1–7 节作为小组的技术与研究概念参考；第 8–10 节直接作为 PPT 大纲、里程碑与答疑底稿。主 PPT 讲研究逻辑和一两个技术例子，不逐项讲所有数值边界。建议在所有页面将表述标注为“已确认的外部事实 / 我们的方案 / 待实验验证”。

---

## 0. 先讲清楚：我们到底想做什么？

### 0.1 一句话目标

**我们希望评估 Kernel Agent 面对低比特量化研究中出现的、具有代表性的计算与系统约束时，能否生成满足明确合同、具有竞争力的 GPU 实现，并解释其正确性、性能、能耗与存储成本。**

我们**不是**要求 agent 从一篇论文中原样重写作者的 CUDA kernel，也**不是**简单新增一批名叫 INT4/FP4 的 GEMM 题。

我们的出题流程拟为：

```text
低比特量化论文 / 算法—系统协同设计工作
                │ 提供真实挑战与证据
                ▼
         Feature extraction
         （抽取一个值得测的特征）
                │ 记录保留/省略/自定义
                ▼
       Human-reviewed contract
       （公开定义任务语义和接口）
                │
                ├── Reference / independent oracle
                ├── Workloads / boundary fixtures
                └── Candidate freedom / resource policy
                │
                ▼
          Kernel Agent candidates
                │
                ▼
       Correctness / Latency / Memory
       / Energy / Agent-search cost
                │
                ▼
      分析能力、优化策略与失败模式
```

**论文是特征来源（provenance），最终冻结的 task contract 才是正确性依据（authority）。** QServe-inspired 的任务不等于“完整复现 QServe”。

### 0.2 我们目前有三条研究问题（RQ）

- **RQ1：正确实现。** Agent 是否能实现明确规定的低比特数值、分组、packing、metadata 等任务语义？常见失败是什么？
- **RQ2：高效实现。** 在不限制单一算法写法的情况下，Agent 能否找到有竞争力的 GPU 计算策略？它如何在 setup、steady-state latency、存储和能耗之间取舍？
- **RQ3：评测增量。** 以量化研究特征组织任务并设计受控测试，是否能提供普通低精度算子/子图成绩不能直接解释的能力诊断？

**RQ3 目前是研究假设，不是已经证实的 gap。** 已有 benchmark 在量化、融合、多 kernel、状态和部分工程部署方面都有覆盖；我们的任务是用实验证明这套任务组织究竟增加了什么观察能力，而不是宣称“别人完全没做”。

### 0.3 对现有工作应当承认什么？

研究审计已经确认，SOL-ExecBench 的 Quant 题包含 FP8/NVFP4 子图；FlashInfer-Bench 包含 packed NVFP4 等低精度 API；TritonBench 有 INT4 consumer；其他项目也已经覆盖量化生成、repack、KV cache 的相关功能。一个 benchmark task 也**不等于**只允许一次 GPU kernel launch。[1–4]

因此，以下说法不宜出现在 PPT：

- “现有 benchmark 完全没有低比特任务”；
- “现有 benchmark 全都只能单 kernel”；
- “现有低精度任务都是成熟生产内核”；
- “我们的 checker 一定能发现原 checker 漏掉的错误”；
- “只要题目来自论文，就代表测量了不同能力”。

可以更准确地说：**我们考虑一种以研究方法中的可执行特征为组织单位的评测设计，并关注这些特征在 contract、workload、checker 及生命周期成本中如何被真实观察。**

---

## 1. 核心概念：Kernel Agent、Task、Kernel、Workload 与 Benchmark

### 1.1 什么是 GPU Kernel 和 Kernel Agent？

GPU kernel 是在 GPU 上运行的计算程序。一次调用（GPU launch）启动一个 kernel；但一次上层计算往往由多个 kernel 与 GPU/host 端工作组成。

例如一次量化 Linear 可以写作：

```python
# 示意伪代码，不是某个 benchmark 的原始实现

def run(x, packed_w, scales):
    a8, a_scale = quantize_activation(x)  # GPU kernel A
    w8 = reconstruct_weight(packed_w, scales)  # GPU kernel B
    y = int8_gemm(a8, w8)                  # GPU kernel C
    return rescale(y, a_scale, scales)     # GPU kernel D / fused epilogue
```

这可以是**一道 task、一个提交入口、四个 GPU kernels**。候选也可以融合为更少的 kernel，或分成更多 kernel；是否允许由接口和执行政策决定。

**Kernel Agent** 指能够读取任务信息、生成/修改 CUDA、Triton 或其他 GPU 程序、运行编译与测试、结合性能反馈迭代优化的智能体。与只生成一次代码的模型不同，agent 的工具权限、反馈和搜索预算本身也是实验条件。

### 1.2 什么是 Task、Workload、Candidate、Baseline？

| 名称 | 定义 | C2 例子 |
|---|---|---|
| Task / Definition | “必须计算什么”的语义、接口与约束 | FP16 X 动态量化为 A8，消费固定 W4 表示，返回 Linear 结果 |
| Workload / Fixture | 对一项任务的具体实例，包括形状、输入数值及运行情境 | `M=8,N=4096,K=4096`、指定 codes/scales、某随机种子 |
| Candidate / Solution | Agent 提交的实现，可以是多文件、多 kernel 的计算流程 | Triton quantize + reconstruction + GEMM，或融合版本 |
| Reference | 实现任务目标的清晰程序 | Python/PyTorch 的数学语义实现 |
| Oracle | 产生可信期望答案的方法 | 与 candidate 相互独立、经手算与交叉检查的参考计算 |
| Evaluator | 组织输入、执行、正确性与成本测量、结果记录的系统 | 对候选运行并输出 correctness、latency、memory 等 |
| Baseline | 用于解释性能的合法参照实现 | 同合同下已验证的 staged GPU 实现；不自动等于慢速数学 oracle |

**Task 固定函数，Workload 决定在哪里测，Evaluator 决定实际能看见哪些错误。** “合同里写了 group”并不意味着测试实际发现了 group indexing 错误；必须有跨 group 的区分性输入和合适的 checker。

### 1.3 GEMM 为什么常见？

GEMM（General Matrix-Matrix Multiplication）的基本形式为：

$$
C=\alpha AB+\beta C_{\mathrm{old}}.
$$

深度学习 Linear 常为 `Y=XWᵀ`，其中 `X[M,K]`、`W[N,K]`、`Y[M,N]`。约需 `2MNK` 次乘加相关操作，性能高度依赖 `M/N/K` 与数据复用。LLM 的 decode-like workload 往往 `M` 小，而 prefill-like `M` 较大；这可能改变带宽、启动和计算瓶颈。因此只测试一种 `M`，不足以概括一种低比特实现的系统表现。

---

## 2. 现有 benchmark 的“题”究竟从哪里来？五种来源与实际例子

这部分是建议 PPT 必讲的概念。不同出题来源**不是高低优劣排序**，而是决定了“什么知识和约束已经给定、agent 需要补充什么”。

### 2.1 模型子图（Model-derived Computational Subgraph）

**含义：** 从某个真实模型的计算图或模型代码中，截出一个有意义的局部计算函数（可包含多个算子），整理成独立任务。它不等于整个模型，也不等于已经部署的优化 kernel。

**具体例子：SOL-ExecBench 的 `028_nvfp4_attention_qkv_projection_with_rope`。** 来源是 Qwen3-8B-NVFP4 的相关模型结构；一道任务接受 BF16 hidden states、packed NVFP4 Q/K/V 权重、scale、RoPE cos/sin 等，在 reference 中包含动态量化、三路投影 GEMM、Q/K RMSNorm 和 RoPE，再输出 Q/K/V。它虽然有 attention 字样，却**没有要求对 KV cache 进行跨调用更新**。[1][2]

```text
一个模型的局部 forward
BF16 hidden + packed FP4 projection weights
               ↓
         quant + 3 GEMMs
               ↓
         RMSNorm + RoPE
               ↓
        Q/K/V output tensors
```

**它主要评价：** 给定模型局部计算的可执行语义，agent 能否正确且快速实现。单题可以有多个 GPU launch。不能因“来自真实模型”便声称“复制了生产 kernel”。

### 2.2 算子 API（Operator / Production API）

**含义：** 给定库或框架中某个函数的接口语义（签名、I/O、dtype、layout、边界与约束），要求候选成为该 API 的正确高性能实现。API 可能对应底层多个 GPU kernel。

**具体例子：FlashInfer-Bench 的 `gemm_nvfp4_n2048_k2048`。** 外部输入是已经 packed 的 NVFP4 activation/weight 数据及对应 block scales 和 global alpha，输出 BF16 结果。问题核心是按既有 API 的表示与数值语义**消费 packed NVFP4 数据**；不是要求从原始 FP16 权重重新发明 NVFP4 量化方案。[3]

```text
API already defines:
packed A/B + scales + alpha  →  quantized GEMM output
                       ↓
                 implement/optimize
```

**区别于模型子图：** 任务权威通常是一项功能 API 及其参考语义，而不是从某个模型 forward 任意截取的路径。

### 2.3 生产需求 / 真实工程任务（Production Engineering Requirement）

**含义：** 一个真实项目中的性能问题、bug 或功能变更要求，通常明确了可以修改的函数/文件、兼容条件、现有回归测试及性能目标。完成任务不仅要数学正确，还可能要保证项目其他模块能继续运行。

**具体例子：RealisticTritonBench 从 PyTorch、vLLM、SGLang 已合并的 PR 中整理任务。** 所审任务类别包括 AWQ 权重的预展开优化、split-K 计算和量化 KV/cache 相关更改。一个典型要求可能是：“优化指定量化矩阵乘入口，保留原 API 行为，并通过项目单元测试与下游非退化测试”。这是**工程需求形式的示例表述**，不是逐字引用某一条 PR 描述。[4]

**它主要评价：** agent 是否能在现有代码库约束下完成可集成的修改，而不只是写一段孤立算子。

### 2.4 人工规格（Hand-crafted Specification）

**含义：** Benchmark 作者为了测试某项能力，自行编写自然语言规则、参考代码、输入生成器和正确性测试。它可以参考现实计算，也可以有意放大某类边界；不必直接对应某个模型或 PR。

**具体例子：KernelBenchX 的 `linear_w4a16`。** 题面要求 INT4 权重量化、特定符号/packing 等实现特征，输入仍是浮点权重/activation，reference 是浮点 `F.linear`，检查包含输出误差与对量化痕迹的启发式审查。这里“希望 kernel 内部进行了量化”和“输出检查实际验证了哪种量化语义”需要区别对待。[4]

**它主要评价：** 人为规定的能力目标；质量取决于 specification、fixture 与 checker 是否一致。

### 2.5 我们的方法：论文特征驱动（Paper-informed, Feature-oriented）

**含义：** 从低比特量化论文中提取“即使不复制作者 kernel，仍然有意义”的计算/表示/数值/执行特征，显式声明哪些保留、哪些抽象、哪些自己定义，然后构造 task family。

**具体例子：从 QServe progressive group quantization 抽取**“packed UINT4 codes + 整数 group scale/zero → INT8-compatible logical reconstruction → A8 Linear”，形成 C1（已量化 A8 输入）和 C2（FP16 X 进入后动态 A8 量化）。[5][6]

```text
QServe paper: two-stage quantization + W4A8 system design
                        │
              留下特征 r=b(q-z)
              + group axis / INT8 r
                        │
           独立规定 benchmark ABI 与数值域
                        │
                 C1 / C2 tasks
                        │
           agent 自由选择 tile、layout、fusion、repack
```

**定位上的注意事项：**“论文特征驱动”本身是任务构建方法，不会自动证明任务难度、覆盖或新颖性优于已有题。必须用真实实验说明是否获得新增的诊断信息。

### 2.6 用一张表完成 PPT 对照

| 题目来源 | agent 通常拿到什么 | 具体代表 | 测量重点（概括） |
|---|---|---|---|
| 模型子图 | 局部 forward 的可执行语义、shape、参考函数 | SOL-028 | 真实模型计算模式的正确实现/优化 |
| 算子 API | 固定功能接口与表示 | FlashInfer packed NVFP4 GEMM | API 合规与性能 |
| 工程需求 | 目标项目、指定修改范围和回归测试 | RealisticTritonBench 量化 PR 类任务 | 可集成工程修改 |
| 人工规格 | 作者自己设计的规则、输入和 oracle | KernelBenchX W4A16 | 指定能力和数值/实现约束 |
| **我们** | 从论文抽出的特征 + 人工审核后的公开合同 | QServe-inspired C1/C2 | **特征性约束下的正确性、优化及成本诊断** |

**导师问“已有工作能不能加这样的 task？”：**很可能能。我们不需要证明现有框架无法表达，才可以研究新 task construction 与 evaluation；首轮也不准备为了两个任务另建通用平台。

---

## 3. QServe 作为第一个案例：它提供了什么特征？

### 3.1 W4A8KV4 是不同数据对象的低精度选择

- **W4（weights）：**模型权重以 4-bit code 与 metadata 压缩存储，固定权重可在部署前准备。
- **A8（activations）：**当前进入量化 GEMM 的 activation 可动态转为 INT8，scale 由当前输入决定。
- **KV4（KV cache）：**历史 token 的 K/V 可用 4-bit 和相关 scale/zero metadata 保存；当前 token 与历史状态有不同生命周期。

这些标识的是不同数据对象的精度，**不等于模型内部一切张量都永远是 4/8 bit**。主矩阵运算可使用 INT8×INT8、INT32 accumulate；某些输出仍为 FP16。[5]

### 3.2 从 QServe 抽取的权重消费数学结构

定义 `W[N,K]`、分组长度 `G`、`g(k)=floor(k/G)`：

$$
r_{n,k}=b_{n,g(k)}\bigl(q_{n,k}-z_{n,g(k)}\bigr),\quad
\widehat W_{n,k}=s^W_n r_{n,k}.
$$

其中：

| 符号 | 逻辑含义 | 第一 pilot 的暂定表示 |
|---|---|---|
| `q` | 权重码值 | UINT4 `[0,15]`，两个码值 packed 进一个 UINT8 byte |
| `z` | 每组 zero-point | 逻辑 UINT4 `[0,15]` |
| `b` | 每组整数 scale | 正整数，暂用 UINT8 容器 |
| `sW` | 每 output channel 的外层浮点 scale | 第一版草案 FP32（原 QServe 的所审路径多为 FP16） |
| `r` | 重建后的**逻辑整数权重** | 必须在 signed INT8 `[-128,127]` 中 |

该结构连接 **W4 storage** 与 **INT8-compatible compute**。`r` 是数学逻辑量，不要求候选真正把完整 `r[N,K]` 存进 GPU memory。

QServe 原论文的 weight producer 还涉及逐通道 INT8、保护范围、逐组 INT4 的两个阶段；当前 C1/C2 刻意**只保留消费端特征**，不评价原权重从 FP16 生成 q/b/z 的完整算法，不评价校准/GPTQ 或端到端模型精度。[5][6]

### 3.3 QServe 还有哪些可抽出的不同任务？

| 候选 | 核心特征 | 为什么不立刻都做 |
|---|---|---|
| **C1** | 已经有 A8 + W4，执行整数分组重建的 linear | 简单、用于定位消费路径 |
| **C2** | 浮点 X 每次动态 A8，再做同一 W4 linear | **首个主 pilot**，兼顾表示消费与动态量化 |
| C3 | Per-channel W4A8，zero correction 使用**原始 FP X 的行和** | 另一条有意近似的数值语义，不是 C2 的追加阶段 |
| C4 | FP 权重到两阶段 progressive representation 的生成 | 必须进一步定义 scale 选择、量化和 packing 的 producer oracle |
| C5 | SmoothAttention、历史 KV4 消费、当前 KV4 append | 同时涉及 RoPE、attention、cache mutation 与跨调用状态，首轮过大 |

有必要纠正一个常见误解：**C3 不是“C2 额外加一个后处理算子”。** C3 来自不同的 per-channel 近似路径，其计算需要原始 X 行和，数值函数本身不同。[6]

---

## 4. 首个 Pilot：C1/C2 的 Mathematical Contract（建议主 PPT 放一页，细节做备份）

> 本节转述 `c1_c2_semantic_contract_v0.1.md` 的探索草案。`G=128`、paper-style `r=b(q-z)`、C2 主任务与 C1 对照等已形成方向决定；**S1–S5 中若干 exact arithmetic、ABI、合法域和输出选择尚未完成最终批准/实验校准**。因此以下是探索版定义，不是最终发布的 benchmark v1。[7]

### 4.1 两道题共享的权重语义

令 `G=128`，`K` 是 128 的正整数倍，`H=K/128`，`g(k)=floor(k/128)`。

$$
q_{n,k}\in[0,15],\quad z_{n,h}\in[0,15],\quad b_{n,h}\in[1,255]
$$

并限制实际重建值：

$$
r_{n,k}=b_{n,g(k)}(q_{n,k}-z_{n,g(k)})\in[-128,127].
$$

这是**数学整数运算**，不是四位减法自动回绕，也不要求 `b*q` 的中间乘积留在 signed INT8。比如 `b=16,q=15,z=8`，`b*q=240`，但正确重建 `r=112`，合法。

### 4.2 C1：Pre-quantized A8 + W4 consumer

输入 `A[M,K]`（INT8 codes）、`sA[M]`（每行 scale）、固定 W4 表示；定义：

$$
D_{m,n}=\sum_{k=0}^{K-1}A_{m,k}r_{n,k},
\qquad
T_{m,n}=s^A_m s^W_nD_{m,n}.
$$

探索版数学输出目标：

$$
Y^\star_{m,n}=\operatorname{RN}_{32}(T_{m,n}).
$$

`D` 按精确整数求和定义，`RN32` 表示舍入到 FP32 nearest-even。实际 GPU accumulator 可以采用合法的高效类型和顺序，只要满足最终数值验收规则。正式 `atol/rtol` **尚未冻结**。

C1 **不再量化 A**，也不应擅自按 A 求 amax 覆盖外供的 sA。

### 4.3 C2：Current FP16 X → A8 quantization → 同一 C1 消费

C2 输入 `X[M,K]`（FP16），对每行计算：

$$
a_m=\max_k|X_{m,k}|.
$$

对非零行，探索版 quantizer：

$$
s^A_m=\operatorname{RN}_{32}(a_m/127),\qquad
A_{m,k}=\operatorname{clip}_{[-127,127]}
\left(\operatorname{RNE}_{\mathbb Z}
\left(\operatorname{RN}_{32}(X_{m,k}/s^A_m)\right)\right).
$$

`RNE_Z` 表示最接近整数、恰在中间时舍入至偶数；全零行采用 `sA=1,A=0`。这是 **benchmark-clean 自定义规则**，与原 QServe 所审 FP16 scale 路径的部分舍入细节不同，不能称为逐指令复刻。[7]

最重要的关系：

$$
\boxed{\operatorname{C2}(X,W)=\operatorname{C1}(Q(X),W)}.
$$

这里的等号是**同一数学目标函数**的关系，不要求两种 GPU candidate 的输出逐 bit 相同。

### 4.4 第一版外部 ABI 草案

| Tensor | Shape | Dtype | 作用 |
|---|---|---|---|
| `qW` | `[N,K/2]` | UINT8 bytes | 两个 UINT4 权重 code / byte |
| `b`, `z` | `[N,K/128]` | UINT8 | 逐组整数 scale / zero |
| `sW` | `[N]` | FP32 | 通道外层 scale |
| C1: `A`, `sA` | `[M,K]`, `[M]` | INT8, FP32 | 已量化 activation 与 decode scale |
| C2: `X` | `[M,K]` | FP16 | 当前浮点 activation |
| `Y` | `[M,N]` | FP32 | 暂定输出 |

Packing 草案：偶数 `k` 在 byte 低四位，奇数 `k` 在高四位，即：

$$
qW_{n,j}=q_{n,2j}+16q_{n,2j+1}.
$$

因此逻辑 codes `[9,8]` 对应 `0x89`，`[8,9]` 对应 `0x98`。外部 canonical ABI 统一，**agent 内部 layout 完全可以改变**，但相关转换成本要按规则记录。[7]

### 4.5 一个可以直接在 PPT 解释的区分性数值例子

取 `M=N=1, K=256, G=128`，因此有两个 group：

- group 0：`b=1,z=8`；group 1：`b=2,z=8`；
- `q[0]=9, q[128]=9`，其余 q 等于所在组 z，因此其他 r 为 0；
- C1 中 `A[0]=127, A[128]=1`，其余为 0；`sA=sW=1`。

于是：

$$
r_0=1(9-8)=1,\quad r_{128}=2(9-8)=2,\quad
Y^\star=127\times1+1\times2=129.
$$

若 C2 的原始 FP16 X 改为 `X[0]=127, X[128]=0.75`，探索版量化产生 `A[0]=127,A[128]=1,sA=1`，所以正确 C2 结果仍是 129；若**绕过量化**直接计算原始 X，则得到 `127+0.75×2=128.5`。这是可用于检查量化语义的 witness，**不是已运行的 agent 实验结果**。

### 4.6 Contract 固定什么？Agent 可以自由选择什么？

| 必须保持 | 通常允许自由变化 |
|---|---|
| 分组轴/长度、codes/zero/scale 数值含义 | kernel 数量、warp/CTA/tile 形状 |
| A8 数值目标、合法输入域、输出类型 | 是否物化 A/r/D 中间张量 |
| 公共外部 ABI 与只读要求 | 内部 repack/reorder/swish 和 private layout |
| 当前 X 的计算必须发生在本次 run | 融合/拆分、group factorization、计算流水线 |
| 已决定的 prepare/run 归账边界 | 固定 W 的合法预处理、不同合法算法与指令 |

**特别重要：**预展开整个 W4 为 INT8 可能数学上合法，但它改变 persistent memory 和 setup 成本。第一轮偏好允许并记录完整生命周期，再根据 H100 数据决定是否增加 compressed-only 资源约束。

---

## 5. Benchmark 如何工作：Contract → Fixture → Oracle → Checker → Result

### 5.1 为什么光有 `torch.allclose` 不够？

数值比较只是一道检查。一个可信 evaluator 至少要分别处理：

1. **Fixture 合法性。** 输入形状、dtype、metadata 和实际 `r` 是否符合合法域？非法 fixture 是测试工具错误，不能记成 agent 失败。
2. **可信期望结果。** Reference/Oracle 是否真的实现所冻结的数学定义？
3. **外部正确性。** 输出 shape/dtype、有限值、数值误差、只读输入是否被修改。
4. **运行合规。** 是否把当前 X 相关工作藏进 fixed-W setup？是否违反已公开的资源政策？
5. **测量可信度。** 候选和 baseline 是否在同一 H100、workload、缓存与计时边界下运行？

因此建议将 `numerical correctness`、`runtime compliance`、`measurement validity` 作为**三个独立状态**记录。[8][9]

### 5.2 Reference 与 independent oracle 的区别

- **Reference：**人容易阅读的 Python/PyTorch 算法描述，可用向量化提高速度。
- **Independent oracle：**用另一种相对独立的实现（例如 tiny input 上逐元素循环、手动解 byte/group）计算期望答案，降低共享 bug 的概率。
- **Hand-worked witnesses：**少量可以人工直接算出答案的案例，用来交叉验证 oracle。两个程序相等不能保证二者都正确。

即使拥有 H100，**tiny CPU oracle 仍然很有价值**：`M=N=1,K=256` 的逐元素逻辑只需很少操作，目的是排查数学/索引/舍入，而非 GPU 性能。GPU 负责 candidate correctness 和正式性能测量；CPU oracle 不应该跑大尺寸性能 benchmark。

### 5.3 两类测试数据

**代表性 fixtures：**普通有效分布、small-M 与 larger-M、不同矩阵尺度，目标是观察 agent 在合理负载上的功能和系统表现。

**定向边界 fixtures：**跨 `k=127→128` group、非零 zero、多种 b、signed r 边界、nibble 顺序、A8 rounding tie、全零行、相同形状但 X 值更新等。目标是识别明确的错误机制。

例如某组全部 `b=1,z=0`，漏读 b/z 的错误实现也可能通过。**合同包含 group metadata ≠ 实测已经检验 group metadata。** 需要让不同 groups 的值真正改变输出。[7]

### 5.4 Controlled mutations：怎么知道 checker 有区分力？

对一个已知正确的基线，人工制造局部错误：

| 故意错误 | 测试如何触发 | 预期 |
|---|---|---|
| group index 总用 0 | K≥256，两组 metadata 不同且均贡献结果 | 拒绝 |
| 忽略 z | 选择非零 z 与可区分的 codes | 拒绝 |
| 交换 high/low nibble | 让相邻 codes 不同、activation 有选择性 | 拒绝 |
| C2 绕过 A8 | 选原值与量化后值明显不同的 X | 拒绝 |
| 复用旧 X 的输出 | 同 shape 连续改变 X 内容 | 拒绝 |
| 合法 group factorization | 用等价代数式求和 | **应该接受** |

**既防 false acceptance，也防 false rejection。** 不能把一种合法实现未生成中间 `r` 当成错误。最终容差政策需要在正对照与错误见证基础上校准，然后预先冻结；不能为了让某个候选通过而临时改阈值。

---

## 6. Metrics：我们准备测什么？怎么测？

**第一原则：correctness 是有效性门槛，但不能代替资源合规与测量可信性。** 通过必要判定的 candidate，才进入有效的性能比较；失败本身要保留在覆盖率/失败类别中，而不是从分母消失。[9]

### 6.1 指标总览

| 指标 | 定义 / 单位 | 计划测量方式 | 初期如何报告 |
|---|---|---|---|
| Correctness | 是否满足合同；误差值、通过案例数 | 独立 oracle + shape/dtype/数值/输入只读检查 | pass/fail/blocked + 错误类型与覆盖率 |
| Complete run latency | 一个完整 `run` flow 的时间，ms/μs | H100 上受控预热、GPU event/CUPTI 或同步 wall 计时；覆盖多 kernel | 每 workload 原始 samples、统计量 |
| Setup cost | 固定 W `prepare` 一次性成本，ms | 从进入 prepare 到所有 CPU/GPU 工作完成；另记 build/load | 单列 setup wall/GPU，不能加总两个不同视角 |
| First-run latency | 第一次真正调用时间 | 新 prepared context 第一次 run，单独记录 | 与 steady-state 分列 |
| Persistent memory | 跨调用保留的额外 GPU 存储，bytes/MiB | 确认候选持有的 allocation；尽可能结合 allocator/profiler | 存储大小 + 测量覆盖范围 |
| Peak workspace / live memory | 准备或运行阶段的峰值存储 | 受控 allocator/设备观测；区分 allocated/reserved | 按阶段报告，不混称“精确总显存” |
| Energy | GPU 在指定测量窗口内消耗的能量，J | 待负责同学验证 H100 的能耗接口；重复运行、同窗口计量 | `J/call`、不确定性与测量 scope |
| Power | 测量窗口平均功率，W | 由同一 measurement protocol 测得/派生 | 辅助诊断，不等同 Energy |
| Agent search cost | 达到正确/某性能的搜索成本 | token、attempt、wall、GPU seconds、工具调用与反馈轨迹 | 先单列，不与 candidate latency 混淆 |

### 6.2 性能计时要说明“到底计了哪段”

推荐生命周期：

```text
build/load  →  prepare(fixed W)  →  run(X1) → run(X2) → ... → release
                 ↑ 一次性             ↑ 当前调用必需工作都计入
```

- **Build/load：**编译、导入、JIT 的实际时间和 cache 状态，单独记录。
- **Prepare：**固定权重的重排、pack、reconstruct、生成 private buffer；**不能偷用未来 X**。
- **Run：**当前 X 的 row statistics/A8 quantization、真正的 GEMM、必要的中间转换和 GPU 完成等待；不能只测最后一条 GEMM kernel。
- **First run：**可能包含 lazy init，应单列，而不能在 warmup 中悄悄抹掉。
- **Steady state：**在公开的 cache/graph/重复策略下计时，记录 estimator（例如 median）和原始分布。

需要区分 `GPU flow time` 和 `synchronized host wall time`：它们回答的不是完全一样的问题，也不能简单相加。[8]

**Speedup** 只对同合同、同 workload、相同计时口径且都正确的 baseline/候选定义：

$$
S_w=\frac{T_{\mathrm{baseline},w}}{T_{\mathrm{candidate},w}}.
$$

### 6.3 Setup 摊销：为什么只看稳定延迟可能误导？

假设一份 W 要被复用 `R` 次，可以定义该序列的平均成本：

$$
T_{\mathrm{amortized}}(R)
=\frac{T_{\mathrm{setup}}+\sum_{i=1}^{R}T_{\mathrm{run},i}}{R}.
$$

若 run 近似稳定：

$$
T_{\mathrm{amortized}}(R)\approx\frac{T_{\mathrm{setup}}}{R}+T_{\mathrm{run}}.
$$

**示例：**将 W4 全部展开成 INT8 的方案可能 setup 更长、persistent memory 更大，但 steady-state GEMM 更快。另一方案保留 packed W4、每次在线重建，可能使用更少内存，却增添 decoder 计算。最终优劣取决于 `R`、M/N/K、cache 行为和资源需求，不能预先宣称某一策略必胜。

### 6.4 Memory 的可复现测量口径

至少区分：

1. **Canonical weight bytes**：公开 ABI 的原始 `qW+b+z+sW`，可按 shape 计算。
2. **Persistent extra device bytes**：candidate 为自己额外保留的展开权重、私有 layout、长期 buffer。
3. **Peak live bytes / temporary workspace**：某一 prepare/run 阶段同时存活的实际 storage 峰值。
4. **Allocator reserved**：可能包含分配器缓存，**不等于** candidate 真实 live payload。

例如 `N=K=4096,G=128` 时，当前 canonical ABI 重量约为 `8.27 MiB`，完整 INT8 W 约为 `16 MiB`，完整 FP16 W 约为 `32 MiB`。这些是容量推导，不是 H100 实测。实际计量需要记录哪些 allocator/provider 被覆盖；无法测得全部时诚实标 `partial` / `not_measured`。[8]

### 6.5 Energy：当前仅定指标含义，具体采集由另一成员负责

能耗不是功率。近似关系为：

$$
E=\int P(t)\,dt,\qquad
E_{\mathrm{per\ call}}\approx\frac{E_{\mathrm{after}}-E_{\mathrm{before}}}{R}.
$$

NVIDIA NVML 的 `nvmlDeviceGetTotalEnergyConsumption` 提供设备累计能耗读数（mJ，支持情况须在 H100 节点实测确认）。短 kernel 的单次能耗非常小，因此一般需要重复调用构成足够长的测量窗口，比较多次重复的稳定性。[10]

必须先明确所测是**GPU 设备窗口能耗**还是完整服务器/服务系统能耗；GPU 读数也可能包含 idle/background 消耗。记录测量范围、GPU 是否独占、频率/功率状态、采样方法与不确定性。不能用 TDP×latency 冒充实测能耗。

若单独记录 `E_setup`、`E_run`，可在同一生命周期情境下讨论：

$$
E_{\mathrm{amortized}}(R)
=\frac{E_{\mathrm{setup}}+\sum_{i=1}^{R}E_{\mathrm{run},i}}{R}.
$$

目前**不冻结能耗测量协议与总评分**；该模块由组内负责人后续提供验证计划，再与 runner 对接。

### 6.6 最初怎样评分？

建议先按以下顺序：

```text
valid inputs and oracle
        ↓
numerical correctness + approved runtime policy
        ↓
measurement validity
        ↓
per-workload latency / memory / energy / setup metrics
        ↓
coverage, failure taxonomy, optional Pareto analysis
```

**不要一开始发明** `Score = 0.5×Speedup + 0.5×EnergySaving`，也不要自动把 oracle 当高性能 baseline。

C1/C2 先分别报告。对同一个 task 的不同 M 也先分 small-M/larger-M 展示；所有指标未测就是 `not_measured`，数值应为 `null`，不能用 0 表示。之后若需要单一聚合再考虑 geomean speedup、fast@p、覆盖率与 Pareto，但必须预先说明分母和失败处理。[9]

---

## 7. 首阶段技术架构与研究现状（截至本稿整理）

### 7.1 推荐采用最小独立 harness，而不是重写整个 benchmark 平台

Codex 对 SOL、FlashInfer、KernelBench、ATReX 的框架结构进行了固定版本的源码对比，结论是：两个 pilot task 更适合先做**薄的独立 evaluation harness**，借鉴定义、候选、阶段化检查、计时和结果格式，而不需要马上 fork 大型平台。[8]

```text
Task spec + contract + fixture
              │
              ├── Independent oracle
              │
Candidate artifact → load/build → prepare(W) → run(current input)
                                               │
                                               ▼
                                      correctness checking
                                               │
                                               ▼
                                       latency/memory records
                                               │
                               energy provider (以后接入)
                                               │
                                               ▼
                                    JSONL + raw artifacts
```

最初只需：C1/C2 adapters、fixture generator/validator、reference/oracle、candidate prepare/run/release、基本 error categories、JSONL 和日志存档。**Agent orchestration 与 energy instrumentation 不必在第一阶段内建。**

### 7.2 三个判定状态务必独立记录

| 状态 | 回答的问题 | 典型例子 |
|---|---|---|
| Numerical correctness | 数学函数对不对？ | 漏 z、错 group、绕过 A8 |
| Runtime compliance | 资源/prepare/只读/状态规则是否满足？ | 缓存当前 X 结果、违反内存上限（如未来设置） |
| Measurement validity | 性能/能耗测量是否可信且可比？ | GPU 被外部负载干扰、计时只覆盖最后 GEMM |

`compile_error`、`oracle_error`、`invalid_input`、`oom`、`numerical_fail`、`not_measured` 也应分开记录，不能把测试环境失败算成 agent 数值失败。[8][9]

### 7.3 当前已完成 vs 尚未完成

**已完成的设计/静态证据（可在汇报中说“我们已完成”）：**

- 既有 Kernel Agent benchmark 与低精度任务的定向文献/源码审计；
- QServe 特征抽取，比较 C1–C5，并确定先探索 C1/C2；
- C1/C2 数学与接口合同 v0.1 草案，附带手算见证；
- 最小架构、基础设施选项、结果 schema、评分方案和实现优先级的设计文档。

**当下仍需实验验证：**

- S1–S5 部分设计选择及独立 reference/oracle 是否一致；
- targeted fixtures 能否稳定识别故意设计的错误，同时接受合法代数变换；
- H100 环境能否可靠运行现有候选、建立性能基线；
- setup/peak memory 是否能完整、可重复记录；
- 能耗接口是否稳定、指标协议是否可比较；
- agent 在 C1/C2 上的实际成功率、优化策略与搜索成本；
- 新任务是否真的提供已有 benchmark 结果之外的诊断价值。

**注意：**本稿整理时未接收到新一轮 Codex 的可执行结果；若正式汇报前有新的成功运行日志，需更新“已完成”的陈述，并明确运行时间、硬件、版本和案例覆盖。

---

## 8. 后续研究路线与可检查的 Milestones

时间按阶段相对安排，最终须结合 capstone 截止日期和 HPC 资源调整，不把以下时间承诺成已经确认的项目排期。

| Milestone | 预计阶段 | 关键工作 | 退出标准 / 研究决策 |
|---|---|---|---|
| **M1：Contract & Correctness** | 近期（约 1–2 周） | 审核探索版 S1–S5；构建两个独立 oracle、手算锚点、定向 mutation tests、最小 harness | 对已批准的输入域，合法实现被接受、典型错误有 witness；可以决定首次正式 correctness policy |
| **M2：H100 Baselines & Measurement** | 后续约 2 周 | 完整 GPU 正确性；staged/预展开与压缩消费的可解释方案；small-M/larger-M；setup/runtime/memory | 能在同一合同和计量边界下报告至少两种策略的真实成本；发现 instrumentation 的限制 |
| **M3：Small Agent Pilot** | M2 后约 2 周 | 固定 agent/model/tools/budget，独立 attempts，记录错误类别与最好实现 | 得到可解释的探索性成功率/性能轨迹；判断 C1/C2 是否有足够研究价值 |
| **M4：Feature Extension & Analysis** | 条件触发 | 根据 M3 选择 C3/C4/C5 或第二篇不同量化方法；扩展 benchmark 与分析 | 测试观点是否能跨不同特征成立，或主动缩小/转向问题 |

### 8.1 必须保留的 decision gates

- **Gate A：数值合同可靠么？** 如果独立 oracle 自相矛盾，先修规格，不能直接扩大 agent 测试。
- **Gate B：GPU 测量可解释么？** 如果 prepare、first-run、steady-state 混在一起，速度数字暂不能支持部署取舍。
- **Gate C：新的任务组织增加了什么？** 如果性能与失败诊断和现有最近邻任务没有区别，诚实记录并考虑重新选特征或专注评价方法，而不是硬说“新 benchmark 必要”。
- **Gate D：能耗测量有效么？** 如果窗口噪声与 scope 无法控制，先标为探索性或缺失，不把不可靠数据进入 Pareto/评分。

### 8.2 三人 Capstone 的现实边界

最终交付可以是一套**少量但经良好验证的 task family + 可复现 harness + 小规模 agent 能力分析**，而不必是一套覆盖全部量化论文的通用服务系统。

避免同时承诺：完整 QServe 推理、全模型精度评估、通用自动论文解析、多 GPU 架构排名、复杂 agent 平台、几十篇量化方法、正式排行榜。若 pilot 有正结果，再有证据地扩展。

---

## 9. 对应 15–25 分钟导师汇报的 PPT 页面建议

建议 **12 页主体，18–20 分钟讲述 + 讨论**。导师熟悉 Kernel Agent，所以不需要重新科普 Agent 的基础，但要讲清这个项目为什么选择量化特征这一评测切面。

| Slide | 标题建议 | 核心信息与画面 | 时间 |
|---|---|---|---|
| 1 | 项目方向与本次汇报目标 | 一句话 RQ、当前进展、下一步 | 0.5–1 min |
| 2 | 为什么新量化方法仍需 kernel engineering？ | 论文 feature 与部署实现间的差距；packing、metadata、fusion、layout | 1.5 min |
| 3 | 现有 benchmark 都从哪里出题？ | 5 种任务来源对照，SOL/FlashInfer/Realistic/KBX/我们 | 2 min |
| 4 | 我们的研究问题与假设 | RQ1/RQ2/RQ3；明确不是“以前没有 INT4” | 1.5 min |
| 5 | Proposed Construction Methodology | Paper → Feature → Contract → Workloads/Oracle → Agent/Evaluation 图 | 1.5 min |
| 6 | QServe：方法与实现挑战 | W4A8KV4 与整数分组重建；只留一条关键公式 | 1.5 min |
| 7 | First Pilot：C1/C2 | C1 已量化消费；C2 加当前 A8；输入/输出小图 | 1.5 min |
| 8 | 合同与 Checker：测到了什么？ | `r=b(q−z)`、129 vs 128.5 的见证、合法 factorization | 2 min |
| 9 | Evaluation：不只延迟 | correctness gate + setup/latency/memory/energy/search cost | 1.5 min |
| 10 | 已完成什么？目前有什么证据？ | Completed / In Progress / Not Yet Tested；Codex 实测结果插槽 | 1 min |
| 11 | Milestones / Risks / Gates | M1–M4 时间线、每一阶段退出标准 | 2 min |
| 12 | 预期贡献与希望导师反馈的问题 | 任务构建、验证、agent analysis；风险与反馈请求 | 1 min |

**讲述技巧：**Slide 3–5 建立研究定位，Slide 6–8 用 QServe 和 C1/C2 证明方案可操作，Slide 9–11 证明评价与项目计划不是空话。不要在主讲中逐条展开所有 S1–S5、所有 dtype 边界或整个 JSON result schema。

### 9.1 可直接改成 PPT 讲稿的三段话

**研究动机（Slide 2–4）：**  
“现有 Kernel Agent benchmark 已经包含大量低精度计算任务，也支持多 kernel 和复杂子图，所以我们的出发点不是填补‘没有 INT4/FP4’的空白。我们关注另一种研究场景：新的量化研究经常引入特定表示、数值约束和系统优化机会，而这些挑战未必能从普通算子类别得到充分诊断。我们想用可控、可复现的任务来具体检验这一点。”

**方法设计（Slide 5–8）：**  
“我们的任务从论文中抽取有意义的 feature，但不要求复现论文原始 kernel。第一组从 QServe 提取 W4 与整数 group metadata 的重建结构，定义 C1 消费题及 C2 动态量化+消费题。合同固定数学函数和外部表示，允许 agent 选择融合、重排、预展开或在线解码。我们通过独立 oracle、边界样例和故意错误变体确认评价器究竟测到了什么。”

**研究现状与计划（Slide 9–12）：**  
“我们目前完成了相关工作和 QServe 的证据审计，形成 C1/C2 合同与最小 harness 设计，但还没有把设计本身说成 GPU/agent 结果。下一步先建立可执行 correctness 闭环，再在 H100 上对比合法实现的延迟、setup 和存储。能耗由组内独立验证测量流程后接入。只有在 pilot 给出新的诊断信息后，才决定是否扩展到更多方法或状态任务。”

### 9.2 备用页（问到才展示）

1. **术语层次**：task vs workload vs kernel launch / `prepare → run → release`。
2. **QServe 全流程**：离线 FP→INT8→W4、在线 A8、INT8 GEMM、SmoothAttention、KV4 cache。
3. **C1/C2 完整 ABI 和 S1–S5**：shape、dtype、zero row、rounding、合法域。
4. **Oracle / Mutation**：group boundary、漏 z、A8 bypass、合法 factorization。
5. **测量协议**：GPU flow、first-run、setup、persistent memory、energy scope。
6. **最近邻 benchmark 的特定任务**：SOL-020、TritonBench INT4 等，说明相似与差异。

---

## 10. 可能被导师问到的问题，以及建议回答

**Q1：这与现有 SOL/FlashInfer benchmark 的关系是什么？**  
A：已有 benchmark 可以承载不少类似任务，所以我们初期复用其设计思想，先做受控 task/contract/evaluator pilot。潜在贡献是研究特征的组织与能力诊断，不是先断言必须新建一个大型执行平台。

**Q2：为什么选 QServe？第一题为什么不是整个 QServe？**  
A：QServe 提供明确的 algorithm–system co-design 实例；W4 representation 到 INT8-compatible GEMM 的结构可定义、可构造边界测试，也在 H100 上有可行的计算路径。整套系统同时包含 producer、校准、KV 状态和 serving，会让第一批失败难以归因，因此先做 C1/C2。

**Q3：如果候选把 W4 完整展开，算不算违反低比特任务？**  
A：它未必违反数值合同。是否允许由公开 runtime policy 决定；初期允许并完整计量 setup、额外持久存储和 run cost。正式论文不能只看 warm GEMM 然后说候选高效处理了在线 W4。

**Q4：为什么已经有 H100 还需要 CPU oracle？**  
A：CPU oracle 只在极小输入上提供独立、可审计的数值真值，帮助验证 packing、分组和舍入；性能实验仍在 H100 上。并不是要在 CPU 上评估速度。

**Q5：加入 Energy 后最终如何打分？**  
A：Correctness 是必要门槛；暂先分项记录 latency、energy、setup 和 memory，并探索相同条件下的 Pareto 取舍。能耗采集协议由专门负责同学验证，不在没有数据时人为设权重总分。

**Q6：一个公开的 QServe task 能说明“未知量化算法”泛化吗？**  
A：不能。首轮只能验证这一类已公开特征的可测性与 agent 能力。要论证未见方法泛化，需要后续方法留出、变体留出或时间/信息控制；项目计划将此作为条件式扩展，而不是第一阶段承诺。

**Q7：最终的研究贡献可能是什么？**  
A：候选贡献包括论文特征到可执行 task 的设计流程、有效性更可解释的评价协议，以及 agent 在特定低比特约束下的正确性/优化/资源策略研究。最后保留哪一项为主贡献，要由 pilot 证据决定。

---

## 11. 参考材料与证据等级

### 11.1 本项目内部文档（用户/Codex 已提供，建议在 GitHub 固定提交版本）

- `GPU_Kernel_Benchmark_量化Runtime_证据审计.pdf`：九个 benchmark 的源头、任务边界、评估和研究定位审计。
- `qserve_feature_to_contract_audit.md`：QServe 固定版本的 feature archaeology、C1–C5、最近邻和 H100 候选 workload。
- `c1_c2_semantic_contract_v0.1.md`（此前的上传内容名为 `粘贴的 Markdown (1).md`）：数学/ABI/合法输入域的草案，**不是 frozen contract**。
- `infrastructure_options.md`：现有框架复用与薄 harness 选择。
- `minimal_architecture_v0.1.md`：任务、生命周期、checker 和 measurement 的最小职责划分。
- `result_schema_v0.1.md`：数据记录结构、未测量状态和 provenance。
- `scoring_options.md`：分项指标、正确性门槛、摊销与聚合选项。
- `implementation_priorities.md`：分阶段实施顺序与风险。

### 11.2 主要公开来源（用于 PPT Reference）

1. **SOL-ExecBench，官方介绍**：https://research.nvidia.com/benchmarks/sol-execbench/blog/introducing-sol-execbench ；论文 https://arxiv.org/abs/2603.19173 。模型子图、任务类别与评估目的。
2. **SOL-ExecBench 数据版本与任务**：https://huggingface.co/datasets/nvidia/SOL-ExecBench ，具体 SOL-020/028 的固定 revision、参考实现与 workload 见项目 PDF 审计。
3. **FlashInfer-Bench**：https://github.com/flashinfer-ai/flashinfer-bench ，固定代码版本与 packed NVFP4 示例见 `infrastructure_options.md`。
4. **KernelBenchX、TritonBench、RealisticTritonBench**：固定版本、对应任务的具体接口与最近邻差异见项目的证据审计及 QServe feature audit；正式引用时采用其中给出的 commit 链接。
5. **QServe 原论文（固定 v3）**：https://arxiv.org/abs/2405.04532v3 ，§4.1–4.3、§5.1–5.3；其代码路径与所审 commit 见 `qserve_feature_to_contract_audit.md`。
6. **QServe feature audit 的源代码证据**：`qserve_feature_to_contract_audit.md` 第 17 节列出了 OmniServe、DeepCompressor、SOL、TritonBench 的固定 commit 和文件/行号。
7. **Semantic Contract v0.1**：本项目草案；区分 APPROVED、PROPOSED S1–S5、OPEN R1–R11。数学例子见其第 12 节。
8. **基础设施/Result Schema**：见 `minimal_architecture_v0.1.md`、`infrastructure_options.md` 和 `result_schema_v0.1.md`。
9. **Scoring**：见 `scoring_options.md`，其中明确 correctness、runtime compliance、measurement validity 分开，以及不存在正式统一总分。
10. **NVIDIA NVML 官方接口文档**：https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html ，累计 GPU 能耗与功率接口说明。采样准确性及 H100 节点可用性仍需实际测量验证。

### 11.3 对外陈述规则（请保留）

| 证据等级 | 本稿示例 | 对老师的表达 |
|---|---|---|
| **公开来源事实** | SOL 从模型子图抽任务；QServe 提出 W4A8KV4 | “根据论文/固定代码版本……” |
| **我们已完成的设计** | QServe 特征抽取、C1/C2 合同草案、薄 harness 方案 | “我们提出并设计了……，尚未完成最终验证” |
| **数学推导或手算 witness** | 129 vs 128.5 | “可人工复核的检查样例，之后将实现测试” |
| **待进行的实验** | H100 speedup、memory、energy、agent 能力差异 | “我们计划测量……；当前无实测结果” |
| **研究假设** | 新 task organization 提供增量诊断价值 | “尚需与最近邻任务及 agent 结果比较验证” |

---

**本稿最终主旨：**不是“再做一个 INT4 GEMM 榜单”，而是**用经过审计的量化研究特征设计可执行且实现开放的 GPU task，并通过可信的正确性、性能、资源及 agent 过程证据，判断这种任务组织能额外告诉我们什么**。
