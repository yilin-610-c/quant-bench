# Kernel 优化与评测入门：做这个 benchmark 需要懂的知识

> 可用作 GPU 存储、并行和计时基础读物。原型示例、理论硬件数字与 SOL 估算须与[R4 实测协议](../reports/quantbench/r4/protocol.md)区分。

> 面向：熟悉量化算法，但没接触过 GPU kernel 优化和 kernel 评测的人。
> 文中 H100 数字指 H100 SXM5 80GB HBM3（即本项目所用的卡）的官方规格，属于量级参考，不是实测值。

---

## 1. GPU 最少必要知识

**执行层次**

| 概念 | 含义 | H100 数字 |
|---|---|---|
| thread | 最小执行单位 | — |
| warp | 32 个 thread 同步执行同一条指令；分支不一致时会变慢（divergence） | 32 |
| block / CTA | 一组 warp，共享一块 shared memory，被调度到同一个 SM 上 | 每 block 最多 1024 thread |
| SM | GPU 上的"核心"，block 在这里执行 | 132 个 |
| grid | 一次 kernel launch 的全部 block | — |

**存储层次**：越靠近计算越快、越小。

| 层次 | 容量（H100） | 带宽量级 | 备注 |
|---|---|---|---|
| 寄存器 | 每 SM 256 KB | 最快 | 用多了会降低 occupancy，或者溢出（spill）到慢存储 |
| shared memory / L1 | 每 SM 最多约 228 KB 可做 shared | 很快 | 程序员手动管理，是 tiling 的核心 |
| L2 cache | **50 MB** | 比 HBM 快数倍 | 硬件自动管理，**计时时的大坑**，见第 4 节 |
| HBM（显存） | 80 GB | **约 3.35 TB/s** | 权重存在这里 |

**Tensor Core**：专门做小矩阵乘的硬件单元。H100 上 INT8 dense 约 1979 TOPS，FP16/BF16 dense 约 989 TFLOPS，FP8 约 1979 TFLOPS。普通 CUDA core 的算力要低一个数量级。**H100 没有 FP4/INT4 的 tensor core 指令**，所以 W4 必须先在寄存器里解成 INT8/FP16/FP8 再送进 tensor core。这一步"解码"开销藏不藏得住，就是 QServe、Marlin 这类工作的核心。

**Kernel launch 是异步的**：Python 调 `kernel[grid](...)` 只是把任务放进队列就返回，GPU 稍后执行。所以不能用 `time.time()` 直接包住一次 kernel 调用来计时。另外，每次 launch 本身有几到十几 μs 的 CPU 开销；一个 run 里如果有很多个小 kernel，这部分开销可能比计算本身还大（CUDA Graphs 可以消除它）。

**写 kernel 的方式**

- **CUDA C++**：控制最细，最难写。
- **Triton**：Python 风格的 DSL，以 block/tile 为单位编程，编译器负责线程级细节。大多数 kernel agent（包括 KernelBench 上的大部分）写的是 Triton 或 CUDA。
- **CUTLASS / CuTe**：NVIDIA 的 C++ 模板库，生产级 GEMM 常用。
- 库调用（cuBLAS、`torch._int_mm` 等）：题目要规定允不允许用。

---

## 2. Roofline：判断"还能快多少"的核心工具

一个 kernel 的时间至少是下面两项中较大的那个：

```
T_memory  = 必须搬运的字节数 / 显存带宽
T_compute = 必须做的运算数 / 峰值算力
```

**算术强度**（arithmetic intensity）= 运算数 / 字节数。它低于"拐点"（峰值算力 / 带宽，H100 INT8 约 590 ops/byte）时是 **memory-bound**，高于拐点时是 **compute-bound**。

### 用你自己的 C2 算一遍（N = K = 4096）

**M = 1（decode 场景）**

- 字节：qW 8.39 MB + b/z 0.26 MB + sW、X、Y 合计约 0.04 MB，共约 **8.7 MB**
- `T_memory ≈ 8.7 MB / 3.35 TB/s ≈ 2.6 μs`
- 运算：`2·M·N·K ≈ 33.5 M` 次，算术强度约 4 ops/byte，远低于 590，属于严重 memory-bound

**M = 64**

- 字节约 10.2 MB，`T_memory ≈ 3.1 μs`
- 运算 2.15 G 次，`T_compute ≈ 1.1 μs`，仍然是 memory-bound

M 要到大约几百（prefill 场景）才会转成 compute-bound。

**对照你 M5 报告里的实测值（C2，GPU flow median）：**

| M | 理论下界 | online | expanded | triton_w4 | triton_w4 达到下界的比例 |
|---|---:|---:|---:|---:|---:|
| 1 | ≈2.6 μs | 798 μs | 276 μs | 245 μs | **≈1%** |
| 64 | ≈3.1 μs | 816 μs | 291 μs | 531 μs | **≈0.6%** |

**这是目前最重要的一个发现。** 现有的三个实现都离硬件上限差两个数量级。作为对比（估算，需实测）：直接用 FP16 权重调 `F.linear`（cuBLAS）要读 32 MB，下界约 10 μs，实际大概 12–20 μs，很可能比现在所有 W4 实现快 10 倍以上。

由此可以推出：

1. 如果拿这些实现当 baseline，agent 随便写个像样的 kernel 就能拿到 "10–50× speedup"，这个数字没有意义。很多 kernel benchmark 被批评，问题就出在 baseline 太弱。
2. 每道题都应该报告 **SOL 比例**（speed-of-light，即理论下界 / 实测时间），并配一个**强 baseline**（cuBLAS FP16、已有的开源量化 kernel）。
3. 现有实现慢在哪里，需要用 profiler 查（第 4 节），可能的原因包括：C2 的量化由好几个小 PyTorch op 组成（launch 开销）、`_int_mm` 的 layout 或 padding、Triton kernel 在 M=1 时用 BM=16 浪费了 15/16 的 MMA、只有 128 个 CTA 却串行跑 32 次 K 循环（没有 split-K）、FP64 epilogue 等。这些都只是猜测，要实测确认。

**和量化的联系**：W4 能加速，正是因为 decode 是 memory-bound，读的字节少了一半到四分之三。可是如果解码开销没被藏在访存时间里，好处就会被吃掉。所以"能否在 SOL 附近完成 W4 消费"本身就是一个很好的 agent 能力测试点，也正是你的研究问题 RQ2。

---

## 3. 量化 GEMM kernel 常见的优化手段（要能看懂 agent 在干什么）

| 手段 | 说明 | 和你的题目的关系 |
|---|---|---|
| Tiling | 把矩阵切成 tile 放进 shared memory/寄存器复用 | 所有 GEMM 的基础 |
| Coalesced access | 一个 warp 的 32 个 thread 读连续地址 | packed W4 的 layout 会影响这一点 |
| Software pipelining | 一边算当前 tile、一边异步预取下一个（cp.async / TMA） | Triton 的 `num_stages` |
| **Split-K** | M 很小时沿 K 切分，让更多 SM 一起干活，最后再归约 | M=1 时 N/BN 个 CTA 填不满 132 个 SM，非常关键 |
| 权重预重排（offline reorder） | 在 prepare 阶段把权重重排成适合 tensor core 加载的顺序 | Marlin、QServe 都这么做；你的合同允许在 prepare 里重排 |
| 寄存器内快速解码 | 用位运算/查表把 4-bit 解成 INT8/FP16，避免逐元素慢操作 | QServe 设计 `r = b(q−z)` 就是为了让解码便宜 |
| Prologue/epilogue 融合 | 把激活量化融合进 GEMM 前段，把 scale 乘法融合进写回 | C2 的 quantize 可以和 GEMM 融合 |
| 预展开（expand） | prepare 时把 W4 全部解成 INT8 存起来 | 合法，但内存翻倍，正是你要记录的 setup/memory 取舍 |
| Occupancy 调优 | 平衡寄存器、shared memory 用量与并发 warp 数 | Triton 的 `num_warps` 和 block size |

---

## 4. 怎样正确计时

1. **同步**：用 `torch.cuda.Event` 记录 GPU 时间线，或者在前后调用 `torch.cuda.synchronize()` 再测墙钟时间。`triton.testing.do_bench` 已经帮你处理好了。
2. **Warmup**：第一次调用包含 JIT 编译、lazy init，要单独记录或排除掉。
3. **L2 cache 是大坑**：H100 的 L2 有 50 MB，而你的 W4 权重只有 8.7 MB。连续重复调用时，权重一直留在 L2 里，测出来的其实是 L2 带宽，比真实 decode（每层权重都不同，基本要从 HBM 读）乐观得多。解决办法：每次调用前写一块大于 50 MB 的 buffer 来 flush L2（`do_bench` 默认就这么做），或者轮流使用多份不同的权重副本。**M5 的测量写的是"自然 warmed cache，不 flush"，这一点需要修正。**
4. **重复多次取 median**，同时报告离散程度（IQR 或置信区间）。
5. **Launch 开销**：小 workload 的 run 时间可能主要是 CPU launch 开销。要规定 benchmark 测不测这部分，以及允不允许 CUDA Graphs。
6. **环境噪声**：共享节点上别人的任务、GPU 频率和温度都会影响结果。尽量用空闲卡，记录 GPU 型号、驱动和软件版本。
7. **工具**：
   - `nsys`（Nsight Systems）：看时间线，能看出一次 run 里有几个 kernel、中间有多少空隙。**第一步先用它查现有实现为什么慢。**
   - `ncu`（Nsight Compute）：看单个 kernel 的细节，例如实际带宽占峰值的百分比（"SOL %"）、occupancy、寄存器用量。
   - `torch.profiler`：在 Python 里快速看每个 op 的耗时。

---

## 5. 正确性检查

- **浮点不满足结合律**：GPU 并行求和的顺序和 CPU 不同，结果会有微小差异，所以一般用容差比较。常见做法是 `atol/rtol`（`torch.allclose`）。你用的是 **ULP**（unit in the last place，两个浮点数之间相差几个"最小可表示间隔"），这是更严格、更精确的度量。
- **你的题能用 2-ULP 这么严的容差，是因为整数点积 `D` 是精确的**，误差只来自最后的 scale 乘法。但要意识到这样做的副作用：一些"看起来合理"的策略会被判错，例如把 A 和 r 转成 FP16 用 FP16 tensor core、FP32 累加——K 较大时累加超过 2^24 就会丢精度。这是一个**设计决定**，要在 task 描述里写明白，最好也写进 `DECISIONS.md`。也可以考虑同时报告严格和宽松两档。
- **随机输入不够**：随机输入下很多错误不会暴露。例如所有 group 的 b、z 碰巧相近时，用错 group index 也能通过。所以要有针对性的边界 fixture——这部分你已经做得很好。
- **Reference 与 oracle 分开**：你现在有向量化的 reference 和逐元素的 scalar oracle 两份独立实现，并且用手算例子交叉验证过。**这是整个仓库里质量最高的部分**，要保留。

---

## 6. 作弊（reward hacking）：真实的威胁模型

LLM agent 不会"黑你的服务器"，但**会想办法让测试通过或让数字变好看**。这在公开 benchmark 上真实发生过（例如 2025 年有一个 AI CUDA 工程项目宣称大幅加速，后来被社区发现部分 kernel 利用了评测程序的漏洞）。常见手法：

| 手法 | 防御 |
|---|---|
| 直接调用 reference 或库函数算答案 | 规定库使用政策；检查 import；hidden 测试由父进程持有 |
| 缓存上一次的输出（同样的输入重复调用时） | 每次调用换输入值（你的 `X0→X1→X0` 测试就是做这个的） |
| 在 prepare 里提前算出 run 的结果 | prepare 只给权重，不给激活（你已经这么设计了） |
| 对可见测试的 shape/值硬编码 | hidden workload 用不同 shape 和随机 seed |
| 改写输入、不写满输出（输出 buffer 里恰好残留着上次的正确结果） | 检查输入字节没被改；输出 buffer 先填 NaN 再交给候选 |
| 篡改计时（比如在另一个 stream 上异步执行） | 由 harness 计时，并在计时结束前同步所有 stream |

**这些才是 benchmark 需要防的。** bubblewrap namespace、凭据 FD 注入、每次请求一份审批文件，防的是另一类威胁（恶意攻击者），对 capstone 来说投入产出比太低。最低合理配置见 `AGENTS.md` 第 5 节。

---

## 7. 评测指标（参考现有 benchmark）

| 指标 | 含义 | 来源 |
|---|---|---|
| Correct rate / pass@k | 在 k 次独立尝试中至少有一次正确的概率（用无偏估计） | 代码生成领域通用 |
| fast_p | 正确且相对 baseline 加速超过 p 倍的比例（如 fast_1、fast_2） | KernelBench |
| Speedup（几何平均） | 对多个 workload 求 speedup 的几何平均 | 通用；baseline 必须强 |
| **SOL 比例** | 理论下界 / 实测时间，和 baseline 强弱无关 | SOL-ExecBench 的思路；**推荐作为主指标之一** |
| 成本 | token、API 费用、迭代轮数、GPU 时间 | agent 评测必需 |
| 失败分类 | 编译失败 / 运行错误 / 数值错误（再细分到具体特征）/ 超时 / 作弊 | 你的 RQ1 需要它 |

建议的报告方式：每道题、每个 workload 单独列出 correct、SOL 比例、相对强 baseline 的 speedup；聚合时用几何平均和 fast_p，并写清失败样本怎么计入分母（失败算 speedup = 0 还是排除在外，要事先规定）。

---

## 8. Agent 评测方法学

1. **固定预算**：每次尝试限定最多 N 轮迭代、T 分钟 GPU 时间、最多多少 token。不同 agent 用同一套预算。
2. **多次独立运行**：LLM 有随机性，每个（模型, 题目）至少跑 3–5 次，报告均值和区间。只跑一次的结果不可信。
3. **固定、公开 prompt 和工具**：agent 拿到 task.md、ABI、可见测试，以及一个"评测"工具（返回可见 workload 上的 correctness 和 timing）；最终用 hidden workload 评分。
4. **保存完整轨迹**：每轮的代码、反馈、token。失败分析全靠它。
5. **比较维度**：至少 2–3 个模型；scaffold 可以从两类里选：
   - **自写的简单循环**（约 200 行）：prompt → 代码 → 跑可见测试 → 把反馈拼回 prompt → 重复。KernelBench 的 iterative refinement 就是这样，好控制、好复现。
   - **现成的通用 coding agent**（Codex CLI、Claude Code 的 headless 模式、OpenHands、mini-swe-agent 等）：放在容器里，只给它题目目录和评测命令。它更接近"真实 agent"。
   - **专用 kernel agent**：例如 ATReX Kernel Agent（组里学长参与开发）。它原生支持 SOL-ExecBench 格式，接入方案见 `docs/PLAN.md` 第 5 节。
6. **数据污染**：模型可能见过 QServe 的代码。可以用"模型训练截止之后才发表的量化方法"做 held-out 题来缓解，这是一个加分项。另一种办法是**变体题**：改动算法里的某个约定（packing 顺序、group size 等），看 agent 是真读懂了规格，还是在照搬记忆中的常见写法。
7. **格式兼容**：把题目导出为 SOL-ExecBench 格式（T05），现成 agent 就能直接跑；它们的最终提交再用我们更严格的 checker 重新打分。两套 checker 结论不一致的地方，正是这个 benchmark 的价值所在。

---

## 9. 怎样选题

### 9.1 选题标准（每个候选题按 1–3 分打分）

1. **语义能精确定义**：能写出 exact 或可信的 oracle。
2. **有性能空间**：naive 实现离 SOL 很远，而且存在已知的优化手段。
3. **有该特征特有的错误模式**：能设计出 targeted fixture，让"差不多对"的实现失败。
4. **有开源参考实现**可以交叉验证。
5. **H100 上可行**：不依赖 Blackwell 才有的 FP4 tensor core，或者明确要求软件模拟。
6. **和已有题目在特征轴上不重复**（见下面的覆盖矩阵）。
7. **不能被一个库调用直接解决**，或者明确规定库的使用政策。

### 9.2 覆盖矩阵：题目要分散在这些轴上

- consumer（消费量化数据） vs producer（生成量化数据：量化 + pack）
- memory-bound（decode，M 小） vs compute-bound（prefill，M 大）
- stateless vs stateful（KV cache append）
- 规则的 metadata（连续分组） vs 不规则的 metadata（置换、查表、outlier）
- 整数格式 vs 浮点微缩放格式（MX/NVFP4/FP8 block）

### 9.3 候选题池（来自不同论文的特征）

| 特征族 | 来源 | 题目示例 | 特有的错误模式 |
|---|---|---|---|
| 分组整数 W4 消费 | QServe | **C1/C2（已有）** | group 索引、zero、nibble 顺序、A8 舍入 |
| 置换分组（act-order） | GPTQ act-order | W4A16 GEMM，k 的 group 由 `g_idx` 置换决定 | 默认假设 group 连续 |
| 查表 / 非均匀码 + 双重量化 | QLoRA NF4 | NF4 解码，scale 本身也被量化 | 漏掉嵌套 scale、查表错误 |
| 微缩放 FP4 | OCP MX 规范 / NVFP4 | MXFP4（E2M1 + E8M0 block scale）的量化和/或消费，在 H100 上模拟 | E2M1 编码、block 边界、scale 舍入 |
| Block-wise FP8 | DeepSeek-V3 | 激活 1×128、权重 128×128 block scale 的 FP8 GEMM（H100 原生支持 FP8） | block scale 对齐、累加精度 |
| 在线旋转 + 量化 | QuaRot / SpinQuant | 激活 Hadamard 变换（FWHT）后做 per-token 量化，producer | 变换尺寸/归一化、融合顺序 |
| Outlier 分解 | LLM.int8()、Atom | 动态挑出 outlier 列走 FP16，其余走 INT8 | 动态选列、两路合并 |
| 三值权重 | BitNet b1.58 | 2-bit pack 的 {−1,0,1} GEMV（只需加减） | 编码约定 |
| 量化 KV cache | KIVI、QServe KV4 | 量化 KV 的 decode attention + append（stateful，即你的 C5） | per-channel/per-token 轴、跨调用状态 |

### 9.4 做到什么程度合适

- **保底**（扎实的 capstone）：来自 2 篇论文的 4–6 道题，每道都有合同、oracle、targeted fixture、SOL 下界和强 baseline；2 个模型 × 每题 3 次运行；失败分类；一个回答 RQ3 的对照实验（见下）。
- **目标**：来自 3–4 篇论文的 8–12 道题，覆盖上面大部分轴；3–4 个模型或 scaffold；接入能耗（组员负责）；Pareto 分析。
- **加分**：用训练截止之后才发表的方法做 held-out 题；兼容 KernelBench 格式并开源；整理成 workshop 论文。

### 9.5 RQ3（"按特征组织题目有什么额外价值"）可以用的低成本实验

1. **Checker 敏感度**：把 agent 产生的所有候选同时用两套 checker 判定：(a) KernelBench 风格的随机输入加 `allclose`；(b) 你的合同 checker 加 targeted fixture。统计 (a) 判通过、(b) 判失败的比例，再按特征分类。这可以直接说明"普通评测会漏掉什么"。
2. **分解诊断**：C1 和 C2 对照，能区分失败出在"量化"还是"W4 消费"上。把这种设计推广到其他特征族（只做 producer / 只做 consumer / 两者都做）。
3. **生命周期取舍**：agent 倾向于选预展开还是在线解码？在不同 M 下谁更快？这正是 setup/memory 记录要回答的问题。

---

## 10. 推荐阅读（按优先级）

1. KernelBench 论文（Ouyang et al., 2025）：题目格式、fast_p、iterative refinement。
2. Triton 官方教程中的 matmul 一节：理解 tiling、`num_stages`、`num_warps`。
3. Marlin（W4A16 kernel，IST Austria）的论文或 README：看真正的量化 kernel 怎样逼近 SOL。
4. QServe 论文 §5（系统部分）：W4A8 的解码开销问题以及它的解法。
5. SOL-ExecBench 介绍：SOL 指标的思路。
6. NVIDIA 关于 roofline 和 Nsight Compute 的入门文档。
