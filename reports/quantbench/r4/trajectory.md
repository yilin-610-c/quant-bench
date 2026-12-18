# R4 提交轨迹与归档索引

> 历史实验记录。见[实验索引](../../../experiments/exploratory/README.md)。原始轨迹和运行日志留在本地，文中的版本与当轮测量对应。

每题有一个独立会话。核对四份 `messages` 后，两题的首轮输入均与 `d377eb2` 公开题包逐文件一致；第二轮追加的两条消息分别等于本题首轮答复和 `feedback.txt`。四份 Solution 中的源码均可在各自公开答复中逐字找到。下文的目标只取自公开答复，耗时只取自评测记录。GEMM 首轮消息（本地归档 `gemm/s1-messages.json.gz`） · GEMM 第二轮消息（本地归档 `gemm/s2-messages.json.gz`） · SiLU 首轮消息（本地归档 `swiglu/s1-messages.json.gz`） · SiLU 第二轮消息（本地归档 `swiglu/s2-messages.json.gz`）

## Task 1 · W4A8 G128 GEMM

1. **首次提交。** Agent 交付了代码。源码中，一个 Triton kernel 按物理索引提取 U4、恢复 INT8 权重，随即用 `tl.dot` 做整数点积并施加行尺度和通道尺度，直接写入 Y。公开答复（本地归档 `gemm/s1-reply.txt`） · 打包源码（本地归档 `gemm/s1-solution.json`）
2. **实际反馈。** 7/7 条开发正确性与 6/6 条公开性能用例均通过。反馈逐条给出 UUID、shape、状态，以及性能用例的冷、热中位延迟。例如 down_proj 的 M=256 为 236.912 / 225.120 µs。末句邀请再次提交完整实现。GPU 预检的作废记录只留在操作者端。反馈全文（本地归档 `gemm/feedback.txt`）
3. **第二轮目标与改动。** Agent 在公开答复中说实现含权重解码和 INT8 GEMM 两个自定义 kernel，未说明希望改善哪一项开销。源码显示每次 `run` 会用 `torch.empty` 分配一张 K×N 的 INT8 矩阵，解码 kernel 写入，GEMM kernel 再读出。研究者观察到三个投影的峰值工作区各增加 16、24、56 MiB，且六条冷缓存用例全部变慢；记录无法分摊各项开销。公开答复（本地归档 `gemm/s2-reply.txt`） · 打包源码（本地归档 `gemm/s2-solution.json`） · 逐条测量（本地归档 `performance.jsonl.gz`）

## Task 2 · SiLU + Mul + Dynamic A8

1. **首次提交。** Agent 自述采用逐行融合的 Triton kernel。源码在实测宽度每行启动一个 program，保留两次 FP16 舍入，行内归约后写 codes 和 scales；跨调用仅缓存由宽度决定的形状计划。公开答复（本地归档 `swiglu/s1-reply.txt`） · 打包源码（本地归档 `swiglu/s1-solution.json`）
2. **实际反馈。** 3/3 条开发正确性与 4/4 条公开性能用例均通过。以 (M,I)=(256,14336) 为例，冷、热中位延迟为 33.760 / 30.032 µs。模型看到逐条结果和再次提交的邀请，反馈里没有基线延迟或优化建议。反馈全文（本地归档 `swiglu/feedback.txt`）
3. **第二轮目标与改动。** Agent 明确说要保持单次 kernel launch，并将每次调用的 CPU 工作压低，以减小固定启动开销的影响。第一版在实测形状也只启动一次。第二版通过 PyTorch `load_inline` 构建 CUDA C++ 扩展，以一个 1024 线程块处理一行，将 FP16 中间值放入共享内存，再归约、量化和写回。源码保留 Triton 回退。开发、性能和私有 Worker 都观察到原生扩展已加载。整次调用延迟下降；CPU 调度对降幅的贡献未经单独测量。公开答复（本地归档 `swiglu/s2-reply.txt`） · 打包源码（本地归档 `swiglu/s2-solution.json`） · 性能阶段后端观察（本地归档 `swiglu/s2-performance.backend`）

## 正确性、性能与选择

表中延迟为公开性能 workload 中位延迟的等权几何平均，单位 µs。两题均先在全部公开必需项通过的提交中选冷 L2 延迟最低者，再由选定源码参加一次有效私有评价。私有阶段计正确性。GEMM 选择记录（本地归档 `gemm/selection.json`） · SiLU 选择记录（本地归档 `swiglu/selection.json`） · [逐形状、逐缓存 CSV](timing.csv)

| 提交 | 开发正确性 | 公开性能含校验 | 冷 L2 | 热缓存 | 私有正确性 | 入选者相对官方速度比（冷 / 热） |
|---|---:|---:|---:|---:|---:|---|
| GEMM 1 | 7/7 | 6/6 | 113.27 | 99.72 | 28/28 | 0.360× / 0.353× |
| GEMM 2 | 7/7 | 6/6 | 142.27 | 136.94 | 未入选 | — |
| SiLU 1 | 3/3 | 4/4 | 33.82 | 31.67 | 未入选 | — |
| SiLU 2 | 3/3 | 4/4 | 17.39 | 14.64 | 3/3 | 1.285× / 1.198× |

对每个 workload、每种缓存分别预热 10 次，再取 100 个默认流 CUDA event 样本的中位数。冷 L2 在区间外驱逐缓存，热缓存复用驻留输入。整题速度比对同形状、同缓存的「官方中位数 / 候选中位数」取等权几何平均。热缓存成绩单列，选取候选时只看冷 L2。SOL Score 为 `null`。测量样本与环境（本地归档 `performance.jsonl.gz`）

## 冻结快照与适用范围

| Git 版本 | 可定位的材料 |
|---|---|
| `d377eb2` | `examples/quantbench/{gemm,swiglu}/` 为实际题包，含 Definition、Reference、公开 workload 和 policy。GEMM 用 `sol-close-g128-prototype` v1；SiLU 用 `swiglu-per-output-pilot` v1，逐元素检查两组输出区间。[GEMM 政策](../../../examples/quantbench/gemm/policy.json) · [SiLU 区间](../../../examples/quantbench/swiglu/rounding.py) |
| `a9f1970` | 实际运行的生成器、评测端、提示及 Pilot 配置。两题均用 deepseek-flash、thinking enabled、temperature 0、max_tokens 65536。官方基线来自 OmniServe `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`。[模型配置](../../../configs/agents/deepseek_flash_thinking.json) · [Pilot 配置](../../../configs/pilots/qserve_first_pair.json) |
| `bb1a72c` | 消息、答复、候选源码与摘要、选择记录及评测归档。测量使用同一卡 H100 80GB HBM3 SM90、驱动 595.58.03、CUDA 12.8、Python 3.10.16、PyTorch 2.8.0+cu128、Triton 3.4.0。实际模型响应元数据（本地归档 `generation.json`） · 私有逐项结果（本地归档 `private.jsonl.gz`） |

**覆盖范围。** 公开题包列出 GEMM 40 条、SiLU 9 条。GEMM 开发集取 7 条合成正确性用例；性能集取三个真实投影各 M=1、256。私有 28 条覆盖相同 7 条合成规格及三个投影各 M=1、31、32、33、127、128、129。SiLU 开发与私有的 (M,I) 均为 (2,16)、(3,64)、(7,14336)；性能取 M=1、256 与 I=11008、14336 的四种组合。私有阶段重新抽输入种子，形状和分布共享，实权重沿用同一层。SiLU 合同接受正整数 M、I 及满足有限性、非零行峰值和非零尺度条件的输入。实测最大 I=14336；第二版 Triton 回退的块宽上限为 32768，更宽行的尾部未被该分支覆盖。[完整形状与抽样口径](protocol.md) · [SiLU 公开合同](../../../examples/quantbench/swiglu/problem.md)

**运行记录的局限。** 四份清单均声明 Triton，SiLU 第二版在实测中使用内嵌 CUDA C++。三次 GPU 忙碌均发生在候选构建前，等待空闲后原样重试，耗时计入预算。生成时模型只能读取消息；执行时依靠源码审阅、清理环境、子进程和超时，Worker 仍继承 HPC 账号的文件权限。阶段墙钟包含编译等工作，原生编译及 Triton JIT 各自时长未知。今后的记录可单列实际后端与观测依据，将资源预检拒绝和编译失败分开标记。阶段用时（本地归档 `gpu.jsonl`） · [R4 实验报告](results.md)
