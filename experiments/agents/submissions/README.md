# Agent 提交源码与 Checker 复核

点任务名打开逐份结果，再点轮次查看代码。[48 份提交的 CSV 索引](index.csv) · [三题正确性审查](../../../reports/checker-audit.md) · [会话与选版流程](../README.md)

| 任务 | 源码 | 复核通过 | 复核拒绝 | 编译失败 | 执行失败 |
|---|---:|---:|---:|---:|---:|
| [T1 · W4A8 GEMM](gemm/README.md) | 15 | 12 | 2 | 1 | 0 |
| [T2 · SwiGLU 动态量化](swiglu/README.md) | 15 | 14 | 0 | 0 | 1 |
| [T3 · KV4 单步解码](kv4/README.md) | 18 | 13 | 1 | 2 | 2 |
| **合计** | **48** | **39** | **3** | **3** | **3** |

## 两组值得对照的实现

- **检查过严会怎样？** [T2 的 Luna 第一次提交](swiglu/gpt-6-luna-s1/solution.py)有一个位置给出 63，参考计算给出 64。[独立复算](../../../reports/milestone/rounding.csv)支持该处两种结果。14 份可比较的 T2 实现都满足舍入要求，逐值相等会拒绝全部 14 份。
- **只查缓存会漏掉什么？** T3 同一会话的 [S2](kv4/deepseek-flash-r1-s2/solution.cu#L214-L215) 写对了缓存，却把注意力分母累加了 32 次。[S3](kv4/deepseek-flash-r1-s3/solution.cu#L148-L155) 只采用一个线程的结果，输出和缓存均通过复核。[逐次结果](../../../reports/milestone/kv4-checks.csv)

## 这些记录来自哪里？

18 个独立会话共 54 次开发尝试。DeepSeek Flash 每题三个会话、每次最多四轮，共留下 30 份源码。GPT-6 Luna、GPT-6.1 Terra、GPT-6.2 Sol 每题各一个会话、每次最多两轮，各留下 6 份。四次达到输出上限、一次无回答、一次打包失败，没有可评测的源码包，故保留原轮次的空缺。[尝试表](../../../reports/milestone/attempts.csv)中另有 7 条早期重放，不计入此处。

模型名核对自调用记录。每份文件保留当时实际送评的 `solution.py` 或 `solution.cu`，包括失败版本。只收录源码和选取的评测字段。原始对话、完整日志与私测输入留在仓库外。

## 怎样复用这些记录？

1. 在 [index.csv](index.csv) 按 `task` 和 `review` 筛选。`source` 相对于本目录。用 `session`、`stage` 关联[尝试表](../../../reports/milestone/attempts.csv)，用 `session` 关联[选版表](../../../reports/milestone/selection.csv)。相同会话的多轮提交可能来自同一份代码的修改。
2. `original_eligible` 是原评测的选版资格，`original_selected` 是最终是否选中。T3 原资格只表示可做诊断计时。`exact` 表示所有开发场景都完全相等。`review` 对应审查时的 `recommended`，表示该批场景上的复核结论。`not_evaluated` 表示没有可比较的输出，原因见 `category` 和 `reason`。`scenario_records` 统计记录条数，包括失败记录。
3. 研究新判据时，先把同一会话的提交放在同一组，单独保留未参与调试的实现。历史结论可用于对照。新规则需要独立验证，特别是可接受的舍入差异。复测时按 `definition` 和 `entry_point` 对应题目与入口，沿用[评测器](../../../benchmark/README.md)的独立进程和输出缓冲区。部分 Python 提交会编译 CUDA 扩展。
4. `dev_cold_us` 来自原开发记录 `us`，单位为微秒，空白表示无汇总时延。评测版本 `f0e298a`，NVIDIA H100 80GB HBM3，CUDA 12.8，PyTorch 2.8.0+cu128，Triton 3.4.0。按 [corpus-2](../../../docs/corpus-2.md) 开发集计时场景，取[冷缓存时延](../../performance/README.md)中位数的几何平均。T3 使用原诊断流程。[中期性能表](../../../reports/milestone/README.md)另有选版、排除和复测规则。
