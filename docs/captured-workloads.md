# 从配对的模型激活重放 QServe 两题

本文保留早期两题的回放入口。新数据、KV4 和 H100 试测使用[统一输入目录](workloads.md)。

只在 `evaluate` 主动选择。默认的公开用例、私测及性能协议均保持不变。固定输入只用于诊断，不提供随机新种子、计时或私测成绩。

```bash
python -m qkbench.bench evaluate --task benchmark/qserve_swiglu --solution "$SOLUTION" \
  --captures "$DATA/captures.jsonl" --split dev --out "$OUT/swiglu.jsonl"
python -m qkbench.bench evaluate --task benchmark/qserve_gemm --solution "$GEMM" \
  --captures "$DATA/captures.jsonl" --split dev --hybrid-down --out "$OUT/down.jsonl"
```

1. **来源。** 先按文章划分 dev 和 holdout。同一次模型前向保存配对的 Gate、Up，核对它们能重构该层下投影的输入。各模型分别分词和计算。不通过裁剪或补零满足另一模型的接口。
2. **导出。** 对每个请求、层和阶段写一条 JSON 记录。字段由 `src/qkbench/bench/captured.py` 的 Source 定义。同目录下 `<source_id>.safetensors` 只存输入 X，按列拼接 FP16 Gate 和 Up，形状为位置数乘两倍宽度。sha256 使用 X 的连续原始字节。文件不存参考答案。采集端负责保证来源真实。
3. **执行。** 一条预填充记录一次调用。按文章既有后续 token 解码时，每个位置各一次单行调用。评测端读取定义、核对摘要、计算预期值，原有子进程只通过输入接口接收题目张量，仍检查两种输出预填值。该机制本身不提供文件系统隔离。
4. **复用。** SwiGLU 使用所有兼容记录。只有显式开启混合模式的 GEMM 才取本地 Llama-3-8B 第 0 层宽 14336 的记录。由可信计算产生 INT8 码及行尺度，再使用哈希核对过的 G128 下投影权重。两题分别评分。
5. **解释。** 模型样本保留层位、阶段和输入关系。合成样本可补足尺寸、取值和有效边界。模型采集不自动代表部署频率，零码率衡量输出中零的比例，不能单独证明检错效果。

本轮两份模型来自相同的 8 篇文章。两种模型共有 240 次 SwiGLU 调用，其中有 40 次可派生混合 GEMM 样本。分组不代表从未接触过的数据。原始清单、输入与日志保存在仓库外。
