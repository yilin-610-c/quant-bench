# 三道题的公开 CPU 样例

按[仓库安装说明](../../README.md)准备环境，在根目录执行以下命令。每个目录提供合成输入、参考实现、输出形状示例和待填写的提交模板。

```bash
python examples/quantbench/gemm/example.py
python examples/quantbench/swiglu/example.py
python examples/quantbench/kv4/example.py
```

样例用于熟悉接口。评测器另外准备独立的预期结果、实际测试输入和性能基线。修改规格后可以从 [benchmark](../../benchmark/README.md) 的对应任务目录重新导出到空目录。

```bash
out=$(mktemp -d)
for task in gemm swiglu kv4; do
  python -m qkbench.bench build-problem --task "benchmark/qserve_$task" --out "$out/$task"
  python "$out/$task/example.py"
done
```
