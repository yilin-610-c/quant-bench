# QServe 验证与历史复核

三道题的当前 Agent 入口在 [src/qkbench/agent/qserve](../../src/qkbench/agent/qserve/README.md)。本目录的 `experiment.py` 和 `study.py` 兼容旧命令与导入，修改流程请只改当前入口。

- `layers.py`、`numerical.py`、`real_numerical.py` 等核对模型层与数值运算。
- `kv4_*.py`、`kv4_append.cu` 等保留 KV4 精度、缓存、历史候选回放与验收试验。现行规则见[单步联合验收](../../docs/kv4-joint.md)。
- [study_report.py](study_report.py) 读取原始 pilot 记录，按当时基线复算。只用仓库内表格复算请运行 `python experiments/reproduce.py`。

更多历史工作见[探索索引](../../experiments/exploratory/README.md)。[系统目录](../../ARCHITECTURE.md)列出当前组件和仍在使用的共享模块。
