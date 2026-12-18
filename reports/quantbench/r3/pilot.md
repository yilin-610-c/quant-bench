# 两题小规模 Agent Pilot（待审阅）

> 历史实验记录。见[实验索引](../../../experiments/exploratory/README.md)。原始轨迹和运行日志留在本地，文中的版本与当轮测量对应。

目的是检查 Agent 能否只凭题包理解打包输入、尺度及多输出，并完成可评测的提交。每题一次独立启动，最多两次提交，建议沿用仓库已有 deepseek-flash thinking 配置。每题 20 分钟，两题 API 合计 2 美元、H100 合计 30 分钟。模型、价格与预算在启动前由操作者确认；费用按实际响应记录。配置与流程可先无 API 演练。[配置](../../../configs/pilots/qserve_first_pair.json) · [评测入口](../../../validation/qserve/pilot.py)

题包文件、反馈边界和待决定的依赖规则见[题包交付清单](pilot-boundary.md)。

1. 在空目录分别运行 Builder。每次新会话仅给对应的生成题包，提示“按 problem.md 实现 GPU 单入口 run，提交完整可打包源码”。计时从给出题包开始。保存题包提交、模型配置、提示、完整答复、消耗及手工打包步骤。
2. 用 package-python（Triton 加 --triton）或原生 Solution 清单提交。开发反馈限通过状态、失败阶段和逐输出误差类别。不给私有 seed、权重、Oracle、官方实现和逐元素答案。在两次提交内选最先通过 dev 的版本，再以同一版本执行 private 一次。无通过版本则记录失败。私有评测重抽每条正确性 workload 的输入种子；与公开集共享形状和生成方法。
3. 私有通过后只测配置所列 M 的公开模型形状。先在同卡、同干净提交、同协议下为官方基线运行 performance，再为候选传入其 JSONL。两条路径保存原始记录，汇总按题/提交/输出列出通过率、失败原因、延迟、速度比和资源消耗。样本量只支持定性分析。开发失败、资源争用或达到预算时停止；基础设施失败与候选错误分开记录。

从仓库根目录执行以下命令。--list 只解析配置和 workload；去掉它才会在资源规则允许的空闲 H100 上运行。每次 --out 使用新文件。人工操作控制提交次数和预算，本配置没有自动 API 调用。

```bash
export PYTHONPATH=src
python validation/qserve/pilot.py qserve_gemm dev --list
python validation/qserve/pilot.py qserve_swiglu private --list
python validation/qserve/pilot.py qserve_swiglu dev --solution "$SOLUTION" --out "$OUT/dev.jsonl"
python validation/qserve/pilot.py qserve_swiglu private --solution "$SOLUTION" --out "$OUT/private.jsonl"
python validation/qserve/pilot.py qserve_swiglu performance --solution "$OFFICIAL" --out "$OUT/base.jsonl"
python validation/qserve/pilot.py qserve_swiglu performance --solution "$SOLUTION" --baseline-records "$OUT/base.jsonl" --out "$OUT/perf.jsonl"
```
