# 接入一道新量化任务

下一题优先从其他论文选一个能在真实实现中定位的算子或计算子图。接入的验收点是候选可依据公开题包独立实现，评测端能给出逐输出正确性和相对软件基线的延迟。SOL 硬件模型可独立研究，现阶段保留 `sol_score=null`。

## 最小文件与接线

| 步骤 | 写在哪里 | 交付到什么程度 |
|---|---|---|
| 1. 定位真实计算 | `benchmark/<task>/design.md` | 记论文及章节、上游仓库与提交、实际调用位置、张量生产者和消费者。说明源码与权重的许可、模型 shape 来源，以及基线需要的适配。给出进入和离开 `run` 的张量即可划定边界。 |
| 2. 写公开合同与 Reference | 同目录的 `definition.json`、`problem_body.md` | 定义轴与派生轴、dtype、shape、输入输出顺序、物理布局、尺度含义、合法域及必要舍入。用独立、可在 CPU 上执行的数学实现填写 `definition.reference`；其 `run` 参数须与输入名同序，多输出按声明顺序返回。正文提供计算语义、公开 workload 和验收政策。 |
| 3. 准备输入及父进程真值 | 同目录的 `workload.jsonl`，以及 `catalog.py`、`inputs.py` | 每条提供 UUID、轴、输入描述、seed、分布、来源与用途。选一个小的合法合成样例，再选真实模型的代表性性能 shape；分别标记真实权重、合成权重和激活来源。相关的码与尺度联合生成或一起装载。在 `TASKS` 和 `read_task` 登记任务及形状、张量映射规则，在 `Fixtures.make` 里按任务生成有序输入和独立预期输出。父进程用另一条简单计算路径产生真值，可在小样例逐元素核对公开 Reference。 |
| 4. 选正确性政策 | 同目录的 `policy.json`，必要时修改 `checker.py`、`evaluate.py` | 固定政策 ID、版本与参数。可确定的整数结果可用 exact，允许的浮点差异需有该任务的数值依据。列清多输出各自的通过条件。统一政策能覆盖时直接复用；不同输出需要不同区间时，在父进程按输出名传入界限，并同步公开判据。 |
| 5. 接软件基线 | `benchmark/solutions/`、`solution.py`、`evaluate.py` | 优先包装固定版本的上游实现，保留其源码、编译选项与 binding；缺少可用上游时注明替代软件基线的来源及计算边界。普通 Python/Triton 基线可用现有 `package-python`。单独运行 T1、T2 时，若要让 Runner 计算速度比，将选定基线的 Solution 摘要登记到 `evaluate.OFFICIAL`，先生成该基线的性能 JSONL，再用 `--baseline-records` 配对。 |
| 6. 生成与验收 | `builder.py`、`tests/test_quantbench.py`、`examples/quantbench/<task>/` | 通过 `build-problem` 从源文件导出题面、Reference、样例输入、政策、workload 和提交模板。审阅实际题包并运行其中的样例。私有 seed、预期输出、基线与既有候选留在评测端。若政策需要新的公开辅助函数，显式加入导出。 |

**当前代码中须留意的入口。** `read_task` 有任务分支，`Case.projection` 和 safetensors 映射目前是 QServe 专用的；`Fixtures.make` 预读 M 轴，处理完 SiLU 后进入 GEMM 路径。新输入布局或轴名应在这些位置显式接入。Builder 以首条 `projection is None` 的 workload 生成公开样例，应将小样例放在相应位置。`package-baseline --task` 支持 `gemm`、`swiglu` 和 `kv4`，其中 KV4 默认使用 `gpu-v1`。普通 Solution 的装载、预填写回检查、默认流计时和 JSONL 记录均可复用。[目录与形状校验](../src/qkbench/bench/catalog.py) · [输入与真值](../src/qkbench/bench/inputs.py) · [题包生成](../src/qkbench/bench/builder.py) · [CLI](../src/qkbench/bench/__main__.py) · [基线配对](../src/qkbench/bench/evaluate.py)

## 最小验证

- **CPU。** 用 `build-problem --task benchmark/<task> --out <空目录>` 生成题包，运行其中的 `example.py`。在小形状、一个有代表性的合法输入上核对 Reference 与父进程真值。用一个独立正确提交和一个该任务常见的错误输出验证 Checker 的接受和拒绝；多输出可只扰动其中一项，检查记录能指出失败项。
- **GPU。** 按项目规则选空闲 H100，在同一干净提交、相同政策和 workload 上先验证软件基线与独立候选，再测代表性性能用例。查看实际生成的 JSONL 中的设备与软件版本、候选摘要、逐输出检查和冷、热延迟。若仍有计算分歧，先将该形状记为待验证并定位原因。运行命令可沿用现有两题的示例。[运行示例](README.md) · [GPU 资源规则](../docs/hpc.md)

满足上述条件即可把题包交给研究者审阅。覆盖声明限于实际验证的 shape 与数据来源；后续专项研究围绕具体分歧展开。

在 `corpus-2` 中接入新题，请更新[场景选择及校验](../src/qkbench/bench/suite.py)和[代码提交与汇总](../src/qkbench/agent/qserve/study.py)。每个场景需要明确输入配置和必须保留的输出检查证据。当前套件的速度比使用单独生成的两组基线，见[运行说明](../src/qkbench/agent/qserve/README.md)。
