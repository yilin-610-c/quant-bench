# 从哪里读 QuantBench

导师审阅从[中期结果](reports/milestone/README.md)开始。开发三道 QServe 题从 [benchmark](benchmark/README.md) 开始。想看 Agent 如何拿题、提交、获得反馈与选版，直接看 [Agent 入口](src/qkbench/agent/qserve/README.md)。

## 当前系统

| 想回答的问题 | 代码入口 | 需要看什么 |
|---|---|---|
| 三道题要求做什么？ | [T1 GEMM](benchmark/qserve_gemm/) · [T2 SwiGLU](benchmark/qserve_swiglu/) · [T3 KV4](benchmark/qserve_kv4/) | 每题的 `definition.json` 定义接口与参考计算，`problem_body.md` 说明计算要求，`workload.jsonl` 列出基础用例，`policy.json` 给出验收规则 |
| Agent 能看到什么？ | [读规格](src/qkbench/bench/catalog.py) → [导出题包](src/qkbench/bench/builder.py) → [组织公开材料](src/qkbench/agent/qserve/study.py) | `public_bundle` 添加任务提示和场景说明。公开参考实现用来说明题意与运行样例 |
| 评测输入如何产生？ | [采集](src/qkbench/bench/collect.py) → [构建工作负载](src/qkbench/bench/workloads.py) → [冻结与选取](src/qkbench/bench/suite.py) | 同一组模型数据可以为不同任务准备输入。各题独立评测，候选的输出不会成为另一题的测试数据 |
| 谁生成代码、谁选版？ | [会话与反馈](src/qkbench/agent/qserve/experiment.py) · [选版规则](src/qkbench/agent/qserve/study.py) · [模型调用](src/qkbench/agent/model.py) | 先检查两组基线，只用开发集反馈选版，锁定后再测留出集 |
| Agent 实际写了什么？ | [48 份提交与复核结果](experiments/agents/submissions/README.md) · [可筛选索引](experiments/agents/submissions/index.csv) | 按任务和模型查找原轮次，点击查看实现，区分原选版资格、最终选择和数值复核结果 |
| 谁判断正确、谁计时？ | [评测器](src/qkbench/bench/evaluate.py) · [候选子进程](src/qkbench/bench/worker.py) · [计时器](src/qkbench/harness/timing.py) | 评测器准备输入与独立的预期结果，子进程执行候选。KV4 逐次重置缓存。只有完整通过的提交能参与速度排名 |
| 如何追溯数字？ | [研究专题](experiments/README.md) → [复算程序](experiments/reproduce.py) → [精简表格](reports/milestone/) | 可核对会话选版、场景数和计时表。原始模型、私测输入、大型日志另存 |

### 一道题的判据在哪里？

| 任务 | 独立计算和判据 | 每个数据分组的场景数 |
|---|---|---|
| T1 | [输入与 GEMM 复算](src/qkbench/bench/inputs.py) · [结果比较](src/qkbench/bench/checker.py) | 7 个只查正确性，9 个还计时 |
| T2 | [输入与 SwiGLU 复算](src/qkbench/bench/inputs.py) · [舍入范围](src/qkbench/bench/swiglu.py) · [结果比较](src/qkbench/bench/checker.py) | 3 个只查正确性，9 个还计时 |
| T3 | [单步解码复算](src/qkbench/bench/kv4_oracle.py) · [状态与读回](src/qkbench/bench/kv4.py) · [联合检查](src/qkbench/bench/kv4_joint.py) | 5 个只查正确性，5 个还计时 |

公开 Reference 供 Agent 理解计算。独立 Oracle 在评测端给出预期输出或合法范围。Checker 应用任务规则。速度基线单独用于比较时延，见[基线打包](src/qkbench/bench/solution.py)与 [KV4 适配器](benchmark/solutions/kv4_gpu_v1/)。

## 复现到哪一步？

1. **仅需 Python 3.11**。在仓库根目录运行 `python experiments/reproduce.py`。只看逐会话选版，用 `python experiments/agents/replay.py`。
2. **本地 CPU**。按[安装说明](README.md)安装后运行[三道公开样例](examples/quantbench/README.md)和 `python -m pytest -q`。样例仅使用随题的合成输入。
3. **模型采集与 H100**。按[输入清单](docs/corpus-2.md)准备模型、文章、量化权重、工具链和固定上游提交，按[会话目录](src/qkbench/agent/qserve/README.md)分开存放开发与留出记录。新模型或新随机种子会产生新实验。精确重放历史实验还需要当时的冻结输入、候选、软件版本和原始运行记录，见[复测说明](experiments/performance/README.md)。

## 早期工作放在哪里？

- [validation/qserve](validation/qserve/README.md) 存放独立验证、上游核对及旧脚本兼容入口。[探索索引](experiments/exploratory/README.md) 列出了未进入中期报告的研究。
- [tasks](src/qkbench/tasks/)、[baselines](src/qkbench/baselines/) 和 [agent/runner.py](src/qkbench/agent/runner.py) 属于早期 C1/C2、FP8 等实验。`python -m qkbench.agent` 仍是旧入口。新三题使用 `python -m qkbench.agent.qserve`。
- [harness](src/qkbench/harness/) 中的进程隔离、GPU 状态和计时模块仍由当前评测器复用。旧版 [研究计划](docs/PLAN.md) 与 [研究记录](docs/LOG.md) 保留原时间线。

扩展任务先看[新增任务清单](benchmark/adding-a-task.md)。落地时同步核对任务目录、输入生成、独立计算、判据、基线、场景与测试。当前评测器仍有题目分支，增加一个规格目录并不会自动接入整套流程。
