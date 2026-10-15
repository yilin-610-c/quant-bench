# Milestone 6：Evaluator 加固与 Agent 集成准备

日期：2026-10-15。状态：**本地 CPU 验收；正式 Agent Pilot NO-GO。未连接 HPC、运行 GPU 或调用模型。**

从干净的 `019f7bf0f7d5f13bb8bbedd85d7de1586048a833` 创建 `milestone-6-agent-readiness`；其 push/PR CPU CI 已核实成功。新 Draft PR 以 `milestone-5-compressed-w4` 为 base，不改变 PR #1/#2，不自动合并。精确交付 head 和该 head 的 CI 在 PR/最终交付信息中记录；下述本地证据另有源码内容 hashes，不能用基线 CI 代替新代码 CI。

## A. 实际交付与结论

新增完整 submission identity、可信 parent 与 inputs-only bubblewrap CPU worker、版本化反馈/预算接口、CPU CLI、脚本化 fake-provider dry-run、变化 activation profile 和小型 Random/Feature-aware 对照。修复 study worker 的输入 mutation/计数不一致；未知候选的 stream 自报不再足以启用 Event 指标。

本轮没有接入或运行真实 Kernel Agent。真实本地 namespace 攻击测试和 CPU 对照证明的是所列环境、输入和观察边界；H100 隔离、GPU 资源计账、未知候选性能资格与实际模型集成均 **NOT VALIDATED**，全局 ready 保持 false。M3–M5 数学/实验记录不被重新解释为 M6 验收。

维护入口为 [agent CLI](../src/c1c2_prototype/agent_cli.py)、[使用说明](../docs/agent_evaluator.md)、[公开 wire types](../pilot/evaluation_api.py)和[本地验收入口](../tools/milestone6_validate.py)。CLI 不包含 SSH、CUDA 或模型执行分支。

## B. Code review 与最小修复

| 审查对象 | 实际发现与处理 | 保留边界 |
|---|---|---|
| study_worker.check | 原版先增加 cases_passed，再检查 mutation；改为共同 verdict 助手先合并 numerical/immutability，再记录并计数 | 未执行的只读检查为 not_checked；系列边界快照不证明每次 timed call |
| worker.py | 主正确性循环原先已在 mutation 后计数；复用同一小助手并保留两种观测 | measurement/release 失败仍可保留早先数值观测，execution 必须无效 |
| runner / study_summary | 旧 runner 在同进程读取含 expected 的 NPZ；summary 的退出/release/资源检查适用于人工受控研究 | 保留原 runner；未知代码使用新路径，不把旧 NPZ 暴露给它 |
| source identity | 旧 external candidate 只归档一个 Python 文件，不能覆盖辅助文件或配置 | 新 submission 按完整目录、入口、依赖和编译配置确定身份；不改写旧记录 |
| backend / measurement | backend=torch 控制 tensor staging、设备同步和 allocator；它不是安全证明。原 Event 门槛依赖自报 event_stream_joined | 默认 Event 不启用；维护的精确内置类走原研究路径，未知 submission 在本轮没有有效 GPU 计量 |
| pilot_tools | 原布尔 receipt 可产生 ready，source-only admission 可释放指标，纯预算 helper 不具备持久性 | 旧 helper 保守降级；v2 只接受同次身份绑定、parent 来源和有证据范围的审核；全局 ready=false |

[verdict.py](../src/c1c2_prototype/verdict.py) 不改变 compare_output；S1–S5、2-ULP、reference/oracle、旧 fixtures、FP64/INT8/Triton candidate 数值源码均保持原 hash。release、timeout、非零退出、额外 IPC 字节或清理不完整单独使执行无效，不能由数值 pass 覆盖。

维护的 allocation/stream probes 也显式传入可信调用参数，保留 joined/unjoined 的区别；这项调用链修订本轮只有 CPU/静态证据，未重跑 GPU 仪器。未知候选不能通过自报同名属性获得这一资格。

本轮开发中保留了三个失败：Torch 正对照测试混用 Tensor/NumPy；C2 新测试漏补第二个手算 target；一次 fake 最终复核在 launcher 正常退出后仍观察到短暂存活的 bubblewrap helper。前两项仅修复新增测试。最后一项增加最多 0.5 秒的退出收尾观察并保留每次读数；存活不消失仍失败，不杀单独 PID。输出 pipe 使用有界观察，不能因后代持有 FD 而无限等待。旧失败记录没有追认或覆盖。

## C. Trusted / untrusted 边界与身份

```mermaid
flowchart LR
  A[未来 Agent：仅导出包与自身 workspace] --> S[提交目录快照与完整 identity]
  S --> P[Trusted parent：fixtures / oracle / expected / ledger]
  P -->|仅 W 与 static spec| U[CPU bubblewrap worker：只读 runtime / public API / submission]
  U -->|prepared 状态| P
  P -->|逐次当前 activation；复用 buffer| U
  U -->|DPS 数值文件与有界状态| P
  P --> V[独立 2-ULP / 输入字节 / 退出判定]
  V --> F[身份绑定的 sanitized feedback]
  F --> A
```

图中 Agent 节点是未来部署角色，本轮只有可信脚本模拟提交与消费反馈。尚未证明真实 Agent 进程自身的部署隔离。

实际 worker 使用现有 bubblewrap 0.9.0：独立 user/mount/PID/network namespace、禁用嵌套 user namespace、drop capabilities、清空环境；只读挂载系统 `/usr`、当前 runtime、公开 api 和 submission，不挂载设备 GPU 节点、完整仓库、结果目录或可信 fixture。当前输入目录可写以便 parent 独立观察 mutation，scratch 在私有 tmpfs。没有退回普通 subprocess 的分支。

可信 parent 在 prepare 前只写 W/static，收到 prepared 后才写本次 activation；不提前传下一次值。可信 fixture NPZ 和 targets 在 parent 侧另存，不进入 namespace。NumPy memmap / Torch from_numpy 复用共享输入地址；parent 固定文件描述符，用有界 pread 检查输入和 Y，避免子进程通过替换路径转向可信文件，或通过 truncate 使 parent mmap SIGBUS。只检查前后字节，不能证明调用期间没有暂改再恢复。

IPC 为有界 length-prefixed JSON 状态，不使用 pickle；数值空间由可信 shape/dtype 决定。拒绝错 token/index、截断、超长/畸形响应和尾随数据；child 自报 pass 或写出的 result.json 没有 authority。日志最多保留 64 KiB，不直接反馈。实际进程返回码、timeout、已观察子进程和输出 pipe 收尾由 parent 记录；release 仅记为 worker_report_only，不能据此证明任意 native 候选真的清理了所有资源。

[submission.py](../src/c1c2_prototype/submission.py) 对排序相对路径和每个内容 hash、module:Class、依赖声明、编译配置生成确定性身份；拒绝 symlink、特殊文件、外部入口和超限目录。复制后只读，执行前后核对。entry module 的实际来源必须在 submission 内。现阶段仅允许现有 NumPy/Torch 版本声明；完整源码闭包与可信 runtime、解释器/包来源、venv 继承、边界工具 hashes、公开接口和 evaluator 共同生成 evaluation identity。

保留的编译产物单独 hash 并关联 attempt/source，只能证明留存了字节；不会把候选提供的 PTX 或 telemetry 当成实际执行证明。CPU boundary 不提供 cgroup 内存/进程数/磁盘配额，也不证明可抵御内核漏洞或所有 native 资源攻击。不能据本地文件隔离测试宣布完整 GPU sandbox 已部署。

## D. 两个固定版本 Agent 的集成评估

以下来自固定源码、Quick Start 和许可证审查，源码仅下载留证，没有安装、导入或启动。Meta 固定 `e0647170da36ef9b059ac0bd3d60103aa4ed378b`；Atrex 固定 `7247206287ef2747342eccb89421fa4606368e2d`。可复核的文件 hashes/缺失路径见脱敏 [upstream 清单](../provenance/upstream_agents_m6.json)。

| 维度 | Meta/PyTorch KernelAgent | Atrex Kernel Agent |
|---|---|---|
| 实际入口/版本 | TritonKernelAgent.generate_kernel → seeds → manager/VerificationWorker；包 0.1.0 | orchestrator/optimize.py 的 episode/campaign；README v0.3，core framework 包 0.1.0，不能混作同一个版本号 |
| API/provider | provider 工厂含 OpenAI、Anthropic、Relay；OpenAI-compatible client 有 base_url seam | 当前 runtime 通过 Claude/Qoder/Codex/Pi CLI adapters 构建命令并归一化会话/usage；未核实与 Meta 等价的直接 SDK generate API |
| 生成/修正 | Triton seed generation、历史 deque、逐轮 refinement、源码/测试/logs；适合首次 API generation/refinement 目标 | plan/implement/evaluator trials、fast/full episodes、profiling 与受控 promotion；功能范围更大 |
| 最小适配点 | manager 的 worker 构造、_validate_kernel_candidate、_single_verification_pass，以及 Candidate 格式的 prompt/extraction | ProblemProvider.load/content、EvaluationInput/LegacyEvaluationAdapter 和 sandbox/evaluator dispatch；需增加本任务 adapter |
| 正确性 authority | 原流程生成/执行测试，不能代替我们的 oracle；需替换成可信 evaluator + sanitized feedback | 有显式 private evaluation content/public projection seam；原 flat evaluator 协议仍须适配，不能原样接入研究 NPZ |
| 接口/策略冲突 | 要求 top-level kernel_function；Torch compute 检测与我们的合法 quantization/多 kernel flow 不等价 | 默认 kernel.py/已有 benchmark layouts、原 acceptance/promotion 与我们的 class 生命周期/准入/2-ULP 不等价 |
| 预算/trace | workers/rounds/timeout 和 history/logs 不是 7+1 / 1800 / 600 三重预算；需要 parent gate，usage 缺失保留未知 | max-iters/token budget、会话 timeout、恢复与 trace/usage 已有机制；episode 可含多次 evaluator，仍需逐请求接管计账 |
| 恢复/环境 | 原 _run_test 是 subprocess，不构成 namespace 安全边界 | 有 mandatory bubblewrap SSH execution 和恢复机制；自动 detached health polling/restart 与我们的授权/停止政策冲突，不能原样启用 |
| 依赖/风险 | Python >=3.10,<3.13；openai/anthropic/jinja2/dotenv/gradio/requests/numpy/omegaconf；Torch/Triton 兼容尚未实际验收 | framework 元数据 Python >=3.10、核心依赖为空，不代表完整 app 无依赖；Quick Start 另要求 shell/Git/Torch、Agent CLI、sandbox，NVIDIA workflow 列 ncu |
| 许可证 | Apache-2.0 | Apache-2.0 |
| 工作量判断 | 优先做少量 worker/executor/格式 hooks，保留 provider、seeds、历史与 refinement；本轮尚未实现上游 adapter | 需贯通 provider/evaluation/sandbox/预算/恢复多个 seam；适合后续完整 campaign 集成，首个 API pilot 改动面更大 |

Meta 的关键源码是 [agent.py](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/triton_kernel_agent/agent.py)、[worker.py](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/triton_kernel_agent/worker.py)、[provider](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/utils/providers/openai_base.py) 和 [依赖](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/pyproject.toml)。_single_verification_pass 当前执行 Torch 使用检查和生成测试；不能只改一个 subprocess 命令，就声称已兼容 Candidate class 或已采用我们的 authority。

Atrex 的 [CLI runtime](https://github.com/alibaba/atrex-kernel-agent/blob/7247206287ef2747342eccb89421fa4606368e2d/orchestrator/agent_runtime/adapter.py)、[ProblemProvider](https://github.com/alibaba/atrex-kernel-agent/blob/7247206287ef2747342eccb89421fa4606368e2d/src/aka/contracts/problem_provider.py)、[EvaluationInput](https://github.com/alibaba/atrex-kernel-agent/blob/7247206287ef2747342eccb89421fa4606368e2d/src/aka/contracts/problem.py)、[legacy evaluation adapter](https://github.com/alibaba/atrex-kernel-agent/blob/7247206287ef2747342eccb89421fa4606368e2d/src/aka/legacy/task/problem/evaluation.py)、[orchestrator](https://github.com/alibaba/atrex-kernel-agent/blob/7247206287ef2747342eccb89421fa4606368e2d/orchestrator/optimize.py) 和 [Quick Start](https://github.com/alibaba/atrex-kernel-agent/blob/7247206287ef2747342eccb89421fa4606368e2d/docs/quickstart.md) 均已对照。其 snapshot/private-reference/assert_private、usage unavailable 和恢复机制值得复用；没有据 README 就认定满足本 pilot 的授权、预算或隔离。根目录 pyproject 和 contracts/evaluation.py 在该 commit 不存在，已转查真实 package/contract 路径，未推测缺失文件内容。

**推荐首次接入 Meta 的直接生成/refinement 路径。** 用外部 parent gate 接管每次评价、保留模型 provider 与修正循环；公开测试只供开发，hidden evaluator 才是最终 authority。修改格式检查、Torch policy 和 executor 的差异须版本化记录；若实际需重写主体搜索流程，应报告为派生 agent，不能继续宣称未修改的原 Agent。本轮仅交付 provider-neutral 类型与 fake 流程，未验证上游安装、API 或 H100/Triton 3.6 兼容性。两套上游的 Apache-2.0 不替本私有研究仓库选择许可证。

## E. 计量政策与变化输入

[独立 M6 profile](../configs/agent_measurement_m6.json) 区分 framework initialization、build/load、JIT、fixed-W prepare、first、steady 和 search。未来同时报告包含所有冷初始化的 total，以及明确预初始化后的生命周期成本；被排除阶段另列。M5 Torch/Triton import 边界不同，几百毫秒 prepare 不全是算法固有 JIT，不能从历史数据自动重算成公平冷启动比较。

未知 candidate 的 event_stream_joined 仅为声明；正式 flow 资格还需独立 stream/profiler 验收。本轮不实现 CUPTI/Nsight。synchronized wall、GPU timeline flow、allocator 统计和完整 footprint 是不同口径。canonical inputs、owned prepared、allocator transient、编译 registers/shared/spills 与未观测 CUDA/library 分配分别记录；不凭 allocator 或自报证明 compressed admission。

新 CPU profile 固定 W，三组变化 activation 加首组重放，更新同一个 buffer。Direct 正对照四次均通过；StaleActivation 只在第一组及重放时通过，两个变化调用被拒绝。C2 quantization 仍属于 run，caller staging 单列。该结果验证 stale detection，不是 GPU cache/latency 证据。

## F. 实际测试、预算与证据

完整 CPU pytest 本轮实际为 **300 passed**，其中 **13 个 opt-in 真实 namespace cases**，没有用旧 269 数字充数。普通 CI 不具备这份本地 namespace 验收证明；默认跳过这 13 项，必须与真实本地执行分列。

真实 namespace 检查覆盖 NumPy/Torch CPU 正对照、C2 量化/逐次交付、隐藏 fixture/oracle/reference/baseline/结果路径与父进程环境不可读、import path/symlink 越界失败、网络不可达、只读 bootstrap、伪造 result 文件无效、正确输出但改输入、数值错误、release 错误、截断/额外/伪造响应、timeout 和含后代进程的清理。日志洪泛超过 64 KiB 时只留有界日志。其余预算并发/耗尽、未知与未结算用量、中断后恢复、receipt 绑定、临时 helper 收尾等包含 CPU 单元/模拟负对照，不是 GPU 故障证据。

预算使用 parent monotonic clock、文件锁、原子替换和 fsync：最多 7 探索＋1 最终；探索 search 最多 1680 秒，总额 1800；GPU-worker 探索最多 480 秒，总额 600，最终预留 120。接受后先预约，再 import/build；未知或未结算阻塞。最终只能复核此前选中的同一 source。CPU wall 与模拟 GPU allowance 分字段；本轮没有实际 GPU 测量，反馈 tokens/费用/energy/GPU 指标均为 not_measured/null。

最终命令、退出码、logs、Junit、可信 fixtures、实际 Y、source snapshot、request/feedback 与预算账本保存在新的 ignored `artifacts/milestone6/`，失败轮次独立保留。最终汇总与 hashes 见 [脱敏证据索引](../provenance/milestone6.json)。

最终 local run 为 validation-04：300 项 pytest、13 个真实 namespace cases、122 条 diagnostic（116 pass / 6 个预期拒绝）与四请求 fake 流程均通过；核对该 run manifest 的 3617 个文件条目。37 个受保护 tracked 文件未变；四份历史 remote manifest 的 4797 条 hash 和外部迁移清单的 4475 条 hash 核对通过。数字是相应清单的条目数，不能解释为所有历史环境已重新验收。当前 CPU package SHA256 为 `70768eb07eee03c8b71ecf9a59e3b589f4f156d4371cec68f381c27177125e2d`。

```bash
python tools/milestone6_validate.py --real-isolation --output NEW_VALIDATION_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.agent_cli dry-run --output NEW_FAKE_RUN_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.agent_cli test-ablation --output NEW_P2_DIRECTORY
python tools/check_repository.py --legacy-root LEGACY_WORKSPACE
```

P2 使用 `(2,3,256)`、seeds 0/1/2；每策略/seed/task 两序列，每序列两次调用，完整执行而不在数值失败时提前减少调用。五种错误与 Direct/Factorized 共 **156 个适用 candidate-sequences、312 次调用**；另 12 个 task/fault 配对为 N/A。Random 与 Feature-aware 对 WrongGroup/MissingZero/SwappedNibbles/StaleActivation 各 12/12、BypassA8 C2 各 6/6 检出；两合法实现均无误拒或执行异常。补充输出等价零值 control 在 CPU 回归中通过，不被当成漏检。该小样本没有显示 Feature-aware 优势，不能推出普遍等效或 GPU 成本结论。实际 CPU wall、每条 check 和 retained outputs 单独保存，fixture/oracle 成本与候选生命周期 wall 不混用。

| 策略 | 适用序列 / 调用 | 候选生命周期合计 CPU wall |
|---|---:|---:|
| Random | 78 / 156 | 0.048954 s |
| Feature-aware | 78 / 156 | 0.055912 s |

这些 wall 含 prepare/run/比较/release 的受控 CPU 路径，是单轮诊断读数；固定执行顺序，没有统计成本优劣结论。全实验另含生成/reference/oracle 成本，原始数值与逐候选率见 [P2 摘要](../provenance/milestone6_p2_summary.json)。

## G. Go / No-Go

| 条目 | 状态 | 范围 |
|---|---|---|
| 合同/数值政策与历史保全 | PASS | protected hashes 与外部历史清单，不改写既有结果 |
| 数值/immutability/verdict 一致性 | PASS | CPU 回归；未测输入检查明确 not_checked |
| 多文件身份/快照/依赖与配置 | PASS | 本地允许的 Python + NumPy/Torch CPU 范围 |
| inputs-only / 防泄漏 / 本地 namespace | PASS | 本机实际测试；非普通 subprocess 模拟 |
| 反馈/预约预算/失败与恢复 | PASS | 本地协议和 fake/CPU 模拟；不是 GPU 计账验收 |
| 真实 Agent 进程隔离和 API 集成 | NOT VALIDATED | 未启动上游框架或模型；model/provider/version 尚待明确 |
| H100 namespace/设备/失败清理与计账 | NOT VALIDATED | 本轮未连接 HPC 或运行 CUDA workload |
| 未知 candidate stream / performance / compressed admission | NOT VALIDATED | 不继承 M5 人工候选证据，需独立审核 |
| 完整 native 资源 sandbox | BLOCKED | 尚无 cgroup/配额及 GPU 部署验收；当前边界不是完整保证 |
| 正式 Agent Pilot | **NO-GO** | ready=false，不能凭布尔 receipt 宣告就绪 |

## H. 后续最小 gated smoke（本轮未执行）

先人工 review 本 PR；明确模型 ID/version、API provider 与上游固定 commit。仅导出公开包给受限 Agent，采用 Meta generation/refinement 的薄 adapter，单 worker，保持 seeds/history/refinement，接管所有评价，禁止旁路 GPU 与上游自生成测试成为最终 authority。

之后单独申请一张合法 H100、累计最多 10 分钟的串行 smoke：先用少量小型 C1/C2 验证 namespace/设备节点、inputs-only 交付与真实 GPU-worker 计账，再用已知正确候选检查错误/退出清理；独立验收辅助 stream 与计时/内存口径，所需工具不存在时停止而不安装。未通过不得运行真实轨迹或发性能反馈。

通过后才考虑两条独立、同 task/反馈条件的轨迹；建议 C2 为主、C1 作 control，两条使用相同 contract/policy 与评测条件，不在此冻结正式 shapes。每条 7 次探索＋1 次原样 source 最终验证、1800 秒 search / 600 秒 GPU-worker，末 120 秒保留。保存每次失败、source/evaluation identity、真实命令、反馈 hash、provider/model/工具版本与已知 usage；最终由同一独立 evaluator 判定，压缩准入另审。未知 token/费用不补零，不运行 energy、leaderboard 或额外 kernel 调优。本轮到此等待 review。
