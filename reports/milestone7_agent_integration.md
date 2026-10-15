# Milestone 7：Meta KernelAgent 集成与 H100 验收准备

日期：2026-10-15。状态：**CPU Mock 工作流已接通；H100 未执行，真实 Agent Pilot NO-GO。**

## A. Executive summary

从 M6 `26227e824486ac1ea157d8527dbdf79330cb2c68` 创建 `milestone-7-agent-integration`。本轮实际运行固定 Meta KernelAgent 的 generation、manager、multiprocessing worker、history/refinement，并通过 M6 trusted evaluator 完成 CPU Mock 轨迹。不是将 M6 fake-agent 循环换名，也不是模型能力实验。

另交付默认关闭的 [GPU adapter/controller](../src/c1c2_prototype/gpu_agent.py)、独立 inputs-only bootstrap 和 [600秒 smoke profile](../configs/h100_agent_smoke_m7.json)。没有初始化 CUDA、运行 GPU、调用模型 API、读取真实 key 或修改现有量化/HPC 环境。下一次 H100 Gate 验收仍需单独授权。

Contract、S1–S5、2-ULP、reference/oracle、既有 fixtures、三个 candidate 数值源码及 M3–M6 报告/证据均不变。M6 Random/Feature-aware 小实验仍为“当前样本没有观察到检测优势”，本轮不新增 fault taxonomy。

## B. 上游执行路径与局部适配

固定 [Meta KernelAgent commit](https://github.com/meta-pytorch/KernelAgent/tree/e0647170da36ef9b059ac0bd3d60103aa4ed378b) `e0647170da36ef9b059ac0bd3d60103aa4ed378b`，按 Apache-2.0 保留运行源码、模板、provider 导入闭包和许可证。没有纳入/运行 UI、KernelBench 或独立性能优化 Agent。原始 blobs、适配 manifest 与 [精确 patch](../third_party/meta_kernelagent/integration.patch) 可重建核对。

实际路径：

`TritonKernelAgent.generate_kernel → _generate_kernel_seeds → WorkerManager.run_verification → worker_process → VerificationWorker.run → _refine_kernel → trusted feedback`

| 保留机制 | 本轮行为 |
|---|---|
| 原 seed generation/provider 抽象 | 使用真实 `_generate_kernel_seeds` 和 `BaseProvider/LLMResponse`；注入显式 Mock |
| 原 manager 和 worker 管理 | 一个真实 multiprocessing worker；原 manager 成功信号、join、结果选择与 cleanup |
| 原逐轮决策/history | 原 `run`、deque、`_log_round` 和 refinement prompt；第三轮首次通过即停止 |
| 原文本提取 | 保留 fenced-code extraction；公开 prompt 指定 Candidate class |
| 替换任务模板 | 原 generation/refinement 模板忽略 problem_description，且强制 kernel_function/融合/Torch 禁令；覆盖两个 Jinja 模板，将完整公开 contract/ABI/policy 真正纳入 prompt |
| 替换 verifier | `_single_verification_pass` 改为可信 broker RPC；不执行自生成测试，不继承上游 Torch compute 禁令 |
| 替换结构检查 | 语法和构建在预约后由 evaluator 分类，允许 syntax failure 进入原 refinement；不要求 kernel_function |
| 严格 provider 行为 | 不加载 dotenv、不读取 ambient API key；覆盖 agent/worker 工厂，未知模型/预算停止/脚本失败不回退 Relay 或内置 mock |

维护的 [coordinator bootstrap](../src/c1c2_prototype/meta_agent_bootstrap.py) 只提供这些注入与 instrumentation，没有重写 manager 或 refinement 循环。两个 vendored 文件的少量 patch 禁用环境自动配置和 fallback。准确称谓是“固定 Meta generation/refinement 工作流＋本任务 evaluator adapter”，不是完全未修改的上游或完整性能搜索框架。

```mermaid
flowchart LR
  A[禁网 coordinator: Meta + Mock + public task] --> M[原 manager / worker / history]
  M -->|有界 JSON 源码| B[Trusted broker: snapshot / identity / budget]
  B -->|W/static 后逐次当前 activation| W[M6 inputs-only CPU namespace]
  W -->|受限数值输出与状态| B
  B --> O[Parent oracle / 2-ULP / 退出检查]
  O -->|身份绑定 sanitized feedback| M
```

Agent 为独立 exec，后续 fork 的 manager 子进程没有继承 trusted parent 的 fixtures/targets/oracle。只挂载公开资料、上游、runtime 与自身 workspace；broker socket 目录不含结果/账本。提交以 JSON text files 传递，parent 重建安全相对路径并使用原 M6 多文件快照；不接受 Agent 提供的 host 路径或 self-reported pass。M6 wire、sanitizer、原子账本与判定未重写。

## C. 实际 Mock trace 与停止路径

| 探索/最终 | 上游动作 | 可信结果 |
|---|---|---|
| 探索1 | 初次 seed：语法错误 | build_error；已预约、已结算 |
| 探索2 | 原 refinement 消费 build_error | 可构建但 incorrect_numerical |
| 探索3 | 原 refinement 消费 numerical feedback/history | 两次当前 activation 的 CPU 输出通过 |
| 最终 | manager 选定第三版，parent 原样复核 | 相同 submission identity，通过 |

每次反馈的 compressed admission 均为 **unknown**；CPU 正确性不自动准入。source、request/feedback hashes、upstream method calls、history 和预算保存在新 ignored artifacts，脱敏身份摘要见 [M7 provenance](../provenance/milestone7.json)。

真实 namespace 负对照包括：provider 抛错不启动 verifier/不产生内置替代 seed；七条已结算的合成预算前置状态拒绝生成；一条未结算的合成中断状态阻塞新请求。另有真实 CPU 子进程预约后 `os._exit(17)` 的回归，重启后原账本仍 reserved、未知用量不补零、继续请求被拒绝。后两类不是七次真实 Agent 搜索，也不声称透明恢复了上游搜索现场。

coordinator 内实际检查隐藏 canary、oracle/reference/baseline、账本和结果路径不可见，环境无 key/token，GPU nodes 不可见，network namespace 中连接失败。候选本身的完整攻击检查复用 M6 真实 namespace suite。Mock runtime 未安装 OpenAI/Anthropic SDK；没有真实 provider 实例或 API 请求。tokens、费用、GPU、energy 继续未测/null。

## D. H100 隔离与执行准备

此前经用户明确允许的一次只读 SSH 检查发现：已有 bwrap/prlimit/unshare/nvidia-smi 和 NVIDIA driver libraries，观察到 cgroup v1，GPU/control/UVM 节点普遍为0666。未建立可用的 cgroup 委派或共享 native 代码执行政策；root-style 路径不可写不能证明所有 controller 均无委派。没有在远端执行 namespace 或 CUDA 探针。这些是只读配置发现，不是 H100 sandbox 验收。

新 GPU namespace builder 绑定一个明确的物理 device node、control/UVM 和审查过的 runtime/library closure。parent 对指定 UUID 查询 minor number；不会选卡或默认挂载全部设备。CUDA_VISIBLE_DEVICES 仅作为映射，不能单独证明其他 GPU 不可访问。共用 UVM/control、native ioctl、host memory/pids/文件配额和 driver attack surface 仍需实际部署审查；未知代码不因这些准备代码就取得共享节点执行资格。

GPU bootstrap 仅接收 W/static，之后逐次 activation，保留同 GPU buffer 更新；parent 重新生成原 oracle target，不挂载可信 NPZ/targets。输出、共享 host 输入和退出由 parent 检查；device-side mutation、release、stage timing 与 compiled artifacts 属于 worker report，不能视为独立安全/资源证据。

默认 CLI 不导入 Torch/CUDA、不 SSH、不查卡、不创建 CUDA context。实际执行参数必须显式包含授权说明、固定 UUID、新 output、同一 budget ledger、reviewed source、private fixture/metadata、device manifest 和匹配当前完整 identity 的前置 receipt。只有已知人工审核 source 可进入此准备路径；没有任意 native GPU sandbox fallback。清理无法确认则账本保持 reserved 并停止。

receipt 是可信操作者的 scoped evidence，不是自填布尔全局 readiness 或自动安全证明。Gate 1 的实际环境验证必须先完成；不能用填写 receipt 绕过未知设备/权限问题。入口和未来命令详见 [使用说明](../docs/meta_agent_integration.md)。H100 Gate 1–4、600秒全流程、实际 CUDA 同 buffer、计时/内存与失败清理均 **NOT VALIDATED**。

## E. 计量和 compressed admission

新 profile 区分 framework initialization、build/load、JIT、fixed-W prepare、first、steady、caller staging 和 search。GPU bootstrap 只能暂时保留 worker 报告的 synchronized stage wall；任意 candidate 的 JIT/prepare 尚不能独立拆开，明确记录缺失。没有据此释放性能反馈。

Event/stream completion 自报不构成资格；未知 GPU flow、allocator transient、完整 device footprint 和无法独立核实的指标均 not_measured/null。冷初始化总成本和预初始化生命周期不能混用；不从 M5 历史数据推导新边界下的公平比较。

compressed track 的 passed_review/failed_review/unknown 与数学正确性分开。完整全局 reconstructed weight（包括 prepare、换 dtype 或拆分命名）禁止；packed 私有布局、tile-local、代数变换和多 kernels 允许。source、compiled bytes、分配/执行证据应分别留存及标注覆盖；本轮没有开发 IR/SASS 自动证明。int8_online/expanded 是不合该 track 的生命周期参考，不登记为合规竞争候选。

## F. 复现、失败与证据

本地可信环境沿用 Python3.11 / NumPy2.3 / Torch2.13；独立 `.venv-m7` 的精确 packages/import paths/venv 配置记录在 run identity，固定依赖见 lock。该 venv 使用现有 Python base 的标准库，不假装独立操作系统或完整 hermetic runtime。没有修改原环境或 HPC 依赖。

本轮保留的新增问题：单元测试在同进程重复安装 instrumentation，旧 closure 指向已恢复的 WORK 路径，修复为每例独立导入闭包；第一次增强 namespace run 因嵌套 prlimit 尝试提高硬 CPU 限额而失败，去除新增重复层；首次并行完整回归的 M6 Torch 对照 numerical/release 通过但进程退出超时，保持失败并在空闲条件串行复跑。后加的 contract-in-prompt 检查另发现上游模板根本忽略 problem_description，原 Mock 虽通过却不足以证明 task 输入正确；覆盖两个任务模板，保留原搜索循环，并重做实际 namespace 验证。没有修改原 timeout、oracle、gate 或历史测试来使之通过。

最终串行完整 CPU pytest：**329 passed**，包含 **17 个实际 namespace cases**（M6 13、M7 4）；122-record diagnostic 为116 pass、6个预期拒绝、全部 controls 符合预期。普通 CI 默认跳过这17项，只证明其余312项，实际 CI 以精确交付 head 为准，不使用 M6 的 CI 代替。116个既有 tracked 文件未变，唯一修改的既有文件为 CI workflow；M6 sealed history 的13,318条 hash 和外部迁移清单4,475条 hash 已核对。新 ignored 证据清单封存11,725个 regular files，symlink 不跟随，delivery audit/后续 CI receipt 单列。最终 CPU package SHA256 为 `2d5bd31bce16190971f7a8073f2030884615a07bec37420755f27fa979f2ec80`，实际 namespace run 的 evaluator identity 与交付 package 一致。命令、退出码、上游/adapter/fixture/source 与反馈 hashes 见 provenance；原始失败轮次不覆盖、不追认。

```bash
M6_REAL_ISOLATION=1 M7_REAL_ISOLATION=1 M7_AGENT_RUNTIME="$PWD/.venv-m7" python -m pytest -q
PYTHONPATH=src python -m c1c2_prototype --device cpu --suite diagnostic
PYTHONPATH=src python -m c1c2_prototype.meta_integration --agent-runtime .venv-m7 --output NEW_RUN
PYTHONPATH=src python -m c1c2_prototype.gpu_agent
python tools/check_repository.py --legacy-root LEGACY_WORKSPACE
```

## G. 两项独立 readiness 结论

| 项目 | 结论 |
|---|---|
| 实际 Meta generation/refinement＋Mock＋M6 CPU evaluator | 已在本地执行；不是模型能力结论 |
| 可信判定、完整提交、反馈和持久预算 | 复用 M6，新增集成/负对照按 CPU 证据验收 |
| H100 Smoke 准备代码/计划 | 可提交 review、申请资源/权限验收；不等于可直接运行未知候选 |
| H100 Smoke 执行 readiness | **BLOCKED/NOT VALIDATED**：远端 namespace、设备/资源政策及 receipt 未验收，需独立授权 |
| 未知 candidate 的 GPU 性能和压缩准入 | NOT VALIDATED / unknown |
| Real API-driven Agent Pilot | **NO-GO**：真实 provider、H100 隔离/计账及未知候选资格尚未通过 |

## H. 下一轮最小范围（本轮未执行）

先 review M7 并确认共享 HPC 的已知/未知 native 执行政策和资源限制。单独授权同一 H100、单卡串行、最多600秒：设备/namespace/hidden-data Gate → 人工审核的 C1/C2 小例 → 独立计时/allocator/stream Gate → 预算与安全异常/资源收尾。每 worker120秒以内，任一失败立即停止，不故意 GPU hang、不 reset 或杀未知进程。

GPU Gates 通过后，才申请一条真实 API exploratory trajectory：启动前明确 provider、实际 model ID/version/endpoint、sampling、上游/adapter、同一公开任务和反馈政策；运行时安全注入 key，不能传入 candidate namespace。仍为7探索＋1原样最终、1800秒 search、600秒 GPU-worker和末120秒预留；失败计账、未知/未结算阻塞。真实 API 执行和 stream/compressed/performance 资格均须先补齐，不能直接解除本轮 Mock-only 拒绝。保存所有失败与反馈，未知 usage/cost 不补零。本轮至 Draft PR/CI 交付即停止。
