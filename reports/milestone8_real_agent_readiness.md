# Milestone 8：Real API 接入、C2 适配与 H100 最终准备

日期：2026-10-15。状态：**C2／独立 API gateway 已通过所列 CPU/假 HTTP 测试；真实 API、H100 和完整 Pilot 未执行。**

从 M7 `cd0ae62c5d418be48d388a095024e9983a851a13` 的干净状态创建 `milestone-8-real-agent-readiness`，交付为以 M7 为 base 的 stacked Draft PR，不修改或合并 PR #1–#4。数学 contract、S1–S5、2-ULP、reference/oracle、既有 fixtures、三个受控 kernel 和历史报告/原始证据均不变。

## A. 实际完成与证据层级

本轮新增 C2 Meta 任务适配、独立的 API gateway、真实 SDK 的假 HTTP transport 验收、单次真实 API smoke 的默认关闭入口，以及 [版本化 Pilot 配置](../configs/real_pilot_m8.json)。没有安装大型 Agent 平台或改写原搜索循环。

真实 CPU 验证包括原回归、C1/C2 namespace 流程、合成凭据 FD 隔离、错误/超时/回显、预算和退出检查。SDK 和固定 Meta Provider 确实执行；HTTP 响应、模型内容与 token usage 为合成数据。没有读取真实 key、发起付费模型请求、连接 HPC 或运行 CUDA/GPU workload。公网文档/依赖下载和 GitHub 操作不是模型 API 实验。

既有量化环境、`.venv-m7` 和 HPC 环境未修改。只新建 `.venv-m8`，固定 SDK2.53.0、HTTPX0.28.1 及 [依赖锁](../configs/api_gateway_m8_requirements.lock)。Gateway namespace 的实际包身份独立于可信 CPU evaluator 记录。

## B. Meta C2 Integration

固定上游仍为 `e0647170da36ef9b059ac0bd3d60103aa4ed378b`。实际调用仍是 `generate_kernel → _generate_kernel_seeds → WorkerManager.run_verification → worker_process → VerificationWorker.run → _refine_kernel`，保留原单 worker、history/deque、日志和首次成功停止。没有启用 profiler-driven optimization Agent。

两个公开任务模板使用完整原 contract、ABI、packing、G=128、rounding/zero-row、2-ULP exploratory policy 和 compressed policy；不强制单 launch、kernel_function、融合或禁用合法 Torch/Triton。C2 明确是 primary，C1 可单独作为 control。可见 [C2 手算测试](../pilot/visible_c2_m8.py) 经真实公共 Weight ABI 执行：`X=[127,.75,…]` 的 A8 目标1，直接 FP16 linear 得.75，后者被拒绝。

隐藏 C2 序列独立构造，使用原合法 representation 规则和完整独立 scalar oracle；变化 activation 后重放首组，同 context/同 buffer 复用。它不是公开手算 case，不把其 inputs/targets 送入 prompt。临时 diagnostic shape/seed 不是正式 workload 冻结。

两条本地实际轨迹分别使用直接 Mock 和独立 SDK gateway 的假 HTTP：语法错误 → build_error → 能构建的直接浮点 X 消费 → incorrect_numerical → 真正 runtime A8 的正确 CPU source → 原样最终复核。每条有三次 generation/refinement provider 请求、四次评价；正确和最终记录分别覆盖三个当前 activation。实际 prompt、source、feedback、父级请求 identity、预算和最终同源关系留存，admission 始终 **unknown**。不能将其计为真实模型成绩或压缩性能合格成绩。

## C. Real API Provider 与凭据边界

```mermaid
flowchart LR
  A[禁网 Meta coordinator] -->|模型请求| P[Trusted public-prompt broker]
  P -->|仅完整公开 task、自身源码、sanitized feedback| G[独立可信 API namespace]
  G --> S[固定 Meta Provider + SDK]
  S --> F[本轮仅内存假 HTTP；未来单独授权 endpoint]
  A -->|提交快照| E[Trusted evaluator / 隐藏 oracle]
  E --> W[禁网 inputs-only candidate]
  E -->|sanitized feedback| A
```

Gateway 复用上游 `OpenAICompatibleProvider.get_response/_build_api_params`，覆写显式 client 注入、token cap 和 sampling；没有另写 LLM 客户端框架。当前支持 HTTPS `/v1/chat/completions` 的兼容接口，不默认选择 OpenAI 服务或任何付费模型，也未声称支持全部 provider。

coordinator 不能设置 URL、headers 或任意附加消息。可信 parent 使用同一公开模板、已接收 source 和自己的 sanitized feedback 重建原 history，逐字核对实际模型请求；隐藏 fixtures、oracle、原始 evaluator logs、HPC 信息和账本不参与构造。实际假 HTTP 轨迹验证该检查与原上游 prompt 一致。

真实模式只允许独立 gateway 联网。显式 HTTPS origin/path 锁定，`trust_env=False`，不跟随重定向，SDK `max_retries=0`，配置 request timeout；SDK 的相关配置由 [官方 Python 文档](https://developers.openai.com/api/reference/python) 支持，并已针对固定安装版本测试。上游自动 dotenv/provider fallback 仍禁用。默认 [API CLI](../src/c1c2_prototype/api_gateway.py) 不读配置、key、FD 或环境，不启动进程/SDK/网络。

真实凭据只能由另行批准的 FD 注入。可信 API 启动器只转交 FD、不读取 bytes，成功启动后关闭父侧 FD；bubblewrap 将内容置于仅 gateway namespace 可见的私有只读 `/credential`。coordinator/candidate 不继承 FD/挂载，gateway 不挂载研究目录、fixtures、Agent workspace 或结果目录。可信启动器是凭据信任链的一部分，不声称抵抗已被攻破的可信 parent。

Gateway 禁用上游 response logging；HTTP错误只返回固定分类，不回传 body、SDK异常自由文本或 traceback。literal/base64/hex/URL形式的 credential 出现在请求/响应时拒绝。实际 namespace 测试只使用合成 credential，检查返回、私有 logs、状态文件均无该 canary。这是所列覆盖，不是任意编码信息流的形式证明；未来 endpoint 和可信 gateway 仍须 review。

单次 smoke 需用户明确批准 provider/model/version、endpoint、最大 token、timeout、费用上限及注入方式。approval 绑定源码/SDK lock/公开 smoke 文本/config 和唯一 ledger，并有 UTC 到期时间。正值费用 bound 需 provider spending guard 或经人工审查的最坏情形报价证据，涵盖输入、输出及可能 reasoning 成本；没有可信上界则拒绝。它是费用准入依据，不能替代 provider 级硬消费限制或实际账单。

模型请求在启动/import之前预约；失败或未知用量保持 reserved，不能换 output/ledger 重用授权。请求计数表示 transport dispatch attempts，不等于收费模型完成数；Mock 的真实网络请求为0。记录配置 model/version、返回 model/fingerprint、usage来源；返回版本不明就保留未知，实际 cost 未获可信账单始终 not_measured/null。API失败绝不自动换模型或回退Mock。具体命令与授权字段见 [API 使用说明](../docs/real_api_m8.md)。

## D. H100 Execution Readiness 与代码审查

本轮只审查 M7 留存的只读环境证据，没有新 SSH。已知存在 bwrap/prlimit、driver libraries、cgroup v1 和广泛可读写的 NVIDIA nodes；尚未实际验收 namespace、可用的 controller 委派、driver/control/UVM范围或未知 native 执行政策。不能从“工具存在”推导 GPU sandbox 安全。

已审核 source 仅可在另行授权、固定 UUID、明确 runtime/device manifest、匹配 receipt 和资源状态验证后进行小型 smoke。M8将 CLI source 冻结为只读快照后执行；保留600秒总体边界和每 worker120秒的准备配置，不自动选卡/轮询/重置或杀未知进程。多阶段600秒全流程仍需 H100 实测，不将该代码当新授权。

审查发现并最小修复：资源查询 timeout 不应缺少失败分类；raw query 未完成时应保留 null/尝试状态；close失败、残留后代或输出 pipe 未确认不能结算成 clean；receipt 的布尔/畸形条目必须拒绝。未知清理继续 reserved，数值观测可保留但完整成功为false。新增 CPU 控制流测试验证这些分支，**不是 GPU timeout/cleanup 实测**。

未知 native candidate 仍存在未解决的执行限制：namespace并非GPU ioctl安全边界，共用 control/UVM 不证明只能访问一张卡；prlimit/PID namespace 不提供完整 host memory、fork、磁盘或 device footprint 限制；仅凭UUID环境变量不足。需要管理员认可的执行政策和资源机制，或独占可回收的节点/VM及相应限制。仅独占一张卡不自动消除共享host/driver风险。

parent 可独立检查共享 host输入、Y及退出/资源查询；device-side mutation检查仍是 worker自报。未知 candidate 的 stream、allocator和compiled telemetry也不具备独立资格，compiled bytes不能证明实际加载执行或压缩准入。正式未知候选执行/计量可能需少量 CUDA IPC或受监督数据交付接线及独立GPU验收，当前不伪装成已解决。

## E. First Pilot Protocol

[real_pilot_m8.json](../configs/real_pilot_m8.json) 准备一条 Meta generation/refinement 的 C2 compressed轨迹；C1为另行授权的独立control，不自动启动第二条。provider/model/workload/GPU身份保持待批准null，不自行冻结正式shapes、score或新tolerance。

顺序为：review M8 → 独立授权一次API connectivity smoke → 独立授权已审核source的H100 Gate1–4 → 解决未知native执行与准入 → 明确provider/model/预算/fixture并授权一条C2轨迹。版本化预算为7探索＋1原样最终、1800秒search（探索1680）、600秒GPU-worker（探索480、最终120）；失败计账，未知/未结算阻塞。API错误、资源/设备不明、清理未确认或预算耗尽即停止；纯数值/构建失败才进入原 refinement。

正确性、compressed admission和performance validity分别记录。完整展开W8的online/expanded只作生命周期参考，不是compressed合法竞争者。stream/profiling资格未通过时不反馈有效Event或正式性能；allocator不是完整VRAM。冷初始化、JIT、prepare、first、steady、search分账，未知usage/cost/energy不填零。

该配置是有明确门槛的启动规范，**当前不是已经可运行的完整真实GPU Agent runner**：可执行代码已覆盖Meta→gateway→SDK假HTTP→CPU evaluator及单次真实API smoke；真实Meta到已验收GPU evaluator的轻量接线，要在未知native政策/资源条件明确后完成并验证。不以更多模拟代码替代这些外部条件。

## F. 四项独立 Go / No-Go

| Readiness | 结论 | 当前证据 |
|---|---|---|
| Real API Smoke | **代码和假HTTP测试完成，待独立参数/费用/FD授权** | 默认off；没有真实请求、真实key或账单证据 |
| Known-source H100 Smoke | **PREPARED / NOT VALIDATED** | scoped入口与CPU审查；需新GPU授权和真实环境Gate |
| Unknown Candidate GPU Execution | **BLOCKED** | 缺native政策、设备/host资源与独立清理/数据边界证据 |
| Full Real Agent Pilot | **NO-GO** | C2与SDK接口完成；真实模型和未知GPU执行尚未验收/接通 |

## G. Remaining Blockers 与最小验收

| 缺少什么 | 为什么阻塞 | 由谁解决 | 最小验收 | 是否必需新代码 |
|---|---|---|---|---|
| provider/model/version、token、费用bound、credential授权 | 禁止默认付费/读key；未知价格不保证预算 | 研究团队/用户 | 一次独立授权、单请求API smoke，检查实际身份/usage和退出 | 通常不需要；不兼容provider可能需薄适配 |
| 已审核source的H100环境与资源Gate | CPU namespace不能证明GPU设备映射/清理 | 用户/资源负责人 | 一张合法固定H100，串行≤600秒、worker≤120秒，原Gate1–4 | 先实测；仅按实际失败最小修补 |
| 未知native执行政策和资源隔离 | GPU/control/UVM及host资源尚无充分限制 | 管理员/安全与资源负责人 | 明确允许范围、cgroup/设备/host限制，或专用可回收节点/VM；实际攻击/清理验收 | 主要是权限/资源；代码无法替代授权 |
| 未知候选device输入/stream/内存的独立证据 | worker自报不能成为正式authority | evaluator开发者＋GPU负责人 | 受监督数据/stream probes及正常/安全异常收尾 | 可能需小量GPU接线；本轮不模拟通过 |
| 一条完整真实C2 API→GPU轨迹 | API smoke不是Agent能力实验，当前GPU路由未验收 | 团队明确前述条件后授权 | 同版本7＋1、原source最终复核，完整prompt/attempt/反馈/预算证据 | 需要薄路由接线与实测；不重写Meta循环 |

### 实际测试与保全

最终串行CPU回归 **361 passed**，其中 **23项实际namespace cases**（M6 13、M7 4、M8 6）；原122-record diagnostic为116 pass、6个预期拒绝、全部controls符合预期。普通CI将跳过这23项，其余338项与本地真实namespace证据分列。154个既有tracked文件未变，5个现有基础设施文件按本轮范围修改；M6的13,318条、M7的11,725条sealed hashes和外部4,475条归档hash均核对。新证据封存7,217个regular files，symlink不跟随，delivery/source/后续CI回执单列。最终CPU package SHA256为 `a00244672cdb87a7ea0884de7ff41cc52dd056a028a1ce3c4f69ad5d2e27de84`，实际C2 namespace run的evaluator identity与此package一致。

精确命令、源码/fixture/请求/反馈hashes、上游身份、独立runtime、历史保护和CI核对见 [M8 provenance](../provenance/milestone8.json) 与新ignored `artifacts/milestone8/`。普通CI跳过真实namespace的项目与本地验收分开，不把skip算通过。已知Pydantic `.dict()` 弃用warning来自固定Meta源码，保留warning及pin，不为消警告改变上游版本。

保留了第一轮 C2 SDK链路失败：parent导入公开bootstrap时改变sys.path，导致M6 request/environment identity校验拒绝。修补为只在coordinator install设置上游路径，重新运行后通过；未改数值gate或追认旧记录。API helper也避免在导入阶段改变parent路径/日志，单次smoke的失败退出不能标为完整成功。

本轮到Draft PR与精确head CPU CI交付停止。下一步先由团队补全API单次smoke授权或管理员资源/政策证据，不自动开始真实模型、GPU、energy、leaderboard或额外kernel调优。
