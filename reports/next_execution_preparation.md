# M9 后续：最小执行准备审查

2026-10-22。**已有合格 API connectivity Smoke，无需重复；已审核源码的 H100 Smoke 待独立授权与环境验收；真实 C2 Agent Pilot 仍为 NO-GO。** 本轮仅本地读取证据、审查源码和生成材料：新增真实 API/HPC/GPU/Agent 执行均为 0，未读取凭据、生成执行授权或填写 passed receipt。

## 1. 最近真实 API 记录

以 PR #6 已知提交 `5ba882b190284d8357760b4fcb4235e6feefe5dc` 为来源；当前本地为其网络修复后继 `fa64116aaab8b26b5181af4bd232850ee01f448e`，分支 `m9-api-network-fix`。后者才是成功请求的实测版本，不能称为 PR #6 原提交的真实执行；本轮未联网重查远端 head/CI。修复说明见 [网络 follow-up](m9_network_followup.md)。

| 核对项 | 留存证据结论 |
|---|---|
| 时间与 run | 北京时间 2026-10-21 22:32:48 启动；`m9-luna-repeat-20261021T141746Z` |
| 受控路径 | 原 M9 parent → 独立 bubblewrap live Gateway → 固定 Meta Provider/OpenAI SDK；仅显式 loopback 代理。invocation、ready、approval、config/source hashes 互相匹配；178 个来源文件核对通过 |
| 参数与实际模型 | 官方 `/v1/chat/completions`；`gpt-6-luna`、256 completion cap、reasoning=`none`、tier=`default`；返回 model 同为 `gpt-6-luna`、finish_reason=`stop`、正文 `Acknowledged.` |
| 请求与用量 | 本次 HTTP dispatch **1**；provider usage：输入 27、输出 6、合计 33；reasoning/cache-read/cache-write 均 0 |
| 费用 | 实际账单 `not_measured/null`；留存的单次保守报价上界为 0.472692 USD，不是实测费用或账户硬上限；本轮不重新报价或授权 |
| 账本与退出 | 本次 API ledger=`settled`，表示本地请求/usage 已结算，不表示供应商账单已支付；Gateway 正常退出，无观察到的残留后代 |
| 仍缺的证据 | 账单金额、不可变模型快照版本未知；system_fingerprint=`null`。记录了 response/request ID，但不据 alias 推定固定后端版本 |

另一个较早 run 为 **1 次发送尝试、超时、服务端执行状态未知、账本仍 reserved**，原记录保持不变。因此全部历史是 **2 次 dispatch attempts，其中 1 次有合格响应**，不是总共只请求过一次。直连 TCP 超时、代理 TLS 通过支持网络路径解释，不能回溯确定旧请求具体阻塞点。

原始证据分别位于 ignored `artifacts/milestone9_repeat/20261021T141746Z/` 和旧 `artifacts/milestone9_execution_materials/20261015T143647Z-796fc6d5/`。本轮独立审查及 hash 索引为 `artifacts/next_execution_preparation/20261022-review/audit.json`；未改写旧报告、preflight 状态或账本。该成功只证明连接/认证/参数与响应记录，不证明真实 Meta 轨迹已执行。

## 2. M7/M8 现有 GPU 入口：可复用与实际缺口

复用 [gpu_agent](../src/c1c2_prototype/gpu_agent.py)、[inputs-only bootstrap](../src/c1c2_prototype/gpu_agent_bootstrap.py)、[600 秒 profile](../configs/h100_agent_smoke_m7.json) 及 [M7 使用说明](../docs/meta_agent_integration.md)。已有 source snapshot、parent oracle/2-ULP、逐次输入、共享 host 字节检查、资源前后查与持久预算；无需另建 runner 框架。但目前只是 **known_reviewed_source_only** 的准备入口。

| 缺口 | 对下一步的实际影响 |
|---|---|
| 远端 namespace、runtime/driver closure、UUID→物理节点映射无当前实测 receipt | 历史 M3–M5 GPU 成功和本地 CPU namespace 均不能替代。不能先伪造 receipt 再用 candidate 验证它；先在获授权环境验收可信的最小能力探针 |
| 可提交源码封装 | 现有 candidate 引用相对的 `int8_ops/spec/kernel`，不能只复制 entry，也不能挂载完整研究仓库。需生成仅含已审核执行依赖的独立 submission，绑定全部文件/编译配置 hash；Triton 依赖及缓存路径另核实 |
| 600 秒整轮监督 | 当前逐 worker CLI 有剩余额度预检和 120 秒 worker timeout，**不是完整四阶段硬截止 supervisor**。复用既有 M4/M5 的截止、checkpoint 与收尾方式，覆盖 oracle/startup/退出后观察；不可仅凭 profile 数字宣称整轮已受限 |
| 不同信任等级 | parent 独立验输出、host bytes 和资源/退出；device mutation、同 GPU buffer、release 与阶段计时部分是 worker report。当前 Event、allocator 指标和 performance eligibility 明确保留未测/NOT_VALIDATED |
| 硬件/主机隔离 | 单个物理节点加 control/UVM、禁网和清空环境是准备机制；不能据此证明其他 GPU/ioctl 不可达、无继承 GPU FD 或 host memory/PID/总文件资源已受限 |

`tools/h100_readiness_probe.py` 是既有受控 GPU 算术诊断，不能把其普通进程成功当成 namespace/未知代码隔离验收。当前 GPU 入口也没有自动把 admission receipt 接入最终反馈，不能自行把压缩准入从 unknown 改成通过。

## 3. 下一次已审核 Kernel 的最小 H100 Smoke

**尚未授权、未执行。** 建议独立批准：既有合法直连方式，一张合法可用 H100、固定 UUID、串行，整轮最多 **600 秒**、每 worker 最多 **120 秒**；不安装依赖、不后台等卡、不换卡、reset 或杀未知进程，不调用模型/运行 Agent，不故意制造 GPU hang。

执行前需明确：本轮日期/源码/profile/已审核 submission hashes、允许的候选和安全异常、资源使用确认、现有 runtime 路径及真实包/驱动身份、新 output/同一 ledger、完整 device manifest。`namespace / inputs_only / device_mapping / native_execution_policy / resource_limits` 五项 receipt 必须有真实范围和证据 hashes，并绑定 `gpu_identity` 与 device manifest；本轮不创建这些证明。

最小验收顺序如下；任一步失败、资源不明或达到截止即停止并保留原始失败：

1. **资源与边界**：一次检查空闲和设备健康；可信 parent 映射 UUID/minor。先验收实际 namespace、运行时导入和隐藏 canary 不可见、无网络/凭据/继承 GPU FD、仅批准设备可用。无能力则 BLOCKED，不降级普通 subprocess。
2. **已审核 C1→C2**：将既有受控压缩 kernel 封装后使用同一输入 ABI。小型手算及 `(2,3,256)` paired fixtures，parent 完整独立 oracle 与原 2-ULP；覆盖 group/zero、A8 tie/零行。同 context、同 buffer 执行 `X0→X1→X0`，prepare 前不交 activation；换 W 重新 prepare。
3. **生命周期/计账**：正常 release，再用已审核 wrapper 注入安全的 Python run 异常；parent 验退出、同卡资源前后状态、预约/结算和真实 GPU-worker wall。清理未知则保持 reserved、阻塞继续；不以 child 自报释放证明 GPU context 消失。
4. **诊断范围**：单列 framework/load/JIT/prepare/first/subsequent/staging 和 parent/worker wall。需要时小量复用已有 allocation/stream probes，但必须在新隔离边界验收；否则 Event、allocator 和完整 footprint 保持未测。首轮不做性能比较，也不启动六-block study。

未来命令沿用 M7 的 `python -m c1c2_prototype.gpu_agent --execute-gpu` 模板，所需参数为 `--gpu-uuid / --allocation-note / --submission / --entrypoint / --fixture / --fixture-metadata / --device-manifest / --receipt / --ledger / --attempt / --output / --profile`。当前缺真实 manifest/receipt/独立 submission，因此没有一条可直接执行的获授权 GPU 命令。

## 4. 未知 Agent 代码与第一次真实 C2 Pilot

**未知 native GPU 执行仍 BLOCKED。** 普通用户直连用卡许可不等于未知 native 代码政策批准。尚需 GPU/control/UVM 访问、host memory/PID/文件限制和退出后资源清理的真实验收，及管理员/资源负责人对执行范围的明确许可。可选最小路线是逐提交人工审核后才执行，或使用获批准且可回收的专用节点/VM；单独占一张共享主机的卡不足以解除此限制。压缩准入、数值正确性和性能资格必须分别记录。

首次真实 Meta C2 还缺的最小条件与顺序：

1. review 当前网络修复及来源身份；已有合格 API Smoke 直接引用，**不重发、不复用过期/已消费的 approval**。
2. 独立授权并完成上面的 known-source H100 Smoke。若计量证据不足，只接受明确的 correctness/生命周期范围，不返回伪造性能指标。
3. 明确逐提交人工审核或获批准的未知代码隔离路线；未满足时保持 NO-GO。
4. **补最少接线并先用离线 Mock 验证**：`meta_integration.configuration()` 只允许 mock/mock_http 与 scripted model；model RPC 使用合成 Gateway，evaluate RPC 调 CPU evaluator；成功条件还匹配固定的三步 Mock 失败序列。需在原 Meta 循环外薄接真实 Gateway/已验收 GPU evaluator，改为基于真实最终结果与同源 identity 判定；不能只改 JSON 中的 provider 或删除拒绝条件。
5. 新的真实轨迹配置/授权须明确 provider/model alias 或快照及返回版本记录、generation/refinement sampling/token cap、完整公开 prompt＋history 的费用上界、模型请求计数和逐请求持久预约、FD 注入、C2 fixtures/反馈、真实 GPU ledger 与失败停机规则。**M9 的固定短文本/256-token/单请求授权不能用于生成 kernel 或七轮轨迹。** 未知请求状态不重试，未测费用/性能保留 null。
6. 上述通过后另行批准 **一条 C2**：单 worker，最多 **7 次探索＋1 次原样最终**、1800 秒 search（探索≤1680）、600 秒 GPU-worker（探索≤480、最终保留120），每 worker≤120。单独限定 API 请求数与总费用，不能把评价次数等同于模型请求次数。C1 不自动追加；若采用人工审核模式，审核耗时和中断如何计入 search 必须事前固定，不能暂停账本来获得额外预算。

**本轮结论：API connectivity PASS；known-source H100 Smoke 是待授权/待环境证据的准备状态；未知 Agent GPU 执行 BLOCKED；真实 Meta C2 Pilot NO-GO。** 本轮没有解除拒绝条件或修改 contract、oracle、kernel、profile/预算政策。等待独立执行授权。
