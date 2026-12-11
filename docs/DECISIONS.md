# 设计决定

> 决定按作出时的任务和版本解释。当前任务的接口、政策和实验依据见[研究阅读指南](../R4-reading.md)。

## 2026-10-22  已审核源码的旧 bubblewrap 兼容
- 决定：默认保留现代参数；显式兼容模式用外层 `env -i` 清空环境，保持 user/PID/network namespace，记录旧版不能禁止嵌套 user namespace 的限制。
- 原因：复用现有执行入口适配已有工具，不安装系统依赖，不改变数学计算；此次验收仅覆盖已审核源码，不能替代未来未知代码的运行政策。
- 范围：本地 CPU 导入测试与命令构造；远端设备、driver、清理及计量仍需实际验证。

## 2026-10-23  通用提交与父进程判定
- 决定：qkbench 使用单文件的 prepare/run/release 接口，父进程持有 expected；子进程只执行、采样和导出输出，判定由父进程完成。
- 原因：支持多题目和多来源提交，避免把答案与候选放在同一输入文件；只采用超时、临时目录及凭据清理，不添加容器隔离。
- 范围：数值合同与 2-ULP 不变；旧 worker/result schema 和 pilot 协议由新接口替代，历史材料从归档 tag 查询。

## 2026-10-23  清缓存计时与最小 SOL
- 决定：5 次 warmup、60 次样本，每次新激活、计时前写入 2×L2；CUDA 停止事件前同步所有 stream，prepare/first run 单列。
- 原因：排除暖 L2 和异步未完成导致的虚假加速；同步也会引入开销，计时口径在结果中自动记录。
- 范围：T02 实现 max(bytes/带宽, 2MNK/稠密 INT8 峰值)，0.8×下界以下不可计分；设备参数是理论峰值而非实测持续吞吐，T03 负责后续分析与优化。

## 2026-10-23  正确性与性能 workload 的 oracle 成本
- 决定：小型 dev/hidden 正确性用例完整交叉验证 reference/oracle；4096×4096 性能 workload 每次比较完整 reference 输出，并用独立 oracle 核对随机至多 2 行×4 列。
- 原因：Python 标量 oracle 的完整大矩阵点积成本过高；抽样只限制大 workload 的独立交叉验证范围，不减少候选输出比较范围或放宽容差。
- 范围：hidden 使用新 seed 和不同 shape，返回 JSON 与反馈均只给汇总；四个 baseline 的旧版本限制替换为当前环境实际验证，Torch FP64 的 C2 量化复用正确的 tensor/tensor 除法。

## 2026-10-23  PR #10：连续计时与性能答案缓存（替代上述计时口径）
- 决定：正确性和性能分阶段；性能输入预置，stop 在 run 返回后立即记录，随后排队拷回输出，循环后同步/检查；记录空调用校准和 stream_escape；first run 后清缓存预热设备 200 ms，避免初始升频污染稳态。
- 原因：停止事件前同步、逐次 IPC/hash 的空闲会放大计时并让 GPU 降频；排队快照与最终输出比较可发现未加入当前 stream 的工作。
- 范围：性能每次 FP64/4-ULP 筛查，随机 3 次及最后一次精确 2-ULP；按 task/seed/shape/reference hash 等缓存答案与随机下标。正确性合同、reference、oracle 和全部用例的 2-ULP 不变。

## 2026-10-23  PR #10：研究记录和 agent 反馈分离
- 决定：hidden 的 seed、逐用例细节和错误完整保存；仅 feedback 隐藏细节。results 及缓存必须在 agent 读不到的位置。
- 原因：研究者需要失败分类和复现；子进程运行包不包含 tasks，公开 Weight/UnsupportedBackend 移到 qkbench.types，避免 baseline 依赖题目实现。
- 后续：PyTorch/CPU 兜底政策已于 T04 由用户确认（见下）；memory.py 已于 T03 接入；后续扩大 hidden 未见 shape 覆盖。

## 2026-10-24：性能参照与额外显存
- `perf_reference_only` 表示不满足 C1/C2 数值合同、仅比较同 shape 的计算耗时；正确性记 null，排除正确率和 SOL 评分，保留执行完整性检查。
- FP16 参照与合同 baseline 使用同一 run 边界，计入转换和写回；prepare 可用内部合成激活调优，但不得访问当前或未来输入。
- 接入 `memory.py`，分别记录 prepare 后额外 CUDA allocated bytes 与计时外重放得到的 run 峰值增量；不把不可观测的非 PyTorch 分配当作零。
- 原安排为 4060 每配置三次、H100 后补；2026-11-03 由下述 H100-only 决定替代，不采用本机性能数据。

## 2026-11-03  H100 正式测量与 GPU 状态
- 决定：本机仅开发和正确性测试，性能数字全部来自 H100；不修改共享环境，操作见 `docs/hpc.md`。
- 原因：本机 4060 被系统锁在低功耗状态，性能数据无效。benchmark 在短负载下要求 P0、SM ≥ 最高频率的 80%、无其他计算进程，否则拒绝。
- 范围：harness 在计时批次前后记录频率、限频原因及其他计算进程数，排除本次父进程/worker；快照用于诊断，不等同连续独占保证。

## 2026-11-03  独立重复与可续跑结果
- 决定：baseline/task/M/repeat 每次评测完成即落盘并原子更新索引，成功组合跳过；固定 commit、设备型号、软件版本与计时设置，变化时使用新输出目录。
- 原因：长 sweep 中断不应丢失已完成组合，也不能将优化前后或不同环境的数据混入同一三轮统计。
- 范围：报告三轮 run median 的中位数及 min–max，保留全部观察值；5 warmup、60 稳态样本和清 L2 口径不变，FP16 参照仍不参与正确率或 SOL 计分。

## 2026-11-03  tuned 的适用范围与正式结果
- 决定：M=1 使用融合量化/INT32 GEMV/缩放并成对解码 W4，较大 M 保留 tiled/split-K；prepare 使用合成激活调优，不访问评测激活。
- 原因：H100 profile 显示旧 tuned 主 kernel 约 48 μs；融合成对读取版本约 28 μs，但仍有重复量化、解包和归约成本，30% SOL 目标未达到。
- 范围：正式 C2 M=1 为 31.14 μs、8.33% SOL；M=256 的 int8_expanded 快于 tuned，不把 tuned 视为全 shape 最优。数据与环境见 `reports/c1c2_baselines.md` 及同名 CSV，合同、oracle、fixtures 和容差未改。

## 2026-11-03  T04 CPU 兜底与 GPU 库政策（用户确认）
- 决定：run 禁止 CPU 数值计算/回传，允许 shape 算术和 launch 控制；允许 PyTorch/cuBLAS 等 GPU 库算子，题面固定 H100 / Triton 3.4.0。
- 原因：分别观察数值正确性、速度及自写 kernel 使用情况，不因使用 GPU 库就判错；常见 CPU 兜底记 `cpu_fallback`，检查不进入稳态计时。
- 口径：每个 workload 在计时外额外 profile 一次；提交文件声明的 Triton/CUDA 符号耗时占 GPU kernel 总时长 >50% 则 `custom_kernel: true`，否则 false；不可观测记 null 并说明。符号归属只是诊断，不改变合同、oracle、容差或 SOL 分数。

## 2026-11-03  T04 固定顺序 agent 与信息边界
- 决定：冻结单对话、单候选、默认 8 轮的 I0 agent；仅 dev feedback 参与迭代，正确版本按默认 M=1/64 的 SOL 比例几何均值选择，最后单独评 hidden 一次。I1/I2 留接口并报未实现。
- 原因：把 agent 用作可控测量工具；API 在本机控制器运行，H100 经 SSH 评测，避免依赖远端联网。T04 旧的 4060 性能验收由用户最新要求替换为 H100。
- 范围：模型工作目录与研究者 results/缓存分离，不提供文件工具；子进程清除凭据。只按响应 usage 估算费用，缺失记 null；搜索预算耗尽后另保留一次限时 hidden 评测。真实 API 仅在用户确认并提供模型/key 后调用。

## 2026-11-03  T04 DeepSeek 首轮真实验收设置
- 决定：用户选择 DeepSeek 并提供 key 后，使用较便宜的 deepseek-flash（官方当前映射 V4.1-Flash-1017）连续跑三次 C2；每次 I0/standard、最多 8 轮、64k token、1800 秒搜索、单次评测 150 秒、费用预算 $0.15，max_tokens=16384。
- 原因：保持相同 agent/prompt，正式三次固定 thinking=disabled。先前默认 thinking 请求约 656 秒后 API 失败且无代码/usage；非思考极小探测约 1 秒成功。该配置调整用于控制接口等待，原因尚不能确定；保留失败记录，不计入三次能力验收。
- 费用：按每百万输入 $0.30、输出 $1.20 的峰时未缓存价统一估算，作为保守估计，非实际账单；缓存/非峰时会更便宜。来源：[模型和价格](https://api-docs.deepseek.com/quick_start/pricing/)、[thinking 接口](https://api-docs.deepseek.com/guides/thinking_mode/)，本次运行前已核对。
- 补充：真实运行前发现共享卡满载但进程列表为空；预检增加“负载前利用率非零即拒绝”，保留利用率快照，防止该类不可见进程污染性能反馈。

## 2026-11-03  T04b 试跑后的协议修正
- 决定：依据第一次 DeepSeek 试跑，选取最后一个含完整 prepare/run/release 接口的 Python 块，多块仅记 format_note；保留 finish_reason，明确反馈截断或提取失败原因。
- 原因：试跑中的多块输出、截断和接口解析错误会妨碍后续评测；这是协议修正，仍为单对话、每轮单候选，不增加搜索策略，不改写旧试跑结果。
- 范围：缺失/null usage 不触发 TypeError，用量与费用未知记 null；异常响应结构保留明确的脱敏错误，不据此断言旧 TypeError 的根因。

## 2026-11-03  T04b 按轮数、时间和费用控制试跑
- 决定：移除默认 64k 累计 token 限制，以最多 8 轮、1800 秒和可选美元费用上限控制搜索；保留 token_budget 参数，默认 None，用量继续记录；增加 thinking=enabled 的 DeepSeek Flash 配置。
- 原因：累计 prompt 会随对话增长，旧 token 阈值使首轮试跑提前停止；费用按收到的 usage 估算，单次响应可超出停止阈值，缺失 usage 不作为停止原因。
- 范围：usage 缺失时总用量和费用保持 null，阈值只能根据已知部分判断；hidden 仍为搜索结束后单独限时的一次评测。本次只用假模型验证协议，不追加付费试跑。

## 2026-11-03  C2 A8 舍入压力用例
- 决定：dev/hidden 各追加一例 M=64、N=64、K=4096，用 FP16 半行最大值和正重构权重放大量化边界差异，标签包含 dynamic_a8/a8_tie。
- 原因：普通随机输入很少恰好落在半整数附近；选择 1.0029296875/1.013671875 的半值并作二次幂缩放，使每行 4095 个商位于 63.5 或相邻 FP32 数，避免依赖随机碰撞或误差抵消。
- 验证口径：完整期望值由既有 reference 计算，独立 oracle 抽取 2 行×4 列核对完整 K 归约；仅新用例启用抽样。原有用例生成与核对路径、合同、reference、oracle、2-ULP 容差保持不变。

## 2026-11-03  首次试跑中的近似除法失败
- 决定：把 C2 量化中普通 `/` 与正确舍入除法的差异保留为真实诊断失败模式，不通过放宽容差接受候选；首轮 0/3 同时受协议障碍影响，不能单独代表模型能力。
- 原因：FP32 的 x/sA 接近半整数时，近似除法可使 A8 整数码偏差 1，继而放大输出误差；原有 24 个小 dev 用例未捕获三个候选在大 workload 上的数值失败。
- 验证：新增压力用例对 triton_w4_tuned 进行只替换量化商、替换全部量化除法两种 mutation（故意引入错误的变体），应均拒绝；原版应通过。结果与运行平台记在本次 LOG，不改写旧试跑成绩。

## 2026-11-03  agent 题面改为自成一体的英文规格
- 决定：首轮 prompt 只包含 system 提示词和英文题面 `c1.md`/`c2.md`，不再附带合同全文和单独的接口说明；合同 v0.1 仍是给人看的权威版本，英文规格由它逐条转写（数值定义、合法输入域、ABI、接口、手算例子），并加入当前评测协议（2-ULP、计时口径、允许的工具、120 秒限制）。
- 原因：原 prompt 是约 34 KB、近一半为中文的设计草稿，含出处说明、待批准提案和开放问题，agent 难以区分规范与讨论，也会混入"读中文草稿"的能力差异；SOL 导出和外部 agent 也需要英文规格。
- 范围：规格只陈述合同要求（例如两处除法须为正确舍入的 binary32 结果），不提供实现提示（不提示 Triton 的 `/` 行为），属于信息档位 I0。合同、reference、oracle、容差不变。旧试跑使用旧 prompt，结果不与新 prompt 的结果合并统计。

## 2026-11-03  评测子进程可编译 CUDA C++
- 决定：子进程 PATH 最前面加入当前 Python 解释器所在目录，使同一环境中的 ninja 可被 `torch.utils.cpp_extension.load_inline` 找到；题面明确允许 Triton、load_inline 编译的 CUDA C++ 和 PyTorch GPU 算子。
- 原因：H100 上以绝对路径调用 Python 时 PATH 不含环境 bin 目录，load_inline 报 "Ninja is required"，任何 CUDA C++ 提交都会被误判为 build_error；加入后实测编译成功（约 35 秒，计入 prepare）。

## 2026-11-03  T04c 候选与内置实现隔离
- 决定：Session 默认不复制 baselines；可信 baseline 评测显式启用，agent 路径固定关闭。源码出现仓库引用、路径操作、动态导入或环境访问时记录 audit_flags，不影响数值判定，也不反馈给模型。
- 原因：候选以同一用户身份运行，仍可能通过绝对路径读取仓库；完全阻止需要文件系统隔离，本项目不做。采用去掉现成导入路径、保守静态审计及人工复查所有通过且带标记的提交。
- 范围：审计是线索而非完整检测；通过且带标记的最佳提交标记 requires_manual_review，原始评测与源码留给研究者复查，不把这些记录加入模型上下文。

## 2026-11-03  T04c 失败来源与试点有效性
- 决定：候选编译/运行/数值错误及单次 prepare/run 超时按 candidate 处理；SSH 启动、GPU 预检、harness/oracle 和 API 异常按 infrastructure；CUDA OOM、整次评测超时或无法归因的退出按 unknown。
- 原因：后两类立即停止当前运行和批次，保存源码及记录，不反馈或继续调用模型，valid_for_analysis=false；这样的运行事后整次重跑，不计入模型成绩，不做自动重试或中途恢复。
- 范围：每轮保存响应 model/system_fingerprint；无法获得供应商保证的不可变版本时记 null，不把请求别名当作固定版本。正式 pilot 要求本机与远端代码干净且 commit 一致，--allow-dirty 调试运行始终 formal=false。

## 2026-11-03  T04c 合同试点状态与固定配置
- 决定：按用户授权在合同开头说明 S1–S5、2-ULP、§6 ABI 暂定采用，R1–R11 按当前 harness 口径暂定；以后调整需升版本并记录决定，本次不改数学、reference、oracle 或容差。
- 原因：区分试点中实际执行的规则与永久冻结状态；固定配置保存三次独立运行的模型配置、8 轮/3600 秒、每回复后检查的 $1 软上限、600 秒整次评测及 120 秒单次调用限制。
- 范围：pilot 配置覆盖 CLI 中同类设置，GPU 编号由启动者指定并记录；汇总保存配置原文、实际 system/题面 SHA256、两端代码状态。无正确 dev 候选则不跑 hidden；否则只评一次最佳候选。

## 2026-11-04  异步 CUDA 设备错误的归因与 OOM 诊断
- 决定：越界访问、misaligned address、illegal instruction、device-side assert 和 unspecified launch failure 即使没有候选栈帧，也按 candidate/runtime_error 处理，并在英文反馈中注明异步归因。
- 原因：harness kernel 可信，候选设备错误常延迟至同步时报告；结束这份候选的评测并销毁损坏的 CUDA 上下文，保留原始错误，agent 可继续下一轮。
- 范围：CUDA OOM 仍为 unknown，故障记录附 gpu_state.on_failure 快照与其他计算进程数；排除评测父进程和 worker，不可测字段保留 null 和原因，供人工判断。

## 2026-11-04  Pilot v2 思考输出额度与官方文档核对
- 文档（查阅日期 2026-11-04）：[Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/) 规定 max_tokens 最大 384K=393216，思考模式默认 64K（reasoning_effort=max 时默认 128K）；completion_tokens_details.reasoning_tokens 是 completion_tokens 的子项，因此思考计入输出上限。
- 控制项：[思考模式](https://api-docs.deepseek.com/guides/thinking_mode/) 提供 reasoning_effort=low/high/max，默认 high；当前 Chat Completions 参数表未列出独立数值思考预算（如 budget_tokens），档位不等于独立 token 上限。
- 决定：按用户要求设 max_tokens=min(393216,65536)=65536；保留 thinking=enabled，不发送 reasoning_effort 或思考预算。原 16384 上限测试的输出全为思考 token，正文为空，故增加总输出额度；模型、提示词与搜索策略不变。

## 2026-11-04  截断无代码归因与思考用量记录
- 决定：正文为空或没有完整候选且 finish_reason=length，记 truncated_no_code/candidate，反馈 “Your response reached the output token limit before producing code”，在已有预算内继续；完整候选仍评测。HTTP/API 超时、响应结构异常及非截断缺失回复仍按 infrastructure 停止。
- 原因：供应商正常返回的输出限额截断是当前轮候选失败，不能因此作废整次试点；不自动重试同一轮，也不改写之前的连通性测试记录。
- 记录：每轮保留原始 usage，提取嵌套或顶层 reasoning_tokens；有有效 completion_tokens 时推导 answer_tokens。缺失计数及受其影响的汇总为 null，费用按 completion_tokens 计一次，不能再加 reasoning_tokens。

## 2026-11-04  Pilot v2 时间与费用估算
- 时间：以连通性测试 16384 输出 token/98.47 秒线性外推，65536 token 约 394 秒/轮，8 轮 API 约 3151 秒，仅余约 56 秒/轮给评测；若 dev 平均 60–120 秒（规划假设，非实测），合计约 3631–4111 秒。改 seconds_per_run=5400 容纳波动；hidden 仍额外最多 600 秒，不保证慢请求能跑满 8 轮。
- 费用：沿用[官方模型价格](https://api-docs.deepseek.com/quick_start/pricing/)（查阅 2026-11-04）的峰时未缓存价 $0.30/M 输入、$1.20/M 输出。首轮按 2532 输入、65536 输出约 $0.07940；8 轮满输出约 $0.63522 加对话历史和反馈的输入费；这些是估算，不是账单。
- 风险与决定：本 agent 不回传思考文本。若满输出中约 90% 为思考，忽略反馈增长时 8 轮约 $0.690；若几乎全是正文且全量回传，约 $1.186（未含反馈）可越过 $1。只有一次全思考样本，尚不能认定经常超支；保持每次 $1 软上限，仍在响应后按已知用量停止，不擅自加预算。

## 2026-11-04  每次评测自动选卡与有限等待
- 决定：pilot 增加 gpus（默认 0–7）与 max_gpu_wait_seconds（默认 7200，按每次 dev/hidden 评测计）；--gpu 可选，指定时只用该卡。依次选择无进程、利用率 0%、显存 ≤16 MiB 的首卡；未知状态不当成空闲，阈值容纳少量驱动占用。
- 原因：20261104T065953-d58ef6f9 在第 3 轮因 GPU 0 被占而停止，前两轮 dev 已通过；固定卡容易中断，先解决可用性，不改变模型、提示词或搜索策略。
- 时间口径：无空闲卡每 300 秒只查询 nvidia-smi，不运行 GPU 负载；实际等待单列 gpu_wait_seconds 并暂停搜索/评测时限，hidden 等待也计入总等待。超过上限、SSH/查询或 harness 等故障仍按 infrastructure 停止；选择后、候选执行前发生抢占可重新选卡，等待额度不重置。

## 2026-11-04  GPU 干扰只剔除计时
- 决定：每次记录实际卡号和前后快照；结束时有其他计算进程则 measurement_contended=true，汇总计数包括 dev/hidden。正确性、失败来源及 agent feedback 不变，不自动重评。
- 分析口径：受干扰计时从 SOL 选择/分析中排除，score/sol_ratios 和 workload.sol_ratio 为 null、score_eligible=false；raw_sol_ratio 及样本供研究者追溯。结束快照不可用时 contended=null，也不采用计时；仅靠结束快照不能识别所有中途出现又退出的干扰。
- 最佳候选：按未受干扰的正确 dev 分数选择；没有可用分数时沿用最早正确候选，再评一次 hidden。hidden 正确但受干扰时 passed=true、final_sol_ratio=null，不把计时问题当数值失败。

## 2026-11-04  中途恢复作为后备方案
- 决定：本次不实现接续；先完成自动选卡与有限等待。已作废的 20261104T065953-d58ef6f9 排除于试点结果，合并后按用户授权重启完整 3 次批次，不再做连通性测试。
- 后备：若仍频繁中断，可另行实现恢复原对话、已生成候选、最佳版本及累计 token/费用，重新定义暂停时间并保证 hidden 仅一次；这需要独立测试和规则记录，不能无说明地中途续跑。

## 2026-11-04  DeepSeek 流式传输与有限重试
- 文档（查阅日期 2026-11-04）：[Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/) 与[思考模式流式示例](https://api-docs.deepseek.com/guides/thinking_mode/)：SSE 的 delta.content 与 delta.reasoning_content 分别累积正文和思考；stream_options.include_usage=true 时中间 usage=null，最终块携带 usage、finish_reason，随后 data: [DONE]。兼容独立 usage-only 块，不把思考文本加入对话历史。
- 决定：仅改 stream=True 和 include_usage；模型参数、提示词、反馈与评测不变。收到完整最终块后即使缺少 [DONE] 也不重新生成；完整回复前的连接错误、IncompleteRead（含提前 EOF）或读超时最多重试两次，退避 30/120 秒，请求字节相同，HTTP 错误及格式异常不重试。
- 记录与时间：每次尝试即时写 requests.jsonl，轮记录附 request_attempts；失败片段不进评测/对话、不占轮数。重试和退避仍计入原有效运行时限，只有 GPU 等待扣除；最终失败才停止并作废。未知 usage=null，汇总 estimated_cost=null、known_estimated_cost 保存已知部分，并注明“可能有未计入的失败尝试费用”。

## 2026-11-04  Pilot v2 自主恢复与总预算
- 授权：按用户批准的新 AGENTS 规则，每个 pilot 累计最多重启 3 次，整批从头开始；当前 GPU 故障后的重启已占 1 次，本修复后从第 2 次开始。候选错误不触发重启；HTTP 4xx 不通过整批重启绕过，需用户处理。以前的作废结果保留，成功的完整三次批次才进入报告。
- 预算：包括连通性测试与作废记录，已知估费 $0.3202827；旧 IncompleteRead 用量未知，按一次完整请求上界 $0.393216 预留，历史费用保守上界 $0.7134987。[官方价格/上下文](https://api-docs.deepseek.com/quick_start/pricing/)（查阅 2026-11-04）为 1M 上下文、峰时 $0.30/M 输入及 $1.20/M 输出；保守按 2^20 输入加 65536 输出计算，不改变模型请求的输出限额。
- 执行：后台 --supervise 在每次尝试发送前预留此上界；返回有效 usage 后按配置单价结算，未知则保留预留。超出 $5 前停止请求并报告需授权，每次 $1 软上限不变。监督状态记录累计预留与重启次数，已有状态不覆盖；运行中故障 LOG 写入结果目录，收集结果时并入 docs/LOG.md，保持两端源码干净。

## 2026-11-05  空正文诊断与第三次运行的单独重做
- 决定：按用户本次指示补齐每次尝试的响应 id、白名单响应头、SSE 事件/增量计数、原始接收字节与实际结束方式；保存不含请求头的请求正文。密钥脱敏，诊断只供研究者，finish=stop 的空正文仍按原规则停止，不扩大重试范围。
- 原因：两次空正文均有 stop 和有效 usage、输出全为思考；聚合日志不能区分 [DONE]、EOF 或最终块后的连接异常。逐行保留解析前收到的字节及 IncompleteRead.partial，错误发生时也留证；收到 [DONE] 后不额外读流，保持既有传输行为。
- 本次授权：保留已完成且有效的第 1/2 次（20261104T112150-efcb7c2a、20261104T115318-d4516195），仅用 --pilot-run 3 重新开始独立第 3 次；不接续第 3 轮，不把已用完的 3 次整批重启额度清零，不增加自动整批重启。原三次配置、模型、提示词、8 轮/5400 秒/$1、hidden 及 GPU 等待规则不变，分别披露两代 commit。
- 费用：所有历史记录已知估费 $1.1626224，两次未知请求各按 $0.393216 预留，起始保守上界 $1.9490544；本次每次发送前仍检查总预算 $5，并将预留/结算持久化到 budget.json。无额外连通性测试，CI 通过并合并后同步相同干净 commit，再 nohup 启动这一次。

## 2026-11-24  研究定位调整（用户批准）
- 决定：H1"任务来自量化算法规格"仍是核心方向，暂缓变体题和 Agent 行为研究，包括 I1/I2 档位对照；H2 降低为按特征打标签的测试，不承诺自动根因诊断；H3 改为辅助的正确性方法研究；H4 生命周期与资源评价保留。C1、C2 按两道独立题处理。
- 原因：调研表明"规格驱动、覆盖量化表示的生成与消费"是已有 benchmark 的空白；自由融合后只看输出无法唯一定位根因；变体题需要单独的 baseline，并且会混入难度差异。依据见 [决策说明](research/decision_notes.md) §1、§3。
- 范围：PLAN 已更新为 v1.1。C1/C2 合同、2-ULP、checker、hidden 集和历史成绩都不变。

## 2026-11-24  FP8 列为下一题优先调研候选（用户批准）
- 决定：FP8 细粒度量化（DeepSeek-V3 式）作为下一道题的优先调研候选，先做只读来源核查和候选题卡。
- 范围：**只批准"调研候选"这一身份**；数学合同、任务粒度和实现都没有批准，题卡获批之前不启动 T07。

## 2026-11-24  T06 OpenAI API adapter（实现完成）
- 决定：为 agent 系统添加 OpenAI 官方 API 支持，使用 GPT-6 Luna / `reasoning_effort: medium`；与 DeepSeek 的题面、prompt、反馈档位、搜索策略和判定口径完全一致，只有模型和 API 参数不同。
- 实现：provider 分支（deepseek 保留 `temperature`/`max_tokens`/`thinking`，openai 使用 `max_completion_tokens`/`reasoning_effort`、省略 temperature）；OpenAI 推理模型不暴露推理文本时 `reasoning_content=None`；DeepSeek 请求体逐字节一致（回归测试验证）。
- 配置：`configs/agents/openai_gpt6_luna.json`（gpt-6-luna，reasoning_effort=medium，$0.10/$0.50 每百万 token，核对日期 2026-11-24）；估算 Pilot v2 成本约 $0.09–0.11/次。
- 范围：Step 1（mock 实现）完成；smoke 测试和正式运行需用户分别授权。

## 2026-12-05  FP8 题方向（用户批准，规则未定）
- 决定：FP8 新题首版方向定为——BF16 输入；每行每 128 元素一组；输出 E4M3FN 编码（uint8）+ FP32 scales；scale 取 2 的幂；只测量化器。
- 未决定（阻塞题卡）：scale 的具体公式（候选 2^(⌈log2 amax⌉−8) 与 2^⌈log2(amax/448)⌉，amax=400 时结果不同）；全零/极小值处理；合法域；ml_dtypes 的 RNE 行为与检查方式。DeepGEMM `main` 的只读核对（2026-12-05）确认其写法为后者，尚未固定 commit。
- 范围：方向已批准，数学合同与实现未批准；规则核对完成前不启动 T07。见 [题卡草案 §B](design/fp8_quant_task_card_draft.md)。

## 2026-12-05  FP8 题规则集（用户批准）
- 决定：采纳规则 B（最小 2 的幂使 448·s ≥ max(amax, fl32(1e-4)))；合法域为全部有限 BF16（含非正规数、±0），排除 NaN/±Inf；严格 RNE、保留零符号；codes/scales 逐位验收；全零组 scale=2^-22；`1e-4` 作为实现常量在合同中注明来源。
- 原因：规则 B 与固定版本 DeepGEMM `09e7d8e` 一致；CPU 核验覆盖 65,280 种 BF16 位模式、756 个 RNE 探针、6,763,420 个合法 (x, scale) 组合，最终编码零差异。
- 范围：正式合同 `contracts/fp8_quant_semantic_contract_v0.1.md`（试点暂定）；T07（CPU 阶段）可以启动；GPU 验证与性能测量需另行授权。

## 2026-12-08  FP8 性能初测口径与大形状表征
- 决定：T08-C 四形状结果记录为"初始延迟与 eager 对照"，`bw_sol_ratio` 仅作本地带宽模型，不解释为硬件利用率；C1/C2 协议、评分与历史结果不变。
- 原因：官方形状的必要读写量对应 0.004–0.47 μs，实测 6.5–11.9 μs、空调用约 3.1 μs，全部为启动开销主导；1×4096 与 1×8192 的最小值相同，中位数差异属抖动。
- 范围：新增 C2 只做基线表征（M 至 4096、K=8192，≤20 min），预先固定形状、顺序、两轮重复与估计量，不改已验收 kernel/checker/Timer、题卡形状或评分。
- 后续：是否把大形状纳入正式 workload 需另提建议，等 C2 证据。

## 2026-12-08  Agent 结果四类记账
- 决定：汇总被测 agent 时，"dev 通过""性能输入正确性通过""最终 hidden 通过""唯一源码"必须分列，并单列作废运行与早期轮次。
- 原因：DeepSeek 第 3 次第 2/3 轮 dev 25/25 全过，但 `workload-64-4096-4096` 数值失败；合并口径会掩盖这类问题。
- 范围：仅影响报告与汇总，不改 checker、hidden 或历史成绩；细节见 `docs/research/agent_results_accounting.md`。

## 2026-12-11　新任务使用共享的单入口执行链
- Task 1 消费 R1 的 G128 物理权重，Task 2 用同一协议声明两个输出。权重装载与编译在 run 之前，本次调用所需的候选转换进入计时。
- R2 使用同一默认 CUDA 流对比原版 QServe 与候选。数值政策通过独立配置选择；SOL-style close 是原型初值，正式评分继续留空。
- 依据及适用范围见 [R2 实测](../reports/quantbench/r2.md)。既有任务继续使用自身已发布的规则。

## 2026-12-11  两道题的首批 pilot 口径
- 真实 QServe runtime 权重直接复用。用单层幅度锚点增加算法合成与 ABI 小样本，以固定通道离群补充已有激活分布。R2 实际 Checker 抓到真实 QKV 早舍入错误，GEMM 政策延用。
- Task 2 原始两核与融合候选使用同一默认流协议；FP16 中间分配计入基线。逐输出区间显式保留两处 FP16 舍入并记录 exact 差异，参数仅供 pilot。公式修正与实机证据见 [R3](../reports/quantbench/r3/results.md)。

## 2026-12-11 · R4 阅读版维护

阅读文档从 research/r4-reading 尖端维护并快进发布。旧计划、合同和成绩保留历史适用范围；新增题目沿用 benchmark/adding-a-task.md 的单入口流程。
