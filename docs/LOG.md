# 工作记录

> 本页用于追溯历次工作。当前研究状态与旧计划的对应关系见[阅读指南](../R4-reading.md)。

## 2026-10-22  已审核 H100 Kernel 执行前兼容性修复
- 做了什么：设备映射改用 NVML 工具的 XML；为旧 bubblewrap 增加显式兼容参数与干净环境，修正 Python 基础环境挂载。
- 结果/数字：101 项选定 CPU 测试通过；专项39项通过，其中3项为无 CUDA 的本地 namespace；原122条 CPU diagnostic 全部符合预期。
- 结果文件：`artifacts/h100_smoke_preflight_fixes/20261022T054558Z/`；简报见 `reports/h100_smoke_preflight_fixes.md`。
- 问题与决定：旧工具不能禁止嵌套 user namespace，兼容模式只用于已审核源码；不把本地测试当远端 GPU 验收。首次假 runtime 路径失败原样保留。
- 下一步：review Draft PR，单独确认 GPU7 上的执行范围后先验证远端导入/设备，再执行已审核 C1/C2；本轮未连接 HPC 或运行 GPU/Agent/API。

## 2026-10-22  方向调整：计划、规则与任务书（Claude）
- 做了什么：审阅仓库与 PR #7；新增 `AGENTS.md`、`docs/PLAN.md`、`docs/primer_zh.md`、`docs/tasks/T01–T05`；给旧分支打 `archive/*` tag，main 本地快进到 0df8ca5。
- 结果/数字：CPU 测试 424 passed / 35 skipped；本机 4060 上 C2 M=1：激活量化约 115 μs（launch 开销为主），triton_w4 kernel 约 225 μs，带宽下界约 34 μs；只改 tile 配置约快 1.4 倍。
- 问题与决定：定位为诊断型 benchmark；bwrap/API 网关/账本等基础设施从 main 移除（T01），旧代码保存在 `archive/pre-cleanup`；ATReX 通过 SOL-ExecBench 格式接入（T05）。
- 下一步：用户执行工作区整理和 git 远端脚本；Codex 从 T01 开始。

## 2026-10-23  T01 仓库瘦身
- 做了什么：移除旧 agent/API/隔离基础设施、provenance 和相关测试；保留 20 个核心模块，原样迁移 INT8 用例，提取 Triton CPU 检查；归档四份实验报告，精简 README、依赖、CI 和链接检查。
- 结果/数字：CPU 测试 211 passed、0 skipped（`artifacts/t01/pytest.log`）；diagnostic 122 条，116 pass + 6 个预期拒绝，全部符合预期（`artifacts/t01/diagnostic/20261023T045237.910369Z-diagnostic-cpu/summary.json`）；Markdown 链接及指定关键词检查通过。
- 问题与决定：合同、20 个核心模块及 2-ULP 容差未改；使用已有 Python 环境。Triton 3.7.1 与候选要求的 3.6.x 不符，本次只验收 CPU；旧代码可从 `archive/pre-cleanup` 找回，pilot 旧说明留待 T02。
- 下一步：审阅并合并本任务 PR 后执行 T02；本次不合并。

## 2026-10-23  PR #9 补回数值边界见证
- 做了什么：从 `archive/pre-cleanup` 恢复四个边界见证及 `(17,33,384)` 的 C1/C2 随机用例，加入 `extra_witness_cases()`；去掉 m5 名称前缀，在 INT8 测试中恢复独立 oracle 一致性检查。
- 结果/数字：六个补回用例全部通过 reference/oracle 核对；完整 CPU 测试 212 passed、0 skipped（`artifacts/t01-review/pytest.log`）。
- 问题与决定：保留原数值构造，不恢复 FailingTriton；原 diagnostic 用例集未改，本次未重跑 diagnostic。
- 下一步：在原分支追加一个 commit，更新 PR #9，等待用户审阅合并。

## 2026-10-23  T02 通用评测器与本机 GPU 验收
- 做了什么：包迁为 qkbench，拆分 Task、四个 baseline、父进程判定、子进程执行、清 L2 计时及两档反馈；迁移题面与核心测试，替换旧 pilot/worker 接口。
- 结果/数字：CPU 188 passed、10 CUDA skipped（`results/t02-validation/pytest-final.log`）；CUDA 错误/不敏感对照另跑 10 passed（`results/t02-validation/gpu-faults.log`）。
- 结果/数字：4060 上四 baseline × C1/C2 × dev/hidden 共 16 组、260 个用例全部通过（`results/t02-validation/gpu-matrix.json`）；指定 Triton C2 CLI 的 24 个 dev 用例及两个 workload 通过，每个 workload 60 个清缓存样本、计分有效（`results/20261023T085144.765515Z/result.json`、同目录 `feedback.txt`）。
- 问题与决定：合同、reference、oracle、原 fixtures 与 2-ULP 未改；大 workload 全量 reference 比较、抽样独立 oracle 核对。首轮计时验收因参考矩阵的非连续布局耗时过长而停止，仅整理内存布局后重跑通过；正式计时及最终 GPU 矩阵对应干净 commit `e257129`，环境与计时口径自动记录在结果中。
- 下一步：审阅本任务 PR，由用户合并；T03 接续 profile 与强 baseline，不将本次开发计时当作优化结果。

## 2026-10-23  PR #10 修复计时、缓存与 hidden 研究记录
- 做了什么：性能输入预置、循环内仅排队 run/事件/输出快照与清 L2，stop 后再同步；设备预热 200 ms，新增 stream_escape 与空调用校准。性能每次 FP64/4-ULP 筛查，随机 3 次加最后一次精确 2-ULP，父进程按源码版本缓存答案并提前生成。
- 做了什么：hidden JSON 保留 seed、逐用例细节及完整报错，只在 feedback 隐藏/截断；子进程运行包不包含 tasks，公开类型移至 qkbench.types，动态 importlib 导入 reference 被拒绝。合同、reference、oracle、fixture 与正确性阶段 2-ULP 不变。
- 结果/数字：完整 CUDA 可用测试 210 passed（`results/t02-review/pytest-final.log`）；长报错保存补测通过（`results/t02-review/raw-error-regression.log`）；四 baseline × C1/C2 × dev/hidden 共 16 组、260 个用例通过（`results/t02-review/matrix.json`）。
- 结果/数字：干净代码提交 eb3b5dc 的 C2 dev CLI 总耗时 20.94 秒（缓存命中），24 用例及两组各 60 次稳态全部通过；首次建缓存的评测内部耗时 29.85 秒，不含 Python 启动。环境、原始样本、校准值及路径由结果自动汇总至 `results/t02-review/acceptance.json`。
- 问题与决定：results/.cache 也只供研究者，不能置于 agent 可读目录；GPU 预热排除初始升频干扰，稳态墙钟逐调用指标为 null；PyTorch/CPU 兜底政策、memory.py 接线与更多未见 shape 记录在 DECISIONS，留待后续任务。
- 下一步：更新同分支 PR #10，请用户复审；不合并。

## 2026-11-03  T03 H100 完整 sweep 汇总与提交审阅
- 做了什么：修复 Worker batch 显存初始化；接入 GPU 状态/负载预检、按组合即时保存和续跑、筛选及 ETA；优化 M=1 W4 成对读取 GEMV，补齐 H100 操作文档与规则。
- 做了什么：本次取回用户运行的 `d283ec1` 完整 sweep，核验 144/144 次，生成 `reports/c1c2_baselines.md`、48 行 CSV 和 `artifacts/c1c2-h100-full/validation.json`；未重跑完整性能实验。
- 结果/数字：120 次合同性能评测及 24 次 FP16 执行检查通过；288 个快照均为 P0、SM 1980 MHz、显存 2619 MHz、其他计算进程 0、限频原因未活动；评测耗时合计 35.77 分钟。
- 结果/数字：C2 M=1 tuned 31.14 μs（31.01–31.36）、8.33% SOL，相对原 triton_w4 快 5.00×；M=256 仍慢于 int8_expanded。正式原始结果位于 `artifacts/c1c2-h100-full/`。
- 结果/数字：实施阶段本机/H100 完整 pytest 均 256 passed（`artifacts/t03-validation/`）；H100 dev/hidden 20 组、325 用例通过，重复执行跳过全部 20 组（`artifacts/t03-contract-final/`）。
- 问题与决定：未达到 30% SOL；保留 C1 M=1 tuned 与 C2 M=1 torch_fp64 的轮间波动，不剔除观察值；FP16 仅性能参照，所有性能数字只用 H100。
- 下一步：推送同分支并开以 main 为 base 的 PR，等待用户/Claude 审阅，不合并。

## 2026-11-03  T04 参考 agent 与 GPU 兜底诊断
- 做了什么：从最新 main 新建 `feat/reference-agent`；实现固定顺序 Chat Completions 循环、预算/费用、dev 最佳选择与一次 hidden；模型仅接收公开规格和 harness feedback，工作目录不含 results/缓存，SSH 子进程去除 API key。
- 做了什么：接入计时外 profiler 的 `custom_kernel` 诊断及常见 CPU 兜底检测；补题面 H100/Triton 3.4.0 和 GPU 库政策，添加 `docs/agent.md` 与 DECISIONS；未改合同、reference、oracle、fixtures 或容差。
- 结果/数字：最终本机完整测试 281 passed（`artifacts/t04-validation/pytest-final.log`），新增 API 选项的离线 agent 回归 14 passed；假模型真实 CPU harness 流程覆盖编译错误后修复、dev/hidden、费用及信息边界，另有 mock Chat Completions 与 CLI 验证。
- 结果/数字：H100 诊断测试 10 passed；干净快照 `0b91ebc` 的假模型端到端运行通过 2 次 dev + 1 次 hidden（55 用例、6 workload），选择第 2 轮，库/内联 Triton/hidden 的 custom_kernel 分别为 false/true/true（`results/agent_runs/20261103T093626-f6174b40/`、`artifacts/t04-validation/h100-validation.json`）。这是预置 baseline 回复的流程验证，不是模型能力实验。
- 问题与决定：修复 NumPy 初始化误报；自写 kernel 按声明符号占 GPU kernel 时间 >50% 判断，未知记 null；H100 上补获“满载但进程不可见”，已新增利用率预检（20 项 mock 回归通过）。T04 原 4060 性能验收按用户要求改为 H100。
- 真实验收：用户提供 key 后，干净快照 `0a5f88a`（tag `exp/c2-agent-pilot-1`）上用 deepseek-flash/non-thinking、I0/standard 在 H100 跑三次 C2；均 3 轮，正确候选 0/3，最终 SOL 均 null，无 best 所以不跑 hidden；第三次末轮接口适配器报 TypeError，原因未确认（`artifacts/t04-deepseek/summary.json`）。
- 用量/费用：三次分别 85,852 / 101,363 / null token，保守估算 $0.031948 / $0.053934 / null；完整两次平均 93,607.5 token、$0.042941，三次完整均值为 null。第三次已知 56,044 token、$0.033178，但缺末次 usage；费用采用峰时未缓存价，非实际账单。64k 为响应后停止阈值，单请求可超出。
- 失败分析：9 轮中 build_error 1、numerical_mismatch 3、code_extraction 4、model_error 1；三个候选均通过 24/24 小型 dev 后在两组大 workload 失败，custom_kernel=true；主要可见问题是 tl.dot 的 int32 输入不支持、多代码块/截断输出及大 shape 数值不符，不改 agent 提高分数。
- 边界记录：先前默认 thinking 请求约 656 秒后接口失败（用量未知），另有 9-token 非思考连通性探测，均未混入三次正式统计；没有隐瞒失败或把 null 计成零。原始轨迹/评测在 `results/agent_runs/20261103T100600-91e624f4/`、`20261103T100709-194d766d/`、`20261103T100920-bf92c46e/`。
- 下一步：更新 PR #12 等待用户/Claude 审阅，不合并；后续可单独诊断大 workload 的量化舍入问题及 API 响应解析异常。

## 2026-11-03  T04b agent 协议修正与 A8 舍入压力用例
- 做了什么：按用户确认合并 PR #12，以最新 main 为基线在 `fix/agent-protocol` 实现增量修正；选取最后一个完整接口代码块，多块仅记 format_note，反馈具体提取失败原因及 finish_reason=length 的截断位置。
- 做了什么：保留可选 token_budget，默认 None；默认 8 轮/1800 秒及可选美元费用阈值，缺失 usage 记未知并继续；补充 thinking=enabled 配置、脱敏响应结构错误及假模型回归。
- 做了什么：C2 dev/hidden 各追加 M=64、N=64、K=4096 的 dynamic_a8/a8_tie 用例；每行 4095 个量化商接近 ±63.5，正重构权重避免误差抵消，完整 reference 期望值经独立 oracle 抽取 2 行×4 列、完整 K 核对。
- 结果/数字：本机完整回归 302 passed（`artifacts/t04b/pytest-full.log`）；最后恢复可选 token 参数等协议细节后，最终 agent 回归 31 passed（`artifacts/t04b/agent-tests-final.log`）。本机压力/mutation/原版对照 9 passed。
- 结果/数字：H100 0 号卡启动前显存/利用率均 0、无计算进程，负载预检通过；torch 2.8.0/Triton 3.4.0 上 7 passed，原版 tuned 25/25 dev、8/8 hidden 通过，新用例最大误差均 0 ULP（`artifacts/t04b/h100-tests-final.log`、`h100-summary.json`、`h100-results/`）。
- 结果/数字：只将量化商替换为 `/`、将全部量化除法替换为 `/` 两种变体，本机与 H100 都在新增 dev 用例报 numerical_mismatch，最大 259,585 ULP；未变动原 baseline，合同/reference/oracle/2-ULP 容差不变。
- 结果/数字：两个 seed 下全部 130 个原有 C1/C2 dev/hidden 用例的名称、标签、输入、权重及期望值逐字节一致（`artifacts/t04b/existing-cases-unchanged.json`）；旧试跑 4 条提取失败回复的离线回放有 2 条可提取完整候选，没有重评或改写旧成绩（`historical-extraction-replay.json`）。
- 问题与决定：首次 H100 测试因输出父目录缺失而有 4 项准备错误，补建并重新检查空闲后通过；不修改共享环境。usage 未知时费用阈值只能依据已知部分判断；本次无真实 API 请求、无性能实验。
- 下一步：推送并创建以 main 为 base 的 T04b PR，等待审阅，不合并。

## 2026-11-03  PR #13 协议提示语言审阅修正
- 做了什么：将 format_note、代码提取失败原因、已知/未知 token 数的截断提示统一为英文，同步测试断言；给人看的文档保持中文。
- 结果/数字：本机 agent 回归 32 passed（`artifacts/t04b/agent-tests-english.log`），包含协议提示仅使用英文字符的断言。
- 问题与决定：仅调整协议文案，不改变提取、预算和评测行为；本次不调用真实 API 或 H100，不修改 PR 描述。
- 下一步：按用户明确授权推送追加提交并直接合并 PR #13，随后清理分支。

## 2026-11-03  英文 agent 题面与 CUDA C++ 工具链（Claude）
- 做了什么：依据合同 v0.1 写出自成一体的英文题面 `c1.md`/`c2.md` 并替换旧中文题面；首轮 prompt 不再附带合同全文；system 提示词同步改写；评测子进程 PATH 加入解释器目录。
- 结果/数字：合同 §12 的全部手算例子及打包字节由 reference 复核一致；H100 上 load_inline 修复前失败（缺 ninja）、修复后编译成功约 35 秒；完整回归见 PR。
- 问题与决定：首轮 DeepSeek 试跑的轨迹由 Claude 复核，第 2 轮失败根因为量化中的近似除法（替换为 `tl.div_rn` 后 30/30 正确），harness 无误。
- 下一步：合并后用 DeepSeek 思考模式在 C2 上跑正式试点 v2（3 次），再加入 ChatGPT 模型对比。

## 2026-11-03  T04c Pilot v2 就绪准备
- 做了什么：从最新 main 新建 feat/pilot-readiness；Session 默认移除 baselines，可信评测显式启用；agent 路径固定关闭，源码 audit_flags 不影响判定或模型反馈，通过且带标记的提交要求人工复查。
- 做了什么：串通 worker、harness、SSH 控制器和 runner 的 candidate/infrastructure/unknown 分类；后两类立即停止运行及批次，不再反馈或调用模型，保留逐轮源码/评测记录并标记 valid_for_analysis=false。
- 做了什么：记录响应 model/system_fingerprint、served_models、不可确定的不可变版本 null 及原因、实际提示词 SHA256；正式 pilot 检查两端干净且 commit 一致，allow-dirty 调试标记 formal=false。
- 做了什么：新增 c2_pilot_v2.json 和顺序批次入口，强制固定设置并记录原文和 GPU 编号；纳入原样的 cuda_naive.py，可显式用 --baselines cuda_naive 选择；补合同试点说明、DECISIONS 和使用文档。
- 结果/数字：最终完整 CPU 回归 297 passed、42 skipped，耗时 182.37 秒（artifacts/t04c/pytest-cpu-final.log）；直接/动态 baseline 导入隔离、可信 baseline、失败后无额外模型调用、hidden 停止、元数据、代码状态和配置覆盖均通过。
- 结果/数字：仅使用本机指定 Python、CUDA_VISIBLE_DEVICES=''、假模型和 mock HTTP/SSH；未请求真实模型 API，未连接 H100。42 项 GPU 测试跳过，包含需要 CUDA/nvcc 的两项新回归，不声称本次验证了 CUDA 执行。
- 问题与决定：同用户绝对路径访问仍需审计和人工复查；批次/整次超时无法定位单次调用时归 unknown；不可变模型版本不以请求别名代替。合同仅新增状态说明，数学正文、reference、oracle、fixtures 和容差未改。
- 下一步：推送本分支并创建以 main 为 base 的 PR，等待审阅，不合并；正式 Pilot v2 另行授权后运行。

## 2026-11-04  PR #16 审阅修复：CI 与异步 CUDA 错误
- 做了什么：在原分支补齐 CI、README、harness 文档及 T02 示例的 --include-baselines；AGENTS 第 8 节要求开 PR/追加提交后等待 CI 结束并确认通过，失败时说明原因。
- 做了什么：五种异步 CUDA 设备错误按 candidate/runtime_error 处理，英文反馈注明归因；停止复用损坏的 worker，保留原始错误，agent 可继续下一轮。OOM 仍为 unknown，并在 gpu_state.on_failure 记录故障时快照和其他计算进程数。
- 结果/数字：完整 CPU 回归 331 passed、42 skipped（269.56 秒，artifacts/t04c-review/pytest-cpu.log）；新增 34 项 mock 回归覆盖五类报错、四个 worker 阶段、后续模型调用及 OOM 快照传递/不可测情形。
- 结果/数字：修正后的 baseline CLI 通过 C2 dev 25/25（artifacts/t04c-review/baseline-cli.log）；仓库 Markdown 链接检查通过。仅 CPU/假模型/mock nvidia-smi，未请求真实模型 API，未连接 H100。
- 问题与决定：核对旧 CI 的 pytest 已通过，失败点是 baseline CLI 漏显式导入开关；本机 CLI 按文档设置 PYTHONPATH=src 后验证通过。DECISIONS 记录异步归因与 OOM 诊断口径。
- 下一步：追加提交并推送到 PR #16，等待新提交的 push 和 pull_request CI 均结束且通过后再回复；PR 描述不改，不合并。

## 2026-11-04  Pilot v2 单轮连通性测试停止
- 做了什么：将 main 更新至 975e3a5，按 hpc.md 同步 H100 并核对两端干净、commit 一致；单次检查选用无进程、0 MiB、0% 利用率的 H100 0 号卡。
- 做了什么：使用独立 connectivity 配置（仅修改 pilot_id、runs=1、rounds=1）请求 DeepSeek 思考模式；测试明确排除于正式试点统计。
- 结果/数字：98.48 秒后停止；served model=deepseek-flash，输入 2,532、输出 16,384、总计 18,916 token，按配置估算 $0.0204204；summary/trajectory 核对通过（artifacts/pilot_v2/connectivity-check.json）。
- 问题与决定：全部输出 token 为 reasoning_tokens，finish_reason=length、正文为空；按现有规则记录 model_error/infrastructure、valid_for_analysis=false，没有候选代码，未进入 H100 评测。原始记录：artifacts/pilot_v2/connectivity/20261104T040118-99dea557/。
- 下一步：按用户要求停止，不启动 3 次批次，不重试；需先解决思考耗尽输出额度，再做单轮验证。报告、tag 和 PR 留待正式批次完成后。

## 2026-11-04  Pilot v2 思考额度与截断协议修正
- 做了什么：核对 DeepSeek 官方 Chat Completions、思考模式和价格文档，在 DECISIONS 记录链接与查阅日期；max_tokens 从 16384 改为 65536，不发送思考档位或预算参数，保留供应商默认行为。
- 做了什么：finish_reason=length 且空正文或无完整候选时归 truncated_no_code/candidate，英文反馈后继续下一轮；HTTP、超时及畸形响应仍停止。逐轮及汇总增加 reasoning_tokens/answer_tokens，保留原始 usage，缺失记 null，思考不重复计费。
- 结果/数字：最终完整 CPU 回归 358 passed、42 skipped，203.73 秒（artifacts/pilot_v2/protocol-fix/pytest-cpu.log）；CPU baseline C2 dev 25/25、仓库文档链接检查通过。新增 27 个用例覆盖截断恢复、批次继续、API 故障停止、用量及费用边界。
- 问题与决定：满输出按旧样本外推约 394 秒/轮；8 轮加 dev 评测可能超过一小时，seconds_per_run 改 5400。首轮满输出估算 $0.07940，8 轮思考占 90% 时约 $0.690，极长正文累计时可达 $1.186（均未含反馈增长）；$1 软上限不变，不认定会经常超支。
- 下一步：连同先前未提交 LOG 开以 main 为 base 的 PR，等待 CI 通过与审阅合并；本次未调用真实模型 API 或 H100。合并后按新上限单轮验证，核对思考/回答 token、耗时、费用和 H100 评测，正常再启动 3 次后台批次。

## 2026-11-04  Pilot v2 连通性通过并启动正式批次
- 做了什么：核对最新 main=f3920ee，两端干净且 commit 一致；按 hpc.md 同步，单次空闲检查选择 H100 0 号卡（无进程、显存 0 MiB、利用率 0%）。
- 结果/数字：单轮连通性 20261104T064936-4eedcbf7 正常返回，思考 57,751、回答 3,215、输入 2,532 token，总耗时 364.52 秒，估算 $0.0739188；dev 25/25、hidden 8/8 及各 2 个 workload 通过，failure_source=null、audit_flags=[]。结果在 artifacts/pilot_v2/connectivity-post17/，明确排除于正式试点统计。
- 做了什么：按原 pilot 配置用本机 nohup 独立会话启动 3 次顺序运行，GPU 0，每次 8 轮/5400 秒/$1 软上限，额外 hidden 最多 600 秒；PID 192267，日志 artifacts/pilot_v2/batch.log，结果 artifacts/pilot_v2/runs/，首个 run_id=20261104T065953-d58ef6f9。
- 问题与决定：首次后台启动在 runner 执行前退出，日志为空且无运行目录；确认无进程后改为独立会话启动，父启动器退出后已确认存活。启动信息在 artifacts/pilot_v2/batch-launch.json；此后结束会话，不等待批次完成。
- 下一步：用户通知完成后回收 H100 原始评测，写一页以内 reports/c2_pilot_v2.md、打 exp/c2-pilot-v2 tag、开 PR 不合并。本条暂存 artifacts，批次结束后再追加到 docs/LOG.md，避免运行中 dirty 检查拒绝后续运行。

## 2026-11-04  Pilot v2 共享 GPU 占用导致整批停止
- 做了什么：收到用户报错后核对 batch.log、summary、3 轮 trajectory 与主机 PID，回收 H100 原始评测；确认 PID 192267 已退出，第 2、3 次运行未启动。
- 结果/数字：第 1 次运行 20261104T065953-d58ef6f9 的前两轮 dev 均通过，第 3 轮 API 正常返回后，GPU 预检发现其他计算进程 1 个、利用率 72%，在候选评测前拒绝；stop_reason/failure_source=infrastructure、failure_category=harness_error、valid_for_analysis=false，未运行 hidden。
- 结果/数字：此次尝试 3 轮、548.67 秒，思考 83,966、回答 9,157、总计 112,188 token，按配置估算 $0.1174671；原始数据在 artifacts/pilot_v2/runs/20261104T065953-d58ef6f9/，失败轮源码保留，feedback=null，没有后续模型调用。
- 问题与决定：整次尝试排除于正式成绩，不能把它算成候选失败。15:42 北京时间单次检查 0 号卡已无进程、0 MiB、0%（artifacts/pilot_v2/gpu0-after-stop.json）；无法据此追认先前占用进程的身份，也未发现当前遗留进程。
- 下一步：遵守既定规则，不自动重试或中途恢复；待用户决定重跑时重新检查空闲卡并整次重新开始。此次仅记录和归档，不改实验代码、配置或原始结果。

## 2026-11-04  Pilot v2 每次选卡、有限等待与干扰计时标记
- 做了什么：pilot 增加 gpus=0–7、max_gpu_wait_seconds=7200，--gpu 改为可选单卡限制；每次 dev/hidden 用 nvidia-smi 选择无进程、0% 利用率、≤16 MiB 的首张卡，无卡每 300 秒只查询，候选执行前抢占回到同一有限等待额度。
- 做了什么：逐轮及 final 记录实际 GPU、前后快照和 gpu_wait_seconds，汇总区分墙钟/有效运行时间并累计 hidden 等待；等待不消耗搜索和评测超时。等待到期、SSH/query/harness 等故障仍停止整批。
- 做了什么：结束快照有其他计算进程则 measurement_contended=true，汇总计数；正确性和 agent feedback 不变，研究者 SOL 分数排除，保留原始比例/样本，不自动重评；不可观测的结束快照也不采用计时。
- 结果/数字：最终完整 CPU 回归 391 passed、42 skipped，215.54 秒（artifacts/pilot_v2/gpu-availability/pytest-cpu.log）；C2 baseline dev 25/25、文档链接检查通过。新增 33 个 mock 用例覆盖选卡顺序、轮间换卡、等待/时限、单卡覆盖、抢占竞态、干扰与反馈保持。
- 问题与决定：DECISIONS 记录接续仅为后备方案，本次不实现；之前作废尝试仍排除。恢复能力、GPU 预留/锁、自动重评均未加入，5400 秒、8 轮和每次 $1 软上限不变。
- 下一步：按用户明确授权开 PR，等 push/pull_request CI 都通过后直接合并；同步干净 main 到 H100、跳过连通性测试，重新 nohup 启动完整 3 次批次。墙钟耗时需在有效运行时间上加实际等待；启动后结束 session，结果报告留到批次完成后。

## 2026-11-04  PR #18 合并后重启 Pilot v2
- 做了什么：push/pull_request CI 均通过后按用户授权合并 PR #18；本机与 H100 同为干净 commit 27d6bcf。未再做连通性测试，启动前只读查询显示 0–7 号卡当时均被占用，由新控制器在实际评测前选卡或有限等待。
- 结果/数字：nohup 独立会话启动完整 3 次新批次，PID 200889，首个 run_id=20261104T093306-c9743b74；父启动器退出后已确认存活。日志 artifacts/pilot_v2/batch.log，结果 artifacts/pilot_v2/runs-restart/，元数据 artifacts/pilot_v2/batch-launch.json。
- 问题与决定：旧尝试 20261104T065953-d58ef6f9 继续作废、不计成绩；其原始结果保留在 artifacts/pilot_v2/runs/，旧批次日志/启动信息归档为 batch-interrupted-20261104T065953-d58ef6f9*。每次 $1 软上限不变，有效运行约 2–5 小时，另加每次评测最多 7200 秒等待。
- 下一步：保持电脑开机、不休眠，等用户通知完成后回收结果、写 reports/c2_pilot_v2.md、标记 exp/c2-pilot-v2 并开报告 PR。运行期间保持仓库干净，本条在传输修复会话并入 docs/LOG.md。

## 2026-11-04  Pilot v2 第一次重启被 API 读取中断
- 做了什么：核对后台进程、trajectory 和 summary，确认 17:48 北京时间批次已停止，未自动重启。
- 结果/数字：20261104T093306-c9743b74 前 4 轮 dev 均通过，GPU 0；第 3 轮等卡 306.29 秒后成功，无 measurement_contended。第 5 轮 API IncompleteRead，failure_source=infrastructure，整次 valid_for_analysis=false，第 2/3 次未启动；结果 artifacts/pilot_v2/runs-restart/。
- 问题与决定：非流式长思考请求经过本机代理，连接长时间静默是合理怀疑，现有记录不能确认由哪一端切断。已知费用 $0.1084764，失败请求用量未知；不能将其计为零或当成候选失败。
- 下一步：按用户授权改流式传输，有限重试相同请求，单独记录失败费用；CI 通过后合并，保留作废记录，重新启动完整批次。

## 2026-11-04  Pilot v2 流式传输、尝试记录与自主恢复
- 做了什么：按 DeepSeek 官方格式累积正文/思考及最终 usage，完整回复前网络中断最多重试两次，退避 30/120 秒；HTTP/格式错误不重试，失败片段不进模型对话或评测，不占轮数。
- 做了什么：每次尝试即时记录 requests.jsonl，汇总保留已知费用和未知失败费用提示；AGENTS 写入用户批准的自主处理范围，后台监督执行累计最多 3 次重启及 $5 总预算。
- 结果/数字：流式/agent 关键回归 79 passed（artifacts/pilot_v2/streaming-fix/pytest-stream.log），CPU C2 baseline dev 25/25、文档链接通过；完整 CPU 回归及 CI 在提交后继续确认，最终证据保留在同一 artifacts 目录。
- 问题与决定：历史已知 $0.3202827 加旧失败请求预留 $0.393216，保守历史费用 $0.7134987；本次将使用第 2 次重启额度。每次 8 轮/5400 秒/$1、模型参数、提示词、反馈及 harness 不变，接续仍不实现。
- 下一步：完成 mock/CPU 与 CI 验证后按授权合并，同步干净 commit 到 H100，nohup 启动带监督的完整三次批次，不重复连通性测试。

## 2026-11-05  Pilot v2 空正文原因调查
- 做了什么：核对两份空正文记录、重建请求、审查流式累积与停止路径，并查阅 DeepSeek 官方文档及官方仓库用户问题 #1673/#1680；没有调用付费 API、操作 H100 或启动批次。
- 结果/数字：两次均 finish_reason=stop，输出/思考分别 2772/2772、12013/12013，回答 token=0，API 耗时 16.08/60.59 秒；22 次完整流式回复中出现 2 次。12 项离线 SSE 模拟通过，思考文本均无完整候选；证据 artifacts/pilot_v2/empty-response-investigation/。
- 问题与决定：最符合证据的是 API/模型在正文前提前结束；未发现解析器清空正文。完整返回不触发传输重试，之后 runner 空正文检查使运行作废。原始 SSE、响应 id 和具体结束方式未记录，无法进一步确认供应商内部原因；外部用户报告只能作为旁证。
- 下一步：保留现有实验口径；如修复先补异常诊断，再明确是否将完整空回复纳入原请求重试。累计重启额度已用完，本次不追加运行；调查说明见上述目录 diagnosis.md。

## 2026-11-04  PR #19 合并后启动流式 Pilot v2
- 做了什么：push/PR CI 均通过（完整回归 415 passed、42 skipped），按授权合并 PR #19；本机与 H100 均为干净 commit 8bb0019。不重复连通性测试，nohup 独立会话启动完整三次批次和监督入口。
- 结果/数字：PID 207354（启动器退出后确认存活）；首个 run_id=20261104T110633-7c95391e；日志 artifacts/pilot_v2/batch.log；结果 artifacts/pilot_v2/runs-streaming/；实时监督状态见该目录 supervision.json。历史已知费用 $0.3202827、一次未知失败预留 $0.393216，历史保守费用 $0.7134987。
- 问题与决定：本次累计第 2 次整批重启，最多 3 次；每次尝试前检查 $5 总预算，未知费用保留预留。每次 8 轮/5400 秒/$1 软上限及 hidden 600 秒保持不变，GPU 等待另计。自动审批拒绝带 --delete 的同步，已改为不删除远端文件的 rsync，随后确认 commit 和干净状态。
- 下一步：监督器在授权范围内处理基础设施失败；运行中故障记录在 runs-streaming/LOG.md，结束后与本条并入 docs/LOG.md，再收集结果写报告。此次不改运行中的源码。

## 2026-11-05  Pilot v2 已用完重启额度与补做第 3 次的授权
- 结果/数字：第 2 次整批重启在 run 20261104T110633-7c95391e 第 3 轮因 stop 空正文失败；监督器自动启动第 3 次整批重启。该批前两次独立运行均完成 8 轮且 hidden 通过，最终 SOL 分别 8.4472%、7.9981%，无计时干扰；结果 artifacts/pilot_v2/runs-streaming/restart-3/。
- 问题与决定：第 3 次独立运行 20261104T121556-8038f760 在第 3 轮再次出现 stop 空正文，于 11-04 20:26 北京时间停止，监督状态 restarts_exhausted；没有再次启动。已知历史估费 $1.1626224，两次未知费用预留后保守上界 $1.9490544。
- 做了什么：用户 11-05 授权补全诊断后重新进行第 3 次；保留前两次有效结果，单独重做失败的第 3 次，从初始对话开始。旧作废结果及监督历史保留，不重置整批重启计数。
- 下一步：诊断改动按传输/日志修复范围开 PR、CI 通过后合并；同步相同干净 commit，nohup 启动单次运行并继续约束总预算 $5。

## 2026-11-05  为流式空正文保留可回放的传输证据
- 做了什么：逐尝试保存无请求头的请求正文和解析器实际读取的 SSE 字节，记录响应 id、白名单 HTTP 头、事件/正文/思考增量数及 done/eof/transport_error；连接异常的 partial 字节也保留，已知密钥脱敏。
- 做了什么：记录最终块后被接受的连接异常，保持原有回复、重试和失败分类；增加 --pilot-run 3 入口，保持原配置和编号，从头执行一次，费用预留/结算持久化到 budget.json。
- 问题与决定：收到 [DONE] 后沿用立即返回，不额外读取尾随空行；原始字节记录限定为实际读取部分。诊断不进入 agent 上下文，不将思考文本当作候选，不扩展空正文重试规则。
- 结果/数字：完整 CPU 回归 426 passed、42 skipped，184.44 秒；新增诊断/单次运行测试 11 passed，文档链接检查通过，日志位于 artifacts/pilot_v2/stream-diagnostics/。本机 CPU 测试限定 OMP/BLAS/MKL 为单线程，不涉及正式 H100 计时设置。
- 下一步：完成单元测试与 CI 后合并并启动；测试证据保存 artifacts/pilot_v2/stream-diagnostics/，正式结果另用新目录。

## 2026-11-05  PR #20 合并后单独重做 Pilot v2 第 3 次
- 做了什么：诊断/日志修复 CI 通过后按授权合并 PR #20；本机与 H100 为干净 commit f06316e，同步采用不删除远端文件的 rsync。保留前两次有效结果，仅通过 --pilot-run 3 从初始对话重做第 3 次，没有连通性测试或额外整批重启。
- 结果/数字：nohup 独立会话 PID 224385（启动器退出后确认存活）；run_id=20261104T165244-fa5ed157；日志 artifacts/pilot_v2/batch.log，结果 artifacts/pilot_v2/run3-diagnostics/，每次请求的原始 SSE 和正文保存在各 run 的 streams/；已确认第 1 轮 SSE 持续写入且包含响应 id。前两次结果 commit=8bb0019，run_id=20261104T112150-efcb7c2a、20261104T115318-d4516195。
- 问题与决定：全局历史费用保守上界 $1.9490544，继续以 $5 为总上限；每次 8 轮/5400 秒/$1、hidden 最多 600 秒及选卡等待保持不变。原 3 次整批重启计数未清零；本次新授权只执行这一次。budget.json 逐尝试保存预留/结算。
- 下一步：保持电脑开机、不休眠。完成后读取 summary 与原始流；若再为空正文，用响应 ID、增量计数和结束方式定位。运行中保持源码干净，结果收集时将本条并入 docs/LOG.md。

## 2026-11-05  核实 Pilot v2 第三次运行完成
- 做了什么：检查后台进程、第三次运行 summary/trajectory 和 8 次请求的流式诊断，并核对保留的前两次结果。
- 结果/数字：第 3 次于北京时间 01:14:55 完成，8 轮，hidden 通过，SOL 0.04724119883775063，费用 $0.2308206；耗时 1328.392 秒（GPU 等待 309.436 秒）；结果 artifacts/pilot_v2/run3-diagnostics/20261104T165244-fa5ed157/summary.json。
- 问题与决定：8 次请求全部正常结束并有正文、usage 和 response ID，无重试、无测量争用；本次未复现空正文，不能据此确定旧故障根因。前两次有效结果保留，三次最终均通过 hidden。
- 结果/数字：含历史作废运行及连通性测试，已知累计费用 $1.393443；加两次 usage 未知尝试的保守预留，总费用界 $2.179875，低于 $5。
- 下一步：按原计划整理一页报告、实验 tag 和报告 PR（不合并）；本条及启动记录待随报告并入 docs/LOG.md。

## 2026-11-05  Pilot v2 结果汇总与报告
- 做了什么：写一页 reports/c2_pilot_v2.md，按用户授权保留两次完成结果及单独重做的第 3 次；补入运行期间暂存的启动/完成 LOG，不修改原始 summary、监督历史或实验代码。
- 结果/数字：第 1 次 artifacts/pilot_v2/runs-streaming/restart-3/20261104T112150-efcb7c2a/，第 2 次同根目录 20261104T115318-d4516195/；源码 8bb001963ef464bf58c7585d84be4b826a4b3223。第 3 次 artifacts/pilot_v2/run3-diagnostics/20261104T165244-fa5ed157/，源码 f06316e6e6a5caf395c2677f60c03a495bfe890e；三次本机/H100 同 commit 且干净，模型/配置/提示/评测合同相同。
- 结果/数字：三次均 8 轮、round_limit、hidden 8/8 和两个 workload 通过，最佳轮 7/8/8，最终 SOL 8.4472%/7.9981%/4.7241%；有效轮次候选失败 runtime_error 3、build_error 1、numerical_mismatch 4，audit_flags 均空，无需人工复查有效候选。
- 结果/数字：逐份只读回收 H100 原始评测 JSON 共 39 份到 artifacts/pilot_v2/h100/<run_id>/；核对有效运行的 27 份 dev/hidden 结果、60 样本计时、SOL 算式、best.py 与对应轮源码一致。首次连通性未进入 H100，没有远端评测目录，符合本机记录。核对摘要在 artifacts/pilot_v2/report-review/evidence.json。
- 结果/数字：有效运行墙钟 1834.19/1328.52/1328.39 秒，GPU 等待 0/0/309.44 秒，有效时间 1834.19/1328.52/1018.96 秒；所有评测 GPU 0，measurement_contended_count 均 0。最终环境 H100 SXM 80GB、驱动 595.58.03、PyTorch 2.8.0、Triton 3.4.0、NumPy 1.26.4，计时方法由原始 result.json 核对。
- 问题与决定：旧 20261104T121556-8038f760 的 round-1.py 和 round-2.py 有 environment_access（os.environ.setdefault 设置 TORCH_CUDA_ARCH_LIST=9.0）；前者 dev 通过且 requires_manual_review=true，后者 numerical_mismatch、review=false，均已作废。完整位置 artifacts/pilot_v2/runs-streaming/restart-3/20261104T121556-8038f760/，报告保留待人工复查项，不把无审计标记等同于安全证明。
- 问题与决定：历史作废正式运行 4 次，GPU 预检拒绝 1、IncompleteRead 1、stop 空正文 2，均为 infrastructure；另有 1 次作废运行内候选 numerical_mismatch。两次连通性排除，首次 length 空正文仍保留当时原分类。有效运行 1 的一次 IncompleteRead 经 30 秒退避恢复，不算候选轮次失败；运行 3 的 8 次原始流均完整，无重试，不能据此确定旧故障根因。
- 结果/数字：按配置输入 $0.3/M、输出 $1.2/M 逐尝试核算，累计已知估费 $1.393443；两次 usage 未知（旧非流式失败及有效运行 1 的重试前失败）各预留 $0.393216，保守计入 $2.179875，与 budget.json 一致。报告表中运行 1 列已知 token/费用，整次总值仍为 null，未把未知计作零。
- 验证：报告数字逐项对照 evidence.json，三次模型/试点配置和 prompt_hashes 相同；python tools/check_repository.py 通过（35 份 Markdown），git diff --check 通过。仅报告和 LOG 变更，完整 CPU 回归交由 PR CI 执行。
- 下一步：完成文档/数据核验后开以 main 为 base 的报告 PR，等待 CI 通过，打 exp/c2-pilot-v2 标签；报告 PR 留给用户审阅、不合并。本次未调用模型 API、未重新运行 GPU 评测。

## 2026-11-24  T06 第二个 Agent (OpenAI)
- 做了什么：增加 OpenAI API 支持（GPT-6 Luna），provider 分支（DeepSeek temperature/max_tokens/thinking，OpenAI max_completion_tokens/reasoning_effort），修复 runner.py max_completion_tokens 兼容，1 轮 smoke test。
- 结果/数字：本地 CI 全通过（pytest 38、C2 baseline 25/25、repo check pass），smoke test 1 轮 dev 8/8 passed、SOL 7.02%、2.5k/3.4k tokens、$0.002，H100 #2 无抢占。
- 文件路径：PR #22（6 个文件，commit 721bf56），回归测试（commit 80f0cf1），smoke 结果 `results/agent_runs/smoke_gpt6_luna_20261124_185506/`。
- 问题与决定：DeepSeek 请求体逐字节一致（回归测试），OpenAI reasoning_content=None（模型不暴露推理文本），GitHub Actions 配额耗尽改用本地 CI（AGENTS.md §8），.bashrc 旧 key 已清理。
- 下一步：GPT-6 Luna 正式 Pilot（3×8 轮，单次 $0.30 / 总 $1.00），与 DeepSeek Pilot v2 协议一致；FP8 题卡待验证 ml_dtypes、baseline 和数学附录。

## 2026-12-05  按授权适配 GPT-6 Luna 后台监督
- 做了什么：监督入口读取配置中的 pilot_id 和 budget_usd，CLI 接受 Luna；保留既有重启次数、传输重试、基础设施处理及 DeepSeek 费用保护。
- 问题与决定：用户明确批准本次不启用总预算拦截；配置仍记录 $1，单次 $0.30 软上限不变。未启用保护时 cost_bound_usd=null，实际 usage 和费用仍由请求日志记录。
- 结果/数字：离线针对性回归 41 passed；涵盖 Luna CLI、重启耗尽、HTTP 停止及原 DeepSeek 费用保护，未修改合同、checker、题面或反馈。
- 下一步：提交后运行完整本地 CI，同步干净执行副本到 H100，nohup 启动 3×8 轮；PID 和 run_id 写入 artifacts/gpt6_luna_pilot/batch-launch.json，实际启动信息记录于主工作区 LOG。

## 2026-12-05  GPT-6 Luna Pilot 启动预检与监督入口确认
- 做了什么：核对 pilot_id=gpt6_luna_pilot，3 次×8 轮×5400 秒，单次软上限 $0.30、总预算 $1.00；API key 已设置，仅检查存在性，未调用 API。
- 做了什么：保留原工作区未提交内容；从最新 main=30f9099 建立独立副本及 chore/gpt6-luna-pilot-launch 分支，仅提交已批准配置；按 hpc.md 用不删除结果的 rsync 同步 H100。
- 结果/数字：执行副本与 H100 均为干净 commit 3e8e02e；空闲卡 0、1、3–7。证据 artifacts/gpt6_luna_pilot/preflight/provenance.json；元数据 artifacts/gpt6_luna_pilot/batch-launch.json，started_at/PID/first_run_id 均为 null，尚未启动、未产生 batch.log。
- 问题与决定：实际 CLI 为 qkbench.agent；现有监督入口仅接受 DeepSeek Pilot v2 且固定总预算 $5，普通批次无总预算保护。遵守本次“不得改代码”，已请求允许最小监督适配，未启动无预算保护的批次。
- 结果/数字：完整 pytest 440 passed、42 skipped（420.16 秒），CPU baseline C2 dev 25/25；本机 Linux/WSL2、Python 3.11.15、torch 2.13.0、numpy 2.3.5、pytest 9.1.1，证据 artifacts/gpt6_luna_pilot/preflight/。文档检查失败：main 的 docs/DECISIONS.md 引用未跟踪的 research/decision_notes.md；未改动该研究草稿，未运行 GitHub Actions。
- 下一步：确认监督入口适配后继续验证并启动；启动后记录实际 PID、首个 run_id，完成后再收集结果。

## 2026-12-05  按新授权启动 GPT-6 Luna 后台 Pilot
- 做了什么：监督器读取配置中的 pilot_id、budget_usd，CLI 接受 Luna；用户明确允许不启用总预算拦截，配置记录 $1、单次 $0.30 软上限，既有重启次数、基础设施处理及评测协议不变。
- 做了什么：执行副本与 H100 同为干净 commit 015160d；2026-12-05 19:47:34 +08:00 用 nohup 独立会话启动 gpt6_luna_pilot，3×8 轮、每次 5400 秒，C2/standard/I0/H100/hidden once。
- 结果/数字：PID 503128，首个 run_id=20261205T114737-74757b38；父启动器退出后确认进程存活且非僵尸，首个 run_id 已写入 batch.log。元数据 artifacts/gpt6_luna_pilot/batch-launch.json；日志 artifacts/gpt6_luna_pilot/batch.log；结果及监督状态 artifacts/gpt6_luna_pilot/runs/。
- 结果/数字：针对性回归 41 passed；最新提交完整 pytest 451 passed、42 skipped（253.71 秒），CPU baseline 25/25，证据 artifacts/gpt6_luna_pilot/validation/；文档链接检查仍有 main 既有的 research/decision_notes.md 缺失问题。GitHub Actions push/PR 尚在运行，未标记通过。
- 问题与决定：保持主工作区已有修改；运行来自 artifacts/gpt6_luna_pilot/checkout 的 chore/gpt6-luna-pilot-launch 分支，运行中不修改其已跟踪文件；[PR #23](https://github.com/yilin-610-c/quant-bench/pull/23) 保留草稿、不合并。
- 下一步：保持本机开机且不休眠，让既有监督器继续运行；完成后再收集 summary、H100 原始评测与费用，不等待本次批次完成。

## 2026-12-05  GPT-6 Luna Pilot 完成（三次有效运行）
- 做了什么：三次运行全部完成，耗时约 16 分钟（每次 327–350 秒）；回收 H100 原始评测 JSON 到 artifacts/gpt6_luna_pilot/h100/<run_id>/，逐项复核 summary 与原始 workload SOL 一致。
- 结果/数字：三次均 valid_for_analysis=true、formal=true，hidden 8/8、两个 workload 通过；最终 SOL 9.0667% / 7.0645% / 10.4457%，合计费用 $0.0553（单次 $0.015–0.024），无计时干扰、无 GPU 等待；24 个 dev 轮次中仅 1 次 build_error。
- 文件路径：报告 reports/c2_pilot_gpt6_luna.md；结果 artifacts/gpt6_luna_pilot/runs/restart-1/<run_id>/，启动元数据同目录 batch-launch.json，监督状态 runs/supervision.json（status=complete，总预算未强制，符合用户授权）。
- 问题与决定：与 DeepSeek Pilot v2（同协议，commit 8bb0019/f06316e）相比，Luna 以约 1/14 费用、1/4 墙钟取得相当或略高 SOL；两侧各 3 次、单一任务，不能据此宣称模型一般能力。按用户授权未启用总预算拦截。
- 下一步：报告与 LOG 开 PR（docs/gpt6-luna-report），合并后打 exp/gpt6-luna-pilot 标签；PR #23（监督入口适配）等 main 修复失效链接后重跑 CI。

## 2026-12-05  修复 Pilot 收尾的文档与合并问题
- 做了什么：创建研究材料 PR，核验缺失文档的修复；报告保留监督入口日志，准备解决合并时的 LOG 冲突。
- 结果/数字：研究材料的干净副本文档检查 49 个文件通过，额外 CPU 校准测试 16 passed；完整 CPU CI 的提交、环境与最终结果记在对应 PR。
- 问题与决定：报告 SOL 区间下限更正为 7.06%，与三次结果表一致；现有单次重跑入口和实验协议保持原样。
- 下一步：依次审阅研究材料、PR #23 和 Luna 报告；每次纳入最新 main 后验证最新提交。

## 2026-12-05  FP8 草案 v2 技术核验
- 做了什么：固定 DeepGEMM 09e7d8e，CPU 执行原量化辅助函数；独立查表核验 ml_dtypes/RNE、完整有限 BF16 域、下溢和分组见证。
- 结果/数字：65,280 个有限 BF16 模式、6,763,420 个合法缩放组合及 756 个舍入探针对照通过；见 reports/fp8_rule_validation.md 与 artifacts/fp8_rule_validation/results.json。
- 问题与决定：ml_dtypes 默认不饱和；极小组不一定全零；负零须明确定义；449 不是 BF16 可表示值。推荐规则 B + clamp + 有限 BF16 全域，尚未批准。
- 下一步：用户审阅规则建议后更新题卡；正式合同、reference/oracle、GPU baseline 和 T07 均未启动。

## 2026-12-06  T07 第 1 步 FP8 CPU 实现与验收
- 做了什么：增加可选多输出接口、BF16 载荷恢复与位快照、逐字段捕获/检查；实现 FP8 reference、独立整数中点 oracle、fixtures 和独立 NumPy 冒烟解法。
- 结果/数字：完整 CPU pytest 504 passed、42 skipped（新增 FP8 64 项全部通过）；见 artifacts/t07_cpu/pytest.txt。六类 mutation 全部拒绝；65,280 个有限 BF16 模式、6,763,420 个合法缩放组合、756 个舍入探针逐位一致。
- 结果/数字：FP8 dev CLI 30/30、C2 dev CLI 25/25；结果分别位于 artifacts/t07_cpu/fp8_smoke/、artifacts/t07_cpu/c2_smoke/；本地 CI 环境见 artifacts/t07_cpu/environment.json（Python 3.11.15、NumPy 1.26.4、CPU torch 2.11.0、pytest 9.0.2、ml_dtypes 0.5.4）。
- 结果/数字：仓库链接检查通过（53 份 Markdown），git diff --check 通过；19 个文件、543 行新增/修改代码，允许范围核对见 artifacts/t07_cpu/validation.json。
- 问题与决定：合同、C1/C2 实现、旧 checker/feedback/failures、agent 和既有测试断言均未修改；原单输出文件名/key、缓存及计时回归通过。依赖仅安装到项目 venv；延用现有临时目录子进程方案；全程 CPU，无付费 API。
- 下一步：审阅本工作树改动；本次未提交、未开 PR，GPU/性能及 agent 阶段需另行授权。

## 2026-12-06  T07 第 1 步实现与双环境验收
- 做了什么：实现可选多输出 ABI（`static_spec.outputs` / `input_dtypes`）、BF16 的 FP32 载荷与位快照、逐字段捕获与检查；新增 FP8 reference、独立整数中点 oracle、fixtures、task 与 NumPy 冒烟解法；固定 `ml_dtypes==0.5.4` 并接入 CPU CI 与环境记录。
- 结果/数字（Codex 的 CPU 环境，CUDA 禁用）：完整 pytest 504 passed、42 skipped；FP8 dev CLI 30/30；C2 dev CLI 25/25；仓库检查 53 份 Markdown 通过。
- 结果/数字（Claude 复跑，本机 GPU 可见）：pytest 544 passed、2 skipped，总数同为 546。差的 40 项是 CUDA 相关测试在本机实际运行并通过，不是新增或遗漏；**这不表示 FP8 的 GPU 语义或性能已验证**。另跑 FP8 hidden CLI 32/32、C2 CLI 25/25、`tools/check_repository.py` 通过。
- 结果/数字（语义复核）：reference 与独立 oracle 逐位一致；RNE 见证 0x38/0x3a/0xb8/0xba；±2^-10→0x00/0x80；-0→0x80；2^-20→scale 2^-22、编码 0x48；最小 BF16→0。六类 mutation 全部被拒。
- 问题与决定：C1/C2 合同、实现、checker/feedback/failures、agent 与既有测试断言未修改；旧单输出文件名/key、缓存与时序保持不变。
- 更正：此前称 `x.view(np.uint32)` 对非连续数组会失败；实测转置、步长切片、反向、Fortran 序与广播均成功，故不据此改实现。
- 下一步：把本分支更新到最新 main，复跑全套检查后开 T07 PR（base=main），保留给用户最终审阅。

## 2026-12-06  合并前置 PR 并更新 T07 审阅分支
- 做了什么：按用户授权更新描述、解决 LOG 追加冲突，依次合并 PR #24、#23、#25；保留双方所有日志条目。按原始 summary 把 Luna 报告 token 表头改为“总输出（含思考）”，不改实验数字。
- 结果/数字：三个最终提交的本地 pytest 分别 440/451/451 passed，均 42 skipped；C2 dev 均 25/25，链接检查分别 53/53/54 份通过；各自 push 与 pull_request CI 均成功。
- 做了什么：T07 从原基点 b97d7cc rebase 到 main=7e27262；range-diff 确认原实现提交补丁完全一致。前置 PR 验证日志集中在主工作区 artifacts/pr-merge-20261206/，T07 本次复验日志位于其工作树 artifacts/t07_integration/。
- 问题与决定：本次使用 CPU torch 2.11.0、禁用 CUDA，无付费 API 或 GPU 实验；保留旧双环境验收记录，不把既有 CUDA 回归通过解释为 FP8 GPU 已验证。
- 下一步：对本条所在的最终提交执行完整 CPU CI、FP8 dev/hidden 冒烟，实际结果与提交号写入独立 T07 PR；base=main，留给用户最终审阅，不合并 T07。

## 2026-12-06  T08 阶段 A：FP8 GPU ABI 验证（H100）
- 做了什么：新增 `experiments/fp8_gpu/abi_check.py`（commit 85ca502），在 H100 上用 `Session` 直接验证多输出 ABI：单次/不同 shape/batch 往返、BF16 位保真、未写哨兵、异步晚写（双字段、双例、含 `wait_stream` 对照）、显存重放与 C2 smoke。父端期望值用纯 NumPy 独立 oracle，远端环境无需 ml_dtypes。
- 结果/数字：10 项检查全部通过；与独立 oracle 逐位一致；无等待时两例两字段均检出 `stream_escape=True`，对照均为 False；C2 dev GPU 25/25。环境 H100 80GB HBM3（GPU 2）、torch 2.8.0+cu128、numpy 1.26.4；本机 RTX 4060（torch 2.13.0+cu130）复跑同样通过。原始 JSON/日志在 `artifacts/fp8_abi/`（未入库）。
- 结果/数字：首次运行含失败诊断约 3 分钟，干净复跑 61 秒，累计 <5 分钟（预算 ≤0.5 h）。首次启动时 GPU 2 有 42.7 GiB 已分配（0% 利用率，疑为他人瞬时任务），释放后复跑，两轮均通过；阶段 A 只判正确性。
- 问题与决定：修正了初版脚本两处用法错误——batch 的每个 case 必须同 shape（worker 用单一 `static_spec` 分配输出），不同 shape 需独立会话；`measure=False` 时不能使用 `warmup+1 < len(inputs)` 的 batch（会触发下述 harness 边界）。
- 发现（非阻塞，未修）：`harness/timing.py` 的 `Timer.batch` 在 CUDA + `measure=False` + `len(inputs) > warmup+1` 时对 `self.flush`（None）调用 `.zero_()` 抛 `AttributeError`；正式评测只在 `measure=True` 下调用 batch，不影响现有路径。建议后续小修加 `flush is not None` 保护。
- 下一步：阶段 B Triton baseline（dev 30 + hidden 32 逐位一致），再进入阶段 C 测量。

## 2026-12-06  T08 阶段 A 补强与阶段 B 验收
- 做了什么：按审阅意见补强 ABI 证据——worker 内直接断言 BF16 dtype 并回传原始 uint16 位；哨兵改走 `FP8QuantTask.check`；异步改为逐例逐字段严格断言（无等待必须全部检出，有等待必须全部干净）。新增按整数 RNE 的 Triton baseline（每 (row, group) 一个 program，无 float8 隐式转换、无 CPU 运算、无缓存）与 `check_baseline.py`。
- 结果/数字（Claude 独立复跑，H100 GPU 3，torch 2.8.0、Triton 3.4.0、numpy 1.26.4、ml_dtypes 0.5.4，commit 11b12f6，tracked_dirty=false）：阶段 A 14 项全过；bit probe 0 位差，盲区见证 code_level_blind=true、bit_probe_differs=true（差异仅 [[3,1],[3,2]]）；哨兵判 nonfinite；异步逐例逐字段符合预期。阶段 B 见证 9/9、dev 30/30（含 X0→X1→X0 三调用）、hidden 32/32，0 失败，audit_flags 空，用时 225 s。
- 结果/数字（Codex 首轮，numpy 2.2.6）：两套脚本同样全过；差异仅 numpy 版本。
- 问题与决定：`pip install --target` 默认带入 numpy 2.2.6 并遮蔽环境自带 1.26.4；复跑改用 `--no-deps` 装到独立目录，后续远程安装一律 `--no-deps` 并记录实际版本。`Timer.batch` calibration 守卫仍为独立小项，待批准，不阻塞阶段 C。
- 结论：阶段 A/B 验收通过，可进入阶段 C（形状与测量，≤1.5 h 独占卡）。

## 2026-12-06  T08 阶段 C：固定 baseline 与批量 eager 初测
- 做了什么：新增 `experiments/fp8_gpu/measure.py`，固定已验收 Triton，eager 按全部组批量计算；复用 Timer，首调用单列、5 预热、60 样本、每次清 2×L2；补充测量口径与 [报告](../reports/fp8_quant_baselines.md)。
- 结果/数字：测量 commit b325d52，H100 GPU 2；两轮每轮两实现各 9 见证、4 形状及全部 528 调用经正式 checker 逐位通过，无输入修改或 stream escape。原始结果、样本、环境和日志位于 artifacts/t08c/。
- 结果/数字：首轮 Triton 四形状中位数 11.936/6.928/6.480/7.760 μs；相对批量 eager 加速 7.66–15.56×；第二轮原样复跑并完整保留，不选最快轮次。
- 结果/数字：北京时间 21:29:41–21:30:01、21:30:40–21:30:57，脚本合计 33.790 s，失败 0；连同间隔保守计 77 s，C ≤1.5 h、T08 总预算 ≤3 h 内。依赖以 --no-deps 安装到独立用户目录，实际 NumPy 1.26.4、ml_dtypes 0.5.4。
- 问题与决定：M=64 Triton IQR/中位数 2.9%–4.0%；M=1 为 12.3%–30.9%，1×4096 跨轮漂移明显，不宣称稳定性验收通过。bw_sol_ratio 是必要读写量带宽模型，不是 SOL-ExecBench SOL-Score。
- 验证：脚本 CPU 自检通过；最终提交按 cpu.yml 完整回归，证据存 artifacts/t08c/ci/，实际结果写入 PR；不改合同/checker/baseline/正式 GPU 入口/agent/calibration，不启动 T09。
- 下一步：交 Claude 独立审阅初测口径与小形状稳定性；是否追加诊断或制定稳定性门槛由用户决定，不直接合并。

## 2026-12-08  T08 C2 大形状基线表征
- 做了什么：从 63fc3df 增加独立 C2 测量预设，固定四形状、一次完整预览和两轮反向记录。测量提交 2d22471。
- 结果/数字：H100 GPU 2 用时 325.829 秒，记录调用 1,056/1,056 逐位通过，保留 960 个正式样本。原始记录见 artifacts/t08c2/measure.json 和 window.log，逐轮表见 reports/fp8_quant_baselines.md 的 T08 C2 节。
- 问题与决定：M=4096 的 Triton 最小延迟 162.464 / 163.136 µs，单次启动已不足以解释延迟。M=64 的 eager 两轮中位数相差 34.17%，按预注册规则均保留。四个形状均完成。
- 下一步：本轮结果供基线比较和审阅，正式题卡及评分继续沿用现行协议。

## 2026-12-09  修订 T08-C2 本地带宽模型的解释
- 做了什么：按现有样本复核两轮中位数，更新基线报告及任务书的执行结果。
- 结果/数字：4096×8192 的必要流量 101.71 MB，模型时间 30.36 µs，本地模型比值约 18.6%（artifacts/t08c2/measure.json）。
- 问题与决定：每个 program 处理 128 个元素，最大形状共 262,144 个 block；现有延迟数据不足以定位派发、占用或 HBM 瓶颈。
- 下一步：引用本次表征时将实测中位数与本地模型并列。

## 2026-12-08  T09 完成 C2 checker 影子重放
- 做了什么：冻结脚本 15b5e23 后在 H100 卡 2 重放，A 的 925 个逐例判定复现，A/R/D 结果落盘后一次打开 C。
- 结果/数字：48 轮、37 份唯一源码，A/R/D/C 每策均接受 30、数值拒绝 2、执行失败 5。已触发 mutant 漏检 按一次 FP32 除法为 P0 0/55、P1/P2 各 3/55（冻结标量表达式各 2/55，差异仅一项 R 调用）。报告见 reports/c2_checker_comparison.md，原始输出及表格见 artifacts/c2_checker/。
- 问题与决定：M4 最终输出未变，排除于漏检分母。历史 dev 25/25 为 41 轮，两个性能输入通过为 39 轮，六个最终候选各自 hidden 8/8。
- 下一步：供中期材料引用；本次为独立影子结果，正式计分沿用现行协议。

## 2026-12-09  恢复 T09 冻结主表并明确分歧方向
- 做了什么：按冻结 CSV 修订主表，将 M1 一次 FP32 除法列入补充分析；核对逐种子判定、源码 SHA 和历史轮次。
- 结果/数字：P0 漏检 0/55，P1/P2 冻结结果各 2/55、敏感性分析各 3/55（artifacts/c2_checker/{development,confirmation,m1_audit}/mutants.csv）。历史 41 轮 dev 全过，39 轮两个性能输入也过。
- 问题与决定：主集单向分歧率均为 0/30；DeepSeek 第 2 次的第 3、4 轮在 S1 被 P1/P2 额外接受，在 S2 仅被 P2 额外接受。
- 下一步：引用冻结表作为主结果，连同适用输入集和分母报告。

## 2026-12-09  T08/T09 合并与中期材料启动
- 做了什么：复核两项修订的复算输出后，合并 #27（A/B/C）、恢复并解决 #28 与 main 的 LOG/任务书冲突后合并、解掉 C2 分支与 main 的 LOG 冲突后由 Codex 开 #29 并合并。capability：gh pr merge 可用，gh pr create 被权限拒绝。
- 结果/数字：#27 → 760e1db、#28 → b392cdd、#29 → 873cf92，main 上 C2 恰改四个文件。C2 复算 101,711,872 B / 30.36 µs / 18.59% / 262,144 blocks；T09 复算冻结 0/2/2、审计 0/3/3、48 轮中 41 轮 dev 全过、39 轮两性能输入全过。
- 问题与决定：T09 主表按冻结 2/55 呈现，3/55 仅作敏感性分析；0/30 标注为单向分歧率；C2 不称 HBM 流量、不用 5.6 µs 算启动占比。正式评分、workload、kernel 优化不变。
- 下一步：中期报告底稿已写到 汇报材料/2026-12-15_中期报告底稿.md；待用户确认叙述后转幻灯片。

## 2026-12-09  中期定稿前盘点文档与实验
- 做了什么：补齐 README 和 T09 任务书的当前状态，在工作区的 `汇报材料/` 整理实验索引、证据路径及底稿核对项。
- 结果/数字：按历史轨迹和冻结表复算 48 轮、37 份源码、41 轮 dev 全过、39 轮两组性能输入全过，以及 T09 漏检 0/2/2。按计时样本复算 FP8 最大形状两轮中位数为 163.296 / 163.456 µs。
- 问题与决定：把散落的原始实验文件复制到本地归档，按原相对路径对照。现有工作树继续保留。
- 下一步：定稿时用索引对应正文数字、来源和适用范围。

## 2026-12-11  QServe G128 冻结前验证
- 做了什么：在独立研究分支核对真实层打包、H100 原始扩展、四路 oracle、变异和留出容差。
- 结果/数字：三个真实投影，默认流 21/21 正确，非默认流 21/21 复现旧输入；双向事件适配 21/21 正确。留出检出 10/10 个变异实现，合法候选误拒 0/52。见 docs/validation/qserve_pre_freeze_decision.md。
- 问题与决定：历史 fake-quant 输入仍缺，流协议与舍入区间需研究者审核。建议暂缓冻结。
- 下一步：审阅流依赖、允许的舍入行为和首发实测域后，再决定是否实施。

## 2026-12-11  QServe 双任务评测原型与 H100 配对实测
- 做了什么：从 R1 独立开发 Definition、Builder、输入装载、Python/原生 Solution、Checker 和记录；交付两个实际题包。
- 结果/数字：H100 官方与 Triton 各 37/37 通过，12 个真实性能样本有冷热配对；Task 2 CPU 3/3 通过。CPU pytest 526 passed、42 skipped，旧 C2 dev 25/25。见 reports/quantbench/r2.md。
- 问题与决定：修复 CPU mmap 对齐、FP32 标量除法次序与常驻统计的 allocator 填充；原型 Checker 仍有局部漏检。
- 下一步：研究者审阅题面、代表性 workload 和初始 policy；Task 2 GPU 校准另行安排。

## 2026-12-11  R3 两道 QServe 任务与首轮 Pilot 准备
- 做了什么：归档 Gemini 全文与证据，复算 QKV 早乘和组尺度关系，增加两阶段合成、固定通道离群和 ABI 见证。导出两份公开题包。
- 结果/数字：Task 2 官方双核与融合各 9/9，Task 1 官方合成 7/7，CPU 528 通过、42 跳过。见 [R3 实测](../reports/quantbench/r3/results.md)。
- 问题与决定：纠正 Task 2 区间除法符号对应的端点。GEMM 判据沿用 R2；Task 2 策略仅用于 pilot。单卡资源窗口 353 秒。
- 下一步：审阅 [Pilot 配置与执行步骤](../reports/quantbench/r3/pilot.md)，由研究者决定启动时间。

## 2026-12-11  Pilot 前两道公开题包修订
- 做了什么：调整公开 Definition、Builder 和任务正文，从空目录重新导出两道题，逐项检查交付文件、工具与反馈边界。
- 结果/数字：Task 1 共 8 个文件、40 条 workload，Task 2 共 9 个文件、9 条 workload。公开样例与原版逐字节一致，两个 Reference 的语法树相同。见[审阅清单与前后对照](../reports/quantbench/r3/pilot-boundary.md)。
- 问题与决定：现有 Pilot 采用人工交付，第三方成品算子与外部源码的许可范围留待研究者决定。
- 下一步：审阅两份实包及依赖规则后决定是否启动 Pilot。

## 2026-12-11  首轮封闭资源 QServe Agent Pilot
- 做了什么：固定 d377eb2 题包与 Checker，在 a9f1970 上完成两道题、四次 DeepSeek Flash 提交的监督评测。
- 结果/数字：GEMM 首次入选，私有 28/28，冷 L2 0.360×；SiLU 第二次入选，私有 3/3，冷 L2 1.285×。API 估算 $0.157434，H100 累计 302.31 秒。[报告](../reports/quantbench/r4/results.md)
- 问题与决定：三次预检因 GPU 活动在候选执行前中止，保留原始记录并原样重试；按公开性能选择后仅执行入选候选的私有评价。
- 下一步：供研究者审阅本轮候选、资源和失败归因。

## 2026-12-11  R4 提交轨迹归档与新题接入说明
- 做了什么：用实际消息、公开答复、源码和选择记录整理两题四次提交，并梳理现有 Builder、输入生成、政策和基线的接入位置。
- 结果/数字：逐文件核对两份题包和两次反馈，由已有延迟记录复算冷、热几何平均。[R4 轨迹](../reports/quantbench/r4/trajectory.md) · [新题接入说明](../benchmark/adding-a-task.md)
- 问题与决定：GEMM 第二轮没有自述优化动机；SiLU 的降低调用开销目标可以追溯到公开答复。历史成绩沿用 R4 已归档值。
- 下一步：从其他论文的真实实现选取下一道任务，按最小验收接入。

## 2026-12-11  更新 R4 阅读入口

- 做了什么：整理 README、计划、研究者阅读路线和早期文档适用范围。
- 结果：两道现有题目与 R4 实验的固定证据见[阅读指南](../R4-reading.md)。
- 问题与决定：权重与私评原始记录留在本地。
- 下一步：调研其他论文来源的量化任务。
