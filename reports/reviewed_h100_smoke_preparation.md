# 已审核 Kernel 的 H100 Smoke：只读环境检查与提交包

2026-10-22，北京时间 **12:28:24** 的 GPU 快照。基于本地 `fa64116aaab8b26b5181af4bd232850ee01f448e`。**允许按用户确认的直连方式用卡，不要求 SLURM allocation。** 本轮仅一次有界环境审查（附工具帮助/cgroup 元数据补读）及本地封装；未选卡、未写远端文件、未创建 GPU context/运行 kernel、未调用模型或启动 Agent，没有安装、等待、reset 或终止进程。

## GPU 与环境

可见 8 张 NVIDIA H100 80GB HBM3，均映射到同序号物理设备节点。完整 UUID、设备 major/minor、查询命令与原始 XML 留在 ignored 审计目录；本表仅作脱敏摘要。

| GPU index | 显存 MiB | 利用率 | 列出的计算进程 | 本次观察 |
|---|---:|---:|---|---|
| 0 | 6007 | 8% | 1 | 占用确定；进程名称/归属不可解析 |
| 1 | 3061 | 2% | 1 | 占用确定；进程名称/归属不可解析 |
| 2 | 4 | 0% | 无 | 小额占用来源未核实，不推定空闲 |
| 3 | 4 | 0% | 无 | 小额占用来源未核实，不推定空闲 |
| 4–7 | 各 0 | 各 0% | 无 | 快照未见占用，可供用户选择；未预约，不保证稍后仍空闲 |

compute-process 查询成功；两个已有 PID 在当前 `/proc` 不可见，未读取命令行或环境，未猜测所有者。XML 中各卡 recovery action 为 None、所列 volatile uncorrectable ECC 为 0、row remap pending/failure 为 No；这不是完整设备健康验收。

| 项目 | 实际观察 |
|---|---|
| 驱动 / CUDA | driver 595.58.03；nvidia-smi 报告 CUDA 13.2；Torch 自身 build 是 CUDA 12.8，二者不能混称 |
| Python / 核心包 | Python 3.10.16；NumPy 1.26.4；Torch 2.11.0+cu128；Triton 3.6.0；pytest 9.0.2；真实导入成功，Torch `cuda_initialized=false` |
| 导入来源 | 现有 venv 继承 system site-packages；Torch/Triton 来自 venv，NumPy/pytest 和标准库来自基础环境；解释器为指向基础环境的绝对 symlink。没有清理或替换环境 |
| 工具 | bubblewrap 0.4.0；prlimit/unshare 为 util-linux 2.32.1；已有 NVML 工具及 driver library cache。只读 `--version/--help`，未运行 namespace 探针 |
| 可观察限制 | SSH 进程 AS/DATA/CPU/NPROC/FSIZE/MEMLOCK 为 unlimited，NOFILE=65535。cgroup v1 当前 sshd leaf：memory limit=9223372036854771712、pids.max=3355442、devices=`a *:* rwm`；leaf 为 root 所有、当前账户不可写 |

上述是当前进程/分组观察，不是 per-worker 限额，也不能证明整个系统不存在其他委派。物理 GPU、control/UVM 节点为 0666；不据此宣称未知 native 代码隔离成立。

## 已准备的自包含提交

本地目录 `artifacts/reviewed_h100_smoke_preparation/20261022T042725Z/` 包含：

- `submission_triton_w4/`：9 个文件，入口 `entry:Candidate`；submission SHA256 **`6437dcb30f1dcad5ea4950211ee15ae7d32ceefe08979d352659982cb36aec55`**。
- 原 `triton_w4_candidate.py / triton_w4_kernel.py / int8_ops.py` **逐字节复制未改**；仅加入口 alias、空 package 和原 `UnsupportedBackend` 异常类片段，去掉对完整研究 spec/配置读取的依赖。固定 BM16/BN32/BK128、4 warps、2 stages 和数值算法不变。
- `requirements.lock`、`compile_config.json`、`source_origins.json` 进入 source identity；Python 源码传递闭包已 AST/compile-only 核查。外部执行依赖为标准库、现有 Torch 与 Triton；NumPy 由 bootstrap 使用。运行时二进制/driver 闭包仍待新 namespace 验收，不把路径清单称为实测加载证明。
- 共享 `int8_ops` 整份保留以维持原 hash，包含未被 Triton candidate 调用的 staged helpers；主路径只调用 accumulation bound/A8 quantizer，仍由 tile 内重建消费 packed W4，不因打包而生成完整 W8。
- `trusted_inputs/`：5 份 parent-only fixture，17 次调用经原 CPU reference 和独立 scalar oracle 核对；包括 C1 group replay、C2 A8/tie/零行/replay、paired 小 shape 和换 W 控制。没有执行 candidate。
- `trusted_parent/`：54 个逐字节来源文件，保留现有 Python package（以复用包级 evaluator identity）及所需 contract/config/public ABI；不导出 Git、完整研究仓库或历史 artifacts。**该目录及含 targets 的 trusted_inputs 都不得挂入 candidate namespace。**

`candidate_submission.tar` 和 `prepared_smoke_bundle.tar` 均有独立 SHA256；`submission_identity.json / dependency_closure.json / trusted_parent_sources.json` 记录逐文件 hashes 和来源。没有上传部署。锁文件是可审核的环境要求，不触发 pip 安装；当前 submission CLI 不自动读取其中版本，需由实际 runtime receipt 核实。

## 当前执行入口的具体缺口

1. **已复现的资源查询兼容问题**：`gpu_agent.resource_snapshot()` 请求的 CSV 字段 `minor_number` 被当前 nvidia-smi 拒绝。成功 XML 已提供 UUID/minor/利用率/显存信息，作为本轮快照来源；原失败原样留存。本轮未修改生产代码。下一轮需最小 XML parser 修补及 CPU 回归，不得关闭资源检查。
2. **bubblewrap 参数待验收**：0.4.0 的帮助未列出原命令的 `--disable-userns / --clearenv`；当前命令不能视为工具兼容已验证。不得静默删除安全选项或降级普通 subprocess；现有可行能力/替代工具需单独审查，不在本轮安装。
3. **runtime/设备隔离证据缺失**：解释器 symlink、继承基础环境、driver 路径须在最小只读挂载中实际导入验证；仅把 kernel_bench 映射成 `/opt/runtime` 未证明足够。无网络/隐藏资料/凭据、仅目标设备、无继承 GPU FD 的边界尚未实测。
4. **整轮监督及资源政策**：M7 是逐 worker 入口，不是已验收的600秒全流程 supervisor；复用既有截止/checkpoint/收尾机制仍需小量接线。当前 cgroup 观察没有建立 per-worker host memory/PID/总文件或设备隔离；未知 Agent native 执行仍 BLOCKED。
5. **判定范围**：parent 可独立验 Y、host bytes 和退出/资源；device immutability、stage timing、release 等部分仍是 worker report。Event/allocator/完整 footprint 保持未测，不把这次包或历史 M5 测量追认为新边界验收。

## 下一步命令与停止边界

精确 C1/C2 worker 命令已写入同一准备目录的 **`NEXT_COMMANDS.md`**，复用 `python -m c1c2_prototype.gpu_agent --execute-gpu`，绑定本次独立 submission、parent-only fixture、同一 ledger、profile、设备 manifest 与真实 receipt；所有 GPU/授权/部署路径为显式参数，**没有默认 GPU**。

这些是待独立授权、兼容性修补及真实前置证据满足后的命令模板，**当前没有可立即执行的合格命令**。本轮只给出 `device_manifest.template.json` 与 `future_scope_request.json`，没有生成 passed receipt/执行授权。先让用户从本次观察中选择目标 UUID，并确认范围；再只复查该卡，未知占用或清理失败即停，不自动换卡。

建议下一轮先授权最小能力/兼容性验收，成功后 C1→C2，整轮≤600秒、每 worker≤120秒、单卡串行；可选 paired/换 W fixture 不自动纳入范围。无真实模型、Agent 或性能比较。**本轮已停止远端检查，等待目标 GPU 与执行范围确认。**
