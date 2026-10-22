# 已审核 H100 Smoke：最小执行前修复

2026-10-22。目标由用户指定为 **GPU 7**；**本轮没有查卡、连接 HPC、初始化 CUDA、执行 GPU/Agent 或调用模型 API，也未生成 GPU receipt。** 以 `fa64116aaab8b26b5181af4bd232850ee01f448e` 为起点，分支 `h100-smoke-preflight-fixes`；Draft PR 以 PR #6 的 `milestone-9-api-smoke` 为 base，不合并既有 PR。既有两份准备报告按原文保留。

## 修复内容

1. [gpu_agent](../src/c1c2_prototype/gpu_agent.py) 用 targeted `nvidia-smi -i UUID -q -x` 取代不可用的 CSV `minor_number`。纯 XML parser 检查唯一设备、UUID/H100、minor、MiB/%、XML 中全部类型的进程及第二份计算进程查询；缺失/N/A/格式错误、设备不符或占用均拒绝。保留原始查询/失败记录；维持既有≤64 MiB boundary 条件和阶段入口 0% 要求，不把历史 utilization 当瞬时占用或分配证明。
2. [namespace planner](../src/c1c2_prototype/gpu_namespace.py) 读取当前工具的 `--help/--version`，必需的 user/PID/network namespace 等能力缺失即拒绝，无普通 subprocess fallback。默认 `modern-v1` 仍要求现代安全选项。显式 `known-reviewed-compat-v1` 仅供已审核 source：外层绝对路径 `env -i` 清空环境，不依赖旧版缺失的 `--clearenv`；有 `--disable-userns` 就使用，没有则明确记录**嵌套 user namespace 未禁用**。这不是未知 native GPU sandbox 准入。
3. 修补 runtime 路径：除 `/opt/runtime` 外，只读绑定现有 runtime 与显式 base prefix 的原路径，使绝对 Python symlink/pyvenv.cfg 可解析；拒绝未声明的解释器目标、额外 runtime mount、完整研究仓库/宽泛 home 挂载。driver 文件要求绝对 ELF 路径、明确 NVIDIA soname、无重复目标；GPU 路径必须包含 `libcuda.so.1`，只映射指定物理节点加 control/UVM。JIT/extension cache 定位于临时 `/tmp`。
4. 新 planner hash 进入 GPU evaluation identity，设备 manifest 仍由真实 scoped receipt 绑定；旧 receipt 不自动适用。worker 明确不透传额外 FD。没有修改 bootstrap、candidate 数值算法、contract、oracle 或 2-ULP gate。

**0.4.0 能力证据来自上次已授权的只读 `--help` 归档，本轮未重新访问该主机。** 归档缺少 `--disable-userns / --clearenv`；本机实际为 0.9.0。兼容路径需要明确 policy 及真实操作者前置证据，不因参数可构造就授予执行权限。

## 本轮实际验证

| 验证 | 结果与边界 |
|---|---|
| CPU parser/parent/math 回归 | **101 passed、3 namespace skipped、15 deselected**；未运行 Agent workflow 或故意 kill/hang 测试 |
| namespace 专项 | **39 passed**，其中 **3 项真实本地 CPU namespace**：现代参数、归档0.4参数子集、实际工具能力下的 compat policy |
| namespace 中实际检查 | 自包含 Candidate 可导入但不实例化/prepare；Torch CUDA 未初始化，无 GPU 节点；父环境 canary、隐藏 target/oracle 路径不可见；network namespace 与 parent 不同。未执行 Triton JIT/kernel |
| XML 实际样本 | CPU 解析留存的多卡 XML 中 GPU 7 子树，minor=7；这是派生测试，不是新查询或当前空闲证明 |
| 既有 CPU diagnostic | **122 条：116 pass＋6 个预期 numerical/mutation 拒绝**，所有 controls 符合预期，oracle errors=0 |
| 静态/保全 | 命令模板只做 shell syntax check；源码与提交 hashes 核对，仓库检查。精确提交/CI 状态由 PR 与独立 delivery receipt 核对，不继承旧 CI |

第一次专项 run 的三份假 runtime 因测试 `--basetemp` 放在研究仓库内而被正确拒绝，整轮保留 failed；更换仓库外临时目录后通过。没有放宽挂载规则。最终挂载防护调整后重新执行了上述三项本地 namespace 验证。**未在远端运行 bwrap 0.4.0，也未验证 H100 runtime/driver/device。**

## 提交包与命令

新的 ignored `artifacts/h100_smoke_preflight_fixes/20261022T054558Z/prepared_smoke/` 保存完整 bundle、源码映射及逐文件 hashes。沿用独立的 9 文件 `entry:Candidate` submission，identity **`6437dcb30f1dcad5ea4950211ee15ae7d32ceefe08979d352659982cb36aec55`**；三份计算文件与原已审核版本逐字节一致，Python 依赖闭包为标准库/Torch/Triton，bootstrap 另需 NumPy。环境要求文件进入身份，但不能替代 runtime 实测。

trusted_parent 和含 expected 的 trusted_inputs 与 submission 分开。worker 只获得 public ABI、submission、逐次当前输入；**不挂载 trusted_parent、完整研究仓库或含 targets 的目录**。本轮没有部署远端或安装依赖。

`NEXT_COMMANDS.md` 提供固定用户目标 UUID、实际部署路径参数、Gate 0 与 C1/C2 的完整命令。公开形式如下，**不是本轮授权**：

```bash
# Gate 0：获准连接后，只导入、不映射任何 GPU；按实际工具能力构造命令。
cd "$STAGED/trusted_parent"
H100_PREFLIGHT_REAL_ISOLATION=1 PYTHONPATH="$STAGED/trusted_parent/src" "$HPC_PYTHON" -m pytest -q \
  'tests/test_gpu_preflight.py::test_real_local_namespace_imports_without_cuda_or_gpu_nodes[observed_compat]'

# 只有真实设备/环境证据、执行授权和外层监督齐全后才运行 C1。
PYTHONPATH="$STAGED/trusted_parent/src" "$HPC_PYTHON" -m c1c2_prototype.gpu_agent \
  --execute-gpu --gpu-uuid "$GPU_UUID" --allocation-note "$SCOPE_NOTE" \
  --submission "$STAGED/submission_triton_w4" --entrypoint entry:Candidate \
  --fixture "$STAGED/trusted_inputs/c1.npz" --fixture-metadata "$STAGED/trusted_inputs/c1.json" \
  --device-manifest "$DEVICE_MANIFEST" --receipt "$RECEIPT" \
  --ledger "$LEDGER" --attempt reviewed-c1-0 --output "$STAGED/output/c1" \
  --profile "$STAGED/trusted_parent/configs/h100_agent_smoke_m7.json"
```

C1 完整通过后，C2 只替换 fixture/metadata 为 `c2.npz/c2.json`、attempt 为 `reviewed-c2-0`、output 为 `output/c2`，保持同一固定 UUID、source/profile/适用 receipt 与 ledger。预期 C1 3 次、C2 5 次调用；每份 `result.json` 的 correctness=`pass` 且 execution_valid=`true`，原始输出、资源前后记录、退出与账本齐全。数值 pass 与 release/资源/退出有效性分开；性能仍未测。

## Gates 与尚缺项目

| Gate | 停止条件 |
|---|---|
| 0：无 CUDA namespace/import | 必需选项不支持、挂载/导入失败、泄漏 canary/环境、网络未隔离；不得降级。CPU 成功不是 GPU receipt |
| 1：GPU7 的设备/driver/资源 | 另行授权后只复查目标卡；UUID/minor/映射不符、未知占用、driver 闭包/政策/资源证据缺失即停。直连许可有效，不要求 SLURM |
| 2：已审核 C1→C2 | 缺真实 receipt、source/identity 不符、输入修改、非 finite/shape/dtype/2-ULP 失败、任何执行错误或预算不足即停，不放宽 gate |
| 3：收尾/账本 | release、进程退出或同卡资源无法核实则不算完整成功；清理未知保留 reserved、阻塞后续，不换卡/重置/杀未知进程 |

仍需真实验收：远端 bwrap/namespace、绝对 runtime/driver 挂载、设备限制、device immutability、异常清理、资源计账；未知 stream/Event、allocator 与完整 footprint 保持未测。**M7 逐 worker 的120秒 timeout/600秒剩余量检查仍不是整轮硬截止 supervisor**；外层 deadline/checkpoint/收尾接线及验收还需复用既有 M4/M5 机制完成，不能把本轮命令称为四 Gate 一键执行器。

下一步先请用户 review 本 PR，并独立确认是否允许在 GPU7 上采用上述**已审核源码限定**的 compat policy（接受旧版未禁嵌套 user namespace 的限制）。再批准连接范围及整轮/每 worker 时长；建议单卡串行≤600秒、worker≤120秒，先环境能力与监督验收，条件齐全才 C1→C2。无模型/Agent/性能比较。未知 Agent GPU 与真实 Pilot **仍 NO-GO**。
