# M7：固定 Meta workflow 与可信评价

当前仅支持 CPU Mock，真实 API 和 GPU 均不默认执行。Mock 成功不是模型能力成绩。维护的上游切片与 patch 见 [来源说明](../third_party/meta_kernelagent/README.md)。

本地新建用户级环境，安装 [固定依赖](../configs/meta_mock_requirements.lock)。不要安装上游完整 pyproject 的 UI 依赖，也不要改现有量化环境。Agent runtime 使用独立 venv；可信 evaluator 继续使用原有 NumPy/Torch CPU 环境。实际 Python、base prefix、已安装 distribution、配置及源码 hashes 随 run 保存。

```bash
python -m venv .venv-m7
.venv-m7/bin/python -m pip install -r configs/meta_mock_requirements.lock
PYTHONPATH=src python -m c1c2_prototype.meta_integration \
  --agent-runtime .venv-m7 --output artifacts/NEW_M7_RUN
```

需要本地允许非特权 namespace、bubblewrap 与 prlimit；能力不足即失败，不降级为普通 subprocess。coordinator 无网络、凭据、GPU 节点、研究包或结果目录。只读上游/公开任务与自身 workspace 可见。可信 broker 通过单独 Unix socket 接受有界 JSON 源码，不接受 Agent 指向 host 的路径。

原 Meta `generate_kernel → seeds → manager → worker.run → refinement` 真正运行，单 worker、最多七轮、保留 deque history 和首次成功停止。这里只接入 generation/refinement，不是性能 optimization agent。原 test executor 不再调用；可见测试仅供 prompt。所有候选代码在独立 M6 worker 执行，hidden oracle 在 parent。语法错误由已预约的评价归类后进入上游 history；public Candidate class 代替 kernel_function。

Mock factory 显式注入 agent/worker；禁用 dotenv、ambient key、默认 Relay 和静默 fallback。脚本产生语法错误、数值错误和正确 CPU 对照；parent 使用同一 identity 完成最终复核。上游调用、prompt/history、sanitized feedback、source snapshots、原始受限 logs 与账本均留存。编译产物或任意 child 结果不具有正确性 authority。

M7 integration identity 包含上游/patch、adapter、配置、fixture、runtime 和 evaluator；其前缀由 parent 编入 M6 attempt ID，feedback 沿用 M6 身份绑定。账本先于 runtime 检查启动，评价先预约后 import；最多七探索加一最终。进程中断后未知用量继续阻塞，不自动重置或宣称可透明恢复上游搜索。

真实 CPU namespace 测试：

```bash
M6_REAL_ISOLATION=1 M7_REAL_ISOLATION=1 M7_AGENT_RUNTIME="$PWD/.venv-m7" \
  python -m pytest -q
```

普通 CI 的 opt-in namespace 跳过必须与本地实际验收分开。单元测试中的 mock verifier 不等同于这条实际 trusted-evaluator 轨迹。

## H100 准备入口

```bash
PYTHONPATH=src python -m c1c2_prototype.gpu_agent
```

此命令只输出 prepared-only，不导入 Torch/CUDA、不查设备、不 SSH、不分配资源。真正执行需要另行授权和人工审查的前置证据。新 [smoke profile](../configs/h100_agent_smoke_m7.json) 为最多600秒、单卡串行、每 worker 最多120秒；它不是本轮 GPU 授权。

下面是未来 parent-only 调用模板，**本轮未执行**：

```bash
PYTHONPATH=src python -m c1c2_prototype.gpu_agent --execute-gpu \
  --gpu-uuid "$ALLOCATED_GPU_UUID" --allocation-note "$APPROVAL_NOTE" \
  --submission REVIEWED_SOURCE --entrypoint entry:Candidate \
  --fixture PRIVATE_FIXTURE.npz --fixture-metadata PRIVATE_METADATA.json \
  --device-manifest REVIEWED_DEVICE_MANIFEST.json --receipt REVIEWED_PRECONDITIONS.json \
  --ledger PRIVATE_SMOKE_LEDGER.json --attempt c1-smoke --output NEW_C1_OUTPUT
```

fixture metadata 为既有 loader 的 `name/task/calls` 字段。parent 重新计算原 reference/oracle；该 NPZ/targets 不挂载 worker。device manifest 列出一个物理 GPU node、精确 driver libraries 和必要的 runtime mounts。UUID 必须由可信 parent 查询映射到同一个 minor number；不会自动选卡。只绑定 selected node、control 与 UVM，不因 CUDA_VISIBLE_DEVICES 就声称设备级安全。

receipt 必须匹配 `gpu_identity(...)` 的完整 scope，覆盖 device manifest hash，并对 namespace、inputs-only、device mapping、native execution policy、resource limits 提供 `passed_review` 和对应证据文件 hashes；只允许 `known_reviewed_source_only`。它是可信操作者的审查记录，不是自动证明或密码学认证。缺条件即拒绝。未来 Gate 1 必须先在获授权环境完成无候选/已知工具验收，不能用填写布尔值替代。

GPU bootstrap 只接收 W/static，然后逐次当前 activation；H2D 与 Y 预分配在 worker 内，C2 quantization 在 candidate run。同一 buffer 更新与 synchronized completion 已准备代码，尚无 H100 验证。parent 独立判定输出、共享 host 输入、退出和资源边界；device immutability、stage timing、JIT、stream 和 allocation 不能由 child 自报取得正式资格。当前性能反馈保持未测。

资源后查不能确认清理时不结算账本，阻塞后续 GPU 请求。单次失败、timeout 或资源不明即停止，不换卡、reset、轮询或杀未知进程。初始化/JIT/prepare 的完整独立分账、未知 native 资源限制以及多阶段600秒 supervisor 都还需要 H100 Gate 验收；当前 CLI 仅提供逐次 known-source worker 的受控入口，不是完整自动 smoke 调度器。
