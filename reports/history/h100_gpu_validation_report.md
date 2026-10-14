> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](../../provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# H100 单卡正确性验证报告

日期：2026-10-14。状态：**GPU correctness 已在所列 cases 验证；exploratory，非正式 benchmark 成绩**。

## 1. 实际结果

此前无空闲卡的阻塞记录已保留为 [历史报告](../../provenance/archives.md)。本轮采用远端后台守候：每 60 秒查询，最多 24 小时；同一 H100 连续两次无计算进程、显存不超过 64 MiB、利用率为 0% 后选定 UUID，CUDA 初始化前再检查。metadata 无法解析时不视为空闲；连续三次查询错误则停止。守候进程通过同账户文件锁避免本工具重复启动；它不是调度器预约，也不能阻止其他用户稍后占用 GPU。

北京时间 **20:24:01–20:26:34**，在 GPU 4（`<GPU_UUID>`）完成串行验证。整个执行与原始汇总阶段约 153 秒，包括加载、CPU oracle、同步和后处理，**不是 GPU latency 或性能测量**，未超过约 30 分钟预算。

- 真实 CUDA 基础检查通过：单卡可见性、设备 UUID、nearest-even rounding、FP64 GEMM 与同步。
- **43 条正向记录、47 次调用通过**：原有三个 smoke cases、37 个 diagnostics、三个多调用生命周期实例。
- 另有 **1 条预期的 run_error**：故意在 CUDA candidate run 后抛出异常，验证错误分类与 release；其 correctness 为 `not_measured`，不冒充 numerical pass。
- 44 条记录均报告 release 完成；未发现 canonical W 或当前 activation mutation。
- 928 个正向输出元素中，**922 个为 0 ULP、5 个为 1 ULP、1 个为 2 ULP**。最大绝对误差 `0.000244140625`。固定 **2-ULP** gate 未改变。
- 后台进程已退出；执行后的 GPU 4 查询返回 **0 MiB、0%**，计算进程列表中无该卡。此观察不等于完整内存合规证明。

[最终汇总](../../provenance/archives.md) 是对留存输出的 CPU-only 复核；原始监控状态和错误日志未覆盖。

## 2. 实际硬件与软件

| 项目 | H100 实际环境 | 既有本地 CPU 环境 |
|---|---|---|
| 节点 / GPU | <COMPUTE_NODE> / H100 80GB HBM3，compute capability 9.0 | GPU 访问受 OS 阻止 |
| NVIDIA driver | 595.58.03 | 不作为 GPU 证据 |
| Python | 3.10.16 | 3.11.15 |
| NumPy | 1.26.4 | 2.3.5 |
| PyTorch / CUDA build | 2.11.0+cu128 / 12.8 | 2.13.0+cu130 / 13.0 |
| Triton | 3.6.0 | 3.7.1 |
| pytest | 9.0.2 | 9.1.1 |

所有远端执行使用 `<HPC_WORKSPACE>/envs/kernel_bench/bin/python`，没有安装依赖、替换环境或修改系统配置。Triton 仅记录版本，本 candidate 没有运行 Triton kernel。

发现一项复现风险：现有解释器的 `sys.path` 含 `verl_env` 路径，实际 NumPy 从 `<USER_HOME>/miniconda3/envs/verl_env/...` 导入；Torch 从 `kernel_bench` 导入。实际版本与上表一致，`PYTHONPATH/PYTHONHOME` 均未设置。没有静默清理或切换环境；后续隔离导入路径后应重新 smoke，不能假设所得环境完全相同。路径、版本与完整 `sys.path` 见 [import provenance](../../provenance/archives.md)。

Torch import 的 `pynvml` 弃用提示保留在 stderr；没有按提示安装包。

## 3. 覆盖和数值发现

| 检查 | 实际执行与结果 |
|---|---|
| 原有 smoke | wrong-group C1、A8-sensitive C2、`(2,3,256)` seed 0 C2，3/3 pass |
| diagnostic | 五个既有 shapes × 三个 seeds × paired C1/C2，外加七个手算/control cases，37/37 pass |
| group / reconstruction | 不同 groups 的 b/z、非零 zero、`r=-128`、`bq>127` 但 r 合法，全部通过 |
| A8 | 运行时 quantization、nearest-even tie、zero row，所执行 cases 通过 |
| C1 同 buffer 更新 | 同 context、同 activation buffer 地址，输出 3→6 |
| C2 同 buffer 更新 | 同 context、同 X buffer 地址，输出 1→2→1 |
| W 改变 | sW 加倍，weight key 改变；新 context 重新 prepare，输出 6→12 |
| 异常 release | Tracking wrapper 在真实 CUDA run 后注入异常；分类 run_error，finally release 清空 prepared dict 并同步 |

这里只验证 W 改变后采用新 prepare 的正确路径，没有声称 harness 能自动识别任何私有 handle 与 W 的不合法配对。prepared dict 清空和进程退出也不证明所有 allocator/library 的完整释放行为。

37 个远端 diagnostic fixtures 与既有本地 Torch CPU artifacts 的 **241 个数组逐项一致**，因此本次 CPU/GPU 输出对比使用了相同输入，而非仅凭相同 seed 假定相同。913 个 diagnostic 输出元素中，907 个与旧 CPU Torch 输出相同，5 个相差 1 ULP，1 个相差 2 ULP。六个差异均来自 `(M,N,K)=(16,8,512)`、seed 2 的 C2；旧 CPU 结果在该 case 上与 oracle 一致。

15 组 paired C1/C2 的 W、reference quantized A/sA 和 oracle target 均相同。实际 GPU C1/C2 输出有 6 个元素不逐 bit 相同，最大 2 ULP；二者分别满足原有 oracle gate。未暴露 candidate 内部 A/sA，因此不根据最终 Y 将差异唯一归因于 quantizer、GEMM 或 epilogue。对量化边界和极端 scales 的 GPU 覆盖仍需后续补充。

## 4. 后处理错误及修正

本次新增的辅助脚本误将 paired candidate 输出设为逐 bit 相同；它在 GPU 检查全部通过之后的 `analyze` 阶段触发 `assert_array_equal`。这与现有 contract §10 明确允许的“各自满足 tolerance，但输出不必 bitwise 相同”不一致。

**没有修改 contract、candidate 或 2-ULP gate，没有为此重跑 GPU。** 保留了原始 `watch_status.json` 的 `state=failed, phase=analyze`、traceback 和部署源码。另以 [summarize_results.py](../../provenance/archives.md) 在 CPU 上重新读取全部原始 NPZ 输出：对每项执行既有 2-ULP gate，核对 paired target 和输入，再单独报告实际 C1/C2 差异分布。这项修正删除的是本次额外引入的错误断言，不是放宽数值容差。

[原始 analyze stderr](../../provenance/archives.md)、[原始监控状态](../../provenance/archives.md)、[生命周期汇总](../../provenance/archives.md) 均保留；不得将原始 watchdog 描述为无错误完成。

## 5. 命令与 artifacts

远端独立目录：`<HPC_WORKSPACE>/c1c2_h100_validation/20261014T121926.121772Z-single-gpu`。部署 tar hash 经远端校验，后台通过 `nohup ... python -u h100_validation.py watch` 启动；二次确认后以选定 UUID 设置 `CUDA_VISIBLE_DEVICES`，依次运行：

```bash
<HPC_WORKSPACE>/envs/kernel_bench/bin/python h100_validation.py preflight
<HPC_WORKSPACE>/envs/kernel_bench/bin/python -m c1c2_prototype --device cuda --suite smoke --candidate torch --output validation/smoke
<HPC_WORKSPACE>/envs/kernel_bench/bin/python h100_validation.py diagnostic
<HPC_WORKSPACE>/envs/kernel_bench/bin/python h100_validation.py lifecycle
<HPC_WORKSPACE>/envs/kernel_bench/bin/python h100_validation.py analyze
```

上方为目录内的相对路径表达。各阶段**实际 argv/cwd/GPU UUID** 保存在 `remote/validation/*_command.json`；workers 的实际命令、每 case 输入/预期/实际输出、退出状态和 stdout/stderr 保存在各 job 目录。每 workload 最高 120 秒；守候 supervisor 另设整个 GPU 执行阶段 1800 秒截止边界及自身子进程清理。主进程不使用 GPU，CUDA phases 与 workers 串行执行。

本地归档：[monitor control](../../provenance/archives.md)、[部署 manifest](../../provenance/archives.md)、[源码/contract 保全核对](../../provenance/archives.md)、[执行后占用](../../provenance/archives.md)。远端副本完整回传到同级 `remote/`，原始 CPU artifacts 未覆盖。

[artifact audit](../../provenance/archives.md) 核对了 263 个 worker artifact 引用 hash、既有 CPU 证据锚点和报告链接。另发现原 runner 的缺失 metric 模板有文案问题：部分 `not_measured/null` 项的 reason 仍写着 `GPU not executed`。这些项应解释为对应 instrumentation 未测量，不能据该默认 reason 否认已执行的 CUDA；本轮保留原始记录并在 audit 标注，没有改写源码或伪造测量值。

原 prototype Python package SHA256 仍为 `971cef2097bd8bf16b89e76e74a5dc1808dc94a7b4f69e6b80a57f4d2eca0f0d`；contract SHA256 仍为 `aa47cc6c068a4390335edd27f4addaa221de115373cf4f981c321fd3572125a3`。没有修改 Python candidate、oracle 或数学 reference。新增代码仅为本次 artifact 中的守候/验证辅助脚本与 CPU-only 汇总修正；更新本报告和 README 的验证状态。辅助 tracking wrapper 先经五项 CPU 检查，再在上述真实 GPU 生命周期用例中执行；没有把 CPU/mocked 证据当作 GPU 证据。

## 6. 可用性结论与停止边界

现有 FP64 PyTorch 路径可作为**已测输入范围内、采用既定 2-ULP gate 的 GPU correctness 集成对照**；它不是 exact oracle，不证明覆盖全部合法输入，更不是优化 H100 性能 baseline。需要保留独立 reference/oracle，不能用本 candidate 反过来定义正确答案。

本轮没有 `--measure`、Graph、autotuning、cache flush、时钟修改、energy instrumentation、模型下载或 agent search。既有 worker 自动记录的 load/prepare/first-call wall 值只是诊断成本；未重复采样或控制共享节点负载，不给出性能结论。prepared storage introspection 是局部派生值；GPU events、allocator phase peaks、transient workspace、完整 memory compliance 与 energy 仍未验证/未测量，缺失指标保留 null。

建议的最小下一步是在整理现有环境的导入路径后，复跑三个 smoke cases，并补充量化舍入边界、FP16 subnormal 与极端 scale 的少量 GPU correctness cases，优先关注本次达到 2-ULP 边界的 C2。通过后另行安排一次单卡计量接口 smoke，再考虑 INT8 / compressed-W4 性能路径；本轮不实现这些策略。后台守候已退出，本次到此停止。
