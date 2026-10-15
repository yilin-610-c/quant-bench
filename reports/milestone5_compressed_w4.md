# Milestone 5：压缩 W4 consumer 与 agent pilot 准备

日期：2026-10-15。状态：**代码与 CPU 验收已准备；本轮 H100 执行未授权、未执行，计量和压缩执行准入尚未验证。**

分支 `milestone-5-compressed-w4` 从 `6d4ef3829c4a658bbad175aa74e109ef6933dc30` 创建，Draft PR 的基线为 `milestone-4-measurement`。该起点的 push/PR CPU CI 均成功；不把起点 CI 当作 M5 CI。交付 commit 和最新 CI 以新 Draft PR 的实际 head 为准，不自动合并。

## 实现与压缩路径证据边界

新增 CUDA-only [triton_w4](../src/c1c2_prototype/triton_w4_candidate.py) 与[固定 kernel](../src/c1c2_prototype/triton_w4_kernel.py)：`BM=16, BN=32, BK=128, num_warps=4, num_stages=2`，关闭 FP fusion，不 autotune。沿 K-group 在 tile 内解包 canonical qW，以 INT32 计算 `b(q-z)`，转换 INT8 后做 INT8 dot / INT32 accumulation，再用 FP64 outer scaling 写 FP32 Y。M/N mask 不收紧外部 tails、alignment 合法域；沿用 `16256K≤INT32_MAX` 的 backend 支持界限，超界为 `unsupported_backend`。

prepare 借用 qW/b/z/sW，只按静态 shape/dtype 编译，不接收 activation。C1 直接消费 A/sA；C2 在 run 内调用原有、未修改的 tensor/tensor quantizer。主路径没有完整全局 W8 或 D；可选诊断变体输出 D，仅供整数验证，不计量、不加入通用 candidate ABI。正常与异常路径都经现有 release 机制。候选保存 IR/PTX/cubin 和可取得的 register/shared/spill 信息。

目前证据分层如下：

| 项目 | 实际状态 |
|---|---|
| 源码中的 weight 读写与显式 buffers | 已审查：canonical packed 只读，重建为 tile 局部值；主路径仅写 Y |
| CPU mocked prepare / alias inventory | 已测试借用 canonical、不创建 owned context tensor；这是 CPU mock，不是 GPU 内存证据 |
| 离线 sm_90 编译 | 本地 Triton 3.7.1 对主路径/诊断变体均成功；PTX 包含 signed INT8 MMA；未创建 CUDA context、未执行 kernel |
| 目标 Triton 3.6 / H100 的实际编译、D 与 Y | **未执行** |
| 实际 prepared inventory、module/spill/allocator 使用 | **未验证**；不能由源码或预期 owned bytes=0 推导完整 device footprint |
| compressed execution admission | **unknown**，不宣称 GPU 压缩路径已成立 |

目标 candidate 显式限制 Triton 3.6，避免将本地 3.7 的静态编译冒充目标运行验证。静态预编译使用固定版本公开的 [MockTensor / warmup 接口](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/runtime/jit.py)；计量还要求实际 launch 的编译 hash 与 prepare 一致，意外 runtime recompile 会拒绝比较。

## CPU 验证与保全

新增回归覆盖 lazy import / CPU 不支持、静态编译边界、支持域、alias 去重、三策略排序与完整性、PTX 缺失/损坏、runtime recompile、反馈 sanitizer、失败计账与最终验证预留、agent 导出独立性及默认不执行 GPU。新增小型 numerical witnesses 由原 reference 与独立 scalar oracle 核对；并未在 CPU 模拟执行 Triton kernel。

完整 CPU pytest 为 **267 passed**；原 122 条 diagnostic 为 **116 pass、6 个预期拒绝，全部 controls 符合预期**。29 个受保护文件 hashes 未变；清单、源码及日志 hashes 记录在[证据索引](../provenance/milestone5.json)。contract、S1–S5、2-ULP policy、reference/oracle、既有 fixtures、两种 baseline 的计算源码以及历史 profile / 报告 / evidence 未改写。

四组新 fixtures 为 `(M,N,K)=(1,4096,4096)`、`(64,4096,4096)` 的 paired C1/C2，seed 0。全部 target 经原 reference 的 256-channel 分块计算，独立 scalar oracle 确定性抽样保留完整 K；计量前对 candidate 的全部 Y 使用原 2-ULP gate。这不等于大矩阵全部元素执行独立 scalar oracle，也不冻结正式 workloads。

## 已准备的 H100 验收与计量入口

[独立 M5 profile](../configs/measurement_study_m5.json)、[前台预算 controller](../tools/milestone5_controller.py)、[correctness gate](../src/c1c2_prototype/milestone5_validation.py) 与 [CPU-only 离线审计](../tools/audit_milestone5.py) 已准备。所有 GPU phases 需要显式执行开关、固定 UUID、allocation note、新 output 和同一个累计 ledger；默认不执行 GPU，不包含私有主机默认值或后台轮询。

授权后拟依次执行：

1. 最多 900 秒 correctness/JIT：C1 后 C2；既有 37 fixtures、paired `(32,16,256)`、`(17,33,384)`、输出 subnormal/tie、FP16 subnormal、较大合法 scale、同 buffer / 换 W 生命周期及受控异常。额外诊断在自然对齐但非 16-byte 对齐的 buffers 上比较实际 INT32 D 与独立整数点积，并核对输入只读。
2. 最多 300 秒 instruments：最终 source/profile 的 smoke、known-allocation / joined-stream probes、三策略各一份小型 latency/memory worker。另将实际计量 shapes 的 W/static-only 冷编译单列记录；此过程不接收 activation 值、不运行主 kernel。后续比较使用同 run 的暖编译缓存，prepare/cache lookup/module loading、first run 仍分别收费。
3. 剩余累计预算内比较：四组 workloads、每组六种三策略排列、独立 workers，**72 latency + 12 memory = 84 workers**。5 warmup、3×20 timed calls、primed Events、独立 allocator pass，完整记录原始 samples、order、资源/退出证据与身份。

只有同 source/profile/fixture/device/software 的完整六个三策略 blocks 和三份 memory pass 才进入比较；PTX hash / INT8 MMA 证据和 warm-compile 身份也必须满足。输出超过 gate、timeout、资源异常或预算不足即停止，保留失败与未执行项目。没有获得本轮 GPU 授权前不启动这些步骤。

## 成本、trade-off 与当前未测结论

目前 **没有 M5 H100 latency、memory 或相对 speedup**。不借用 M4 samples 填充三策略比较。正式待测结果包括 GPU flow 与 synchronized wall 的 block median/IQR、compressed 对两个 baseline 的 paired difference/ratio、2000 次描述性 bootstrap，以及 `R={1,10,100,1000}` 的 prepare/first/steady wall 成本。

该固定 tile 对 small-M 有 masked 工作，沿 group 的重复解包、MMA 布局转换与 FP64 epilogue 都可能影响效率。即使源码没有完整 W8，也不能预判比 expanded 快。后续差异只能解释为不同 backend 的端到端 candidate 差异，不能归因于单个 reconstruction 操作；也不能将 C2−C1 称为独立 quantization 时间。

owned context storage、canonical borrowed aliases、PyTorch allocated/reserved 与 phase peak 分开报告；compiler module、register spill backing 和库分配的覆盖缺口单列，不能称为完整 VRAM 合规。冷编译成本与暖缓存计量分别记录，不将 JIT 或 fixed-W setup 隐藏。未执行/不可观测项保持 `not_measured/null`，不设 memory cap、统一 score 或新的 tolerance。

## Agent-facing 包与剩余 blocker

[pilot](../pilot/README.md) 包含独立接口、submission stub、数值/ABI 说明、三个手算可见见证、未来两条轨迹的[协议](../pilot/protocol.json)和[隔离验收要求](../pilot/isolation.md)。[导出/sanitizer](../src/c1c2_prototype/pilot_tools.py) 只导出 allowlist 文件及原 contract/policy，不携带研究 package、oracle、hidden fixtures/targets、baseline、手写 kernel 或历史 artifacts。

compressed execution track 与数学正确性分开判定：禁止 prepare 或全局 workspace 中完整重建权重，包括换 dtype 或拆分命名的等价展开；允许 packed 私有布局、tile 局部表示、代数变换及多 kernels。source 对应的准入审查不足为 unknown，失败为 failed_review；只有 numerical pass、正常执行/release 和 passed_review 才能返回短性能诊断。反馈仅含分类及聚合误差/指标，不转发自由文本、隐藏 inputs/targets 或 evaluator 原始日志。

未来每条轨迹最多 8 次提交、30 分钟 search wall、600 秒 GPU-worker wall，最后 120 秒预留；失败也计账，未知用量阻塞后续请求。启动时必须明确 model ID/version。**本轮没有启动 agent，也没有实现 sandbox。** 当前研究 worker 接收的 NPZ 含 target，不能直接作为未来 agent worker 边界；agent 文件系统、inputs-only worker、oracle 不可访问和 evaluator GPU 计账都需实际验收。因此包/协议已准备，**轨迹执行 readiness 仍未就绪**。

## 复现与停止边界

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m c1c2_prototype --device cpu --suite diagnostic
PYTHONPATH=src python -m c1c2_prototype.measurement_study --phase prepare-fixtures \
  --profile configs/measurement_study_m5.json --output NEW_FIXTURE_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.pilot_tools --output NEW_EXPORT_DIRECTORY
PYTHONPATH=src python tools/milestone5_controller.py --phase correctness --output NEW_OUTPUT
python tools/check_repository.py
```

最后一条 controller 命令没有执行开关，只打印 prepared-only。H100 验证和受控比较需要本轮单独批准的单卡串行 scope，累计最多 1800 秒；无空闲卡或资源不明即停止。本轮不执行 energy、agents、leaderboard、8192² 扩展或配置搜索。当前剩余 blocker 是 GPU 执行授权、目标编译器/硬件正确性与计量 gates，以及未来 agent 实际隔离验收。
