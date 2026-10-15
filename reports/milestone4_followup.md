# Milestone 4 follow-up：资源健康与 supervisor 再验证

日期：2026-10-15。状态：**CPU 修补与运行准备；新 GPU 执行待本轮明确授权和资源确认。**

起点为 Draft PR [#1](https://github.com/yilin-610-c/quant-bench/pull/1) 的 `772100e`；该提交的 push / pull-request CPU CI 均成功。沿用该分支，不自动合并。本文与新的 ignored run 目录独立保存，不覆盖 [历史 M4 报告](milestone4_measurement_validation.md) 或任何原始 GPU artifacts。

## Gate 0 与历史超时

北京时间 13:09–13:10 的只读检查显示：历史使用的 H100 当前无计算进程、0 MiB、0% utilization；GPU recovery action 为 None，不可纠正 ECC 计数为 0，无 pending/failed row remap。其他卡上的进程不作归属推断，不终止、不重置设备。历史未知 PID 已不在本次查询中，不能据此解释它当时的来源或消失原因。

Slurm 工具存在，但不识别该节点；本账户 qstat 查询没有返回 job，当前会话没有 allocation 环境变量。内核 journal 无读取权限。因此只建立了**有限的当前设备状态证据**，没有证明设备从未发生故障或已有独占分配。已请求本次直连使用权限及有界 GPU 授权；未获得确认前不启动 CUDA workload。

**上次初始化超时原因仍 unresolved。** 旧 checkpoint 的粒度不足以区分 CUDA init、INT8/FP64 backend priming 和 completion sync。当前表面空闲不能回溯确定原因。本次没有读取他人私有记录、结束未知进程、GPU reset、换卡重试或后台轮询。

## 已实现的修补

- 每个 worker 的前后边界均采集同 UUID 的设备和进程原始查询；缺失、不可解析、查询失败、占用或设备不符均不视作 clean。退出记录保存 PID、namespace、boot identity、起止时间和 timeout 状态。
- 即使 worker 超时或失败，也尝试保存退出后的资源状态；只清理本 supervisor 创建的进程树，不推断 GPU context 必然释放。为最终资源查询和账本收尾保留时间。
- 严格资格判定需要原始附件 hash 与嵌入证据一致、正常退出、前后 clear、时间顺序正确。numerical/instrumentation validity 与可比较性分开，缺少资源证据不会变成 numerical failure，也不能进入性能汇总。
- 一组受控比较必须有六个 compatible paired blocks、两种策略各一份完整内存 pass，以及相同 run/source/contract/policy/profile/fixture/device/software/driver 身份。steady transient 未可靠测得时不宣称完成内存比较；不完整组保留数量和诊断字段，比较值为 `not_measured/null`。
- Gate 1 在原 smoke、异常 release 和已知分配/stream probes 之后，增加四个小型 study workers：两种策略各执行 latency / memory。记录实际初始化子阶段、计时、退出与资源边界。超时/checkpoint/budget 的故障回归在 CPU 完成，不故意制造 GPU hang。
- comparison 默认明确选择 4096² 子集，形成 56 个 workers：四组 M/task × 每组六对 latency + 两份 memory。8192² 必须单独纳入授权范围；不自动扩展。每个 compare 有新 run identity，不合并历史测量。

candidate 计算、S1–S5、contract、reference/oracle、既有 fixtures、实验 profile 与 2-ULP gate 均未改变。GPU flow interval、synchronized wall、PyTorch allocator 和 owned tensor storage 保持独立；未实现完整 VRAM footprint、energy 或 fused consumer。前后边界查询不是资源预约，也不能排除两次查询之间短暂出现的外部 context。

实现入口：[资源证据](../src/c1c2_prototype/resource_evidence.py)、[supervisor](../src/c1c2_prototype/measurement_study.py)、[严格汇总](../src/c1c2_prototype/study_summary.py)。脱敏证据索引见 [follow-up provenance](../provenance/milestone4_followup.json)。

## 验证与历史数据复核

本地完整 CPU pytest **243 passed**；既有 diagnostic **122 条：116 pass、6 个预期拒绝，全部 controls 符合预期**。38 项计量/supervisor 相关测试通过，覆盖 raw evidence 缺失/损坏、未知 context、查询失败、退出错误/timeout、不同 run/source/profile/environment、内存信息缺失以及不完整比较。3465 个受保护源码/历史证据文件 hash 不变，另核对 4475 个迁移存档 hashes。新提交的 CI 状态另行记录，不用起点 CI 代替本轮 CI。本地直接 CLI 初次因环境未做 editable installation 而无法导入 package；保留失败日志，改用显式 `PYTHONPATH=src`，没有安装依赖或改变计算。

对历史 55 条记录在**新目录**运行严格 summary：55 条仍具 numerical/instrumentation diagnostic validity，55 条均不具本轮严格资源资格；四组比较均为 insufficient evidence，不产生新的有效 latency 比较。旧 summary、日志和派生摘要未改写。

## 已准备的授权范围

建议新 ledger、同一合法分配的 H100、串行累计最多 1800 秒：Gate 1 最多 300 秒，通过后完成 `(1,4096,4096)` 与 `(64,4096,4096)` 的 paired C1/C2 和双方 memory passes。使用现有环境，不安装依赖。执行前确认分配并一次检查同卡；每 worker 前后复查，无卡、占用不明、环境不稳定、超时或数值失败立即停止。8192² 本次不执行。

CPU fixtures 从历史 immutable CPU fixtures 按 hash 复制到新 run 目录；新 manifest 记录来源，复制后重新执行抽样 independent scalar oracle 检查。只复用输入和 target，绝不复用旧 GPU samples。新 GPU source/profile 必须重新通过 Gate 1，不能沿用旧 Phase A 成功。

在研究 checkout 中，准备好的入口如下；这些命令需要人工确认后的真实参数，默认 CLI 无执行开关不会运行 GPU：

```bash
PYTHONPATH=src python -m c1c2_prototype.measurement_study --phase validate-instruments \
  --execute-gpu --device-uuid ALLOCATED_UUID --allocation-note CONFIRMED_ALLOCATION \
  --ledger NEW_LEDGER --output NEW_GATE1_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.measurement_study --phase compare --weight-size 4096 \
  --execute-gpu --device-uuid ALLOCATED_UUID --allocation-note CONFIRMED_ALLOCATION \
  --ledger NEW_LEDGER --fixtures VERIFIED_FIXTURE_COPY --output NEW_COMPARISON_DIRECTORY
```

## 当前结论

1. 历史超时原因：未确定。
2. post-failure supervisor：本轮新增路径暂为 CPU 验证，尚无新 GPU 验证证据。
3. 新计量资格：规则已收紧，尚无新符合资格记录。
4. 覆盖：新 GPU workload 尚未执行；历史覆盖仅作历史背景。
5. latency / memory：尚无新的可信比较，不合并旧数据估计。
6. setup / first / steady / R：汇总保留分阶段及 R 曲线入口，缺少新测量时不填零。
7. compressed-W4：本轮不新增性能结论，更不将 staged 策略差等同于 fused consumer 的潜在收益或独立 reconstruction kernel 耗时。
