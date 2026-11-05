# C2 Pilot v2：三次有效运行

2026-11-04—05。问题：固定预算下，参考 agent 能否生成通过 C2 的 GPU kernel，其性能与失败分布如何？

**设置与口径。** [配置](../configs/pilots/c2_pilot_v2.json)：DeepSeek Flash 思考模式，max_tokens=65536、temperature=0、I0/standard；每次 8 轮、5400 秒、$1 软上限，GPU 等待另计，最佳正确 dev 候选额外评一次 hidden（600 秒）。第 1/2 次源码为 `8bb0019`，第 3 次为 `f06316e`；各次本机/H100 commit 一致且干净。后者仅增加传输诊断及单次启动入口，参数、提示和 harness 相同；按用户授权保留前两次，仅从头重做失败的第 3 次。

性能均来自 H100 SXM 80GB（GPU 0），驱动 595.58.03、PyTorch 2.8.0、Triton 3.4.0、NumPy 1.26.4。workload 为 M=1/64、N=K=4096；设备预热 200 ms、5 次 warmup、60 次 CUDA event 采样，每次清 2×L2，取中位数。SOL 比例为理论耗时下界/实测耗时，最终值取两个 hidden workload 的几何均值，越大越好；准备和检查不计时（[详细口径](../docs/harness.md)）。

| 运行 | 最终正确 / 最佳轮 | 最终 SOL | 轮数 / 停止原因 | token：输入 / 思考 / 回答 | 估费（美元） | served model |
|---|---|---:|---|---:|---:|---|
| 1 | 是 / 7 | 8.4472% | 8 / round_limit | 155261 / 164735 / 37011† | 已知 0.2886735† | deepseek-flash |
| 2 | 是 / 8 | 7.9981% | 8 / round_limit | 209237 / 158087 / 20811 | 0.2774487 | deepseek-flash |
| 3 | 是 / 8 | 4.7241% | 8 / round_limit | 167766 / 133616 / 16793 | 0.2308206 | deepseek-flash |

三次均 `valid_for_analysis=true`，hidden 正确性 8/8、两个性能 workload 通过。†第 1 次表列已知用量；第 2 轮一次 IncompleteRead 后重试成功，失败尝试 usage=null，整次总 token/费用=null，**可能有未计入的失败尝试费用**。费用沿用配置单价估算，思考包含在输出中，不重复计费。

**失败、审计与基础设施。**

- 有效运行 24 轮：16 轮通过，8 轮候选失败（failure_source=candidate）：runtime_error 3、build_error 1、numerical_mismatch 4，其余类别 0；hidden 无失败。
- 有效运行全部 audit_flags=[]、requires_manual_review=false。作废运行 `20261104T121556-8038f760` 第 1/2 轮有 environment_access（设置 TORCH_CUDA_ARCH_LIST）；第 1 轮 dev 通过，仍列为需人工复查的提交，第 2 轮数值失败。均不计成绩。
- 历史正式尝试作废 4 次：GPU 占用预检拒绝 1（harness_error）、未恢复 IncompleteRead 1、stop 空正文 2（后三者 model_error），均为 infrastructure；其中另有 numerical_mismatch 1，故含作废尝试共 9 次候选失败。两次连通性测试也排除：首次 16384 输出全为思考、length 空正文（当时归 model_error/infrastructure），修正后通过。
- 有效运行 measurement_contended_count 均为 0，无计时剔除；等卡分别 0/0/309.44 秒。第 3 次 8 次请求均有正文、usage 和完整结束标记，无传输重试；旧空正文未复现，根因仍未确认。

**结论与局限。** 三次最终均正确，SOL 为 4.72%–8.45%，不能据此宣称高性能或总体成功率：样本仅 3 次，且经过基础设施故障剔除和重跑，模型别名也不保证不可变版本。含作废及连通性测试，累计已知估费 $1.393443；两次未知用量尝试按每次 $0.393216 预留后，预算保守计入 $2.179875，低于 $5。运行 ID、原始结果位置和待复查源码见 [LOG](../docs/LOG.md#2026-11-05--pilot-v2-结果汇总与报告)；原始记录留在本机 `artifacts/pilot_v2/`，未提交到 Git。
