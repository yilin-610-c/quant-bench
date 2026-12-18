# Gemini 调研与首批量化任务的取舍

> 本文保留调研时的路径。文中的 `scratch/` 指[调研快照](https://github.com/yilin-610-c/quant-bench/tree/06088ae39b287656828eac1ce1b3f16e9d2df141/docs/research/workload/scratch)。其中提到的 `sample_workloads.jsonl`、`sample_workloads_meta.jsonl` 和 `validation_output.json` 未随该快照收录。当前用[权重统计](../../../experiments/workload/weight_stats/)与[工作负载说明](../../corpus-2.md)复查实际采用的方法。

阅读对象为 688 行的[最终报告](sol_custom_input_and_qserve_workload_report.md)。原文与附录的 CPU 统计、量化生成原型、固定版本清单和独立核验结果均按原目录保存。附录中的原始调查脚本按历史目录布局保存，文献数据根路径已改成相对路径 `artifacts/literature`。本轮可移植的真实权重复算入口为 `PYTHONPATH=src python validation/qserve/replay_qkv_gain.py artifacts/weights`。[R3 数值结果](../../../reports/quantbench/r3/qkv-replay.json)

|来源及建议|R3 决定|依据|
|---|---|---|
|§2–4，逐任务生成相关输入|沿用 R2 同一生成器联合生成 A8 codes 和逐行 scales。继续用显式分布、来源、用途与种子。|固定数据集有 235 题和 3,957 个 workload。清单中的 81 道实际使用 custom、87 道有入口、89 道有函数定义，是三种口径。另有 9 道从 safetensors 读拓扑等数据。Quant 的 33 题中 26 道使用 custom；18 道直接在生成器量化，另 3 道在边界预计算尺度。其余题也可能在 run 内量化。|
|§3–4，按名称推断生成规则、通用容差|不采纳。|L1/L2 的路由索引、累计长度、反向保存量有各自的代数约束。按名将 GEMM 的 A 置负、把投影填成全一均可跑通却改变问题。对 FP16 尺度容忍 1 个绝对单位会掩盖整行清零。|
|§5、7，真实、算法合成、定向输入|已落地三类。|三个真实投影直接读取 R1 runtime bytes；新增普通和 QKV 多尺度两阶段量化；另有专门产生 U8 组尺度 128、W8=-128、正字节 offset 的小样本。算法与定向样本只测正确性。|
|§5，经验重采样|暂缓。|报告的边际独立抽样与只联合 (s2,z) 均会生成非法组。连同码采样整个 128 元素组可保合法，但会丢失通道外尺度与组尺度的相关性；按通道抽样还需考虑融合切片及 K。原生形状已有真实权重。|
|§5、7，离群与重尾激活|保留 Gaussian、Student-t(3)、独立位置稀疏离群，补充行间共享的固定通道离群。|0.2% 通道（至少 1 个）由样本 seed 选择，乘 32；每次先采 FP16 再做 A8。参数是可复现压力条件。无真实 activation dump。|
|§6–8，元数据与物理文件拆分|沿用一份类型校验过的 JSONL，以 purpose 分流。|同一切片能被多条 workload 复用；本地 Runner 已区分计时用途，额外的伴生表和离线物化全部激活会造成重复维护。|
|§7–8，两道题的 Checker|GEMM 沿用 R2；子图新增逐输出原型。|真实 QKV 重放直接拒绝提前半精度乘法。子图保留两处 FP16 舍入、判定输入有效域、分别记录码和尺度。未把统一 ±1、固定 0.08 tie-band 或唯一 4u 写入正式标准。|
|§7–8，扩展研究|暂缓。|报告区分了原型代码与伪代码中的待落地函数。本轮未引入全套 BOS/抵消/中点见证、经验拟合、跨层推广、真实激活轨迹或完整 SmoothAttention 模拟。|

上述全库计数来自固定清单。本轮重新计数其活跃记录，并直接解析固定 Quant.parquet 的行、workload 类型及 Reference AST。未重新审计所有题的源码。[原始清单](https://github.com/yilin-610-c/quant-bench/blob/06088ae39b287656828eac1ce1b3f16e9d2df141/docs/research/workload/scratch/sol-auditor/sol_custom_tasks_inventory.json) · [R3 复核计数](../../../reports/quantbench/r3/sol-counts.json)

## 单层权重能说明什么

论文 §4.2 中，Q 乘 Λ、K 乘 Λ⁻¹，保持注意力内积，并把这对缩放融合到投影权重。§4.3 分别讨论块输入旋转、中间激活平滑、按激活显著性重排输入通道并进行组量化，以及按输出误差选 clipping。Q/K 的变化有明确的算法依据。V/O 与 FFN 也受不同模块间的变换影响；单层运行时权重无法识别每个变换的贡献或恢复原始校准因子。对真实切片再次应用这些变换会改变待测算子输入。[QServe v3，§4.2–4.3](https://arxiv.org/pdf/2405.04532v3)

本轮从哈希核对过的 Llama‑3‑8B 第 0 层重新解码。Q/K/V 的解码权重标准差为 0.023253、0.002149、0.00010045；外尺度次正规通道分别为 0/4096、469/1024、1024/1024。log(s1) 与每通道平均组尺度的 Pearson 相关系数在 o、融合 QKV、down 三个投影为 −0.9323、−0.0547、−0.9884。down 第一个和最后一个 K 组的平均尺度为 4.576、12.698。观察与论文描述的重排相容，但没有重排前的配对数据可检验因果。三路真权重均保留 R2 来源、融合次序和物理布局。[逐组统计](https://github.com/yilin-610-c/quant-bench/blob/06088ae39b287656828eac1ce1b3f16e9d2df141/docs/research/workload/scratch/qserve-stats/qserve_real_weight_stats.json) · [独立重放](../../../reports/quantbench/r3/qkv-replay.json)

R2 的合成权重从合法字节、组参数与独立正外尺度采样，本身没有离线量化历史。R3 增加先生成浮点权重、按通道量化到保护区间 [-119,119]、再按 G128 量化并打包的路径。普通档按 1/√K 加通道幅度扰动，QKV 档按 4:1:1 分通道，用上述三个近似标准差作锚点。相同种子、N=192、K=512 下，普通档出现 0/192 个次正规 s1，多尺度档出现 49/192 个。第二档覆盖了缺失的数值区域；真实层的频率、头内反相关和 down 的 K 方向梯度仍由真实切片覆盖。

## 核对提前 FP16 乘法的分母

沿用原复算的 Python random、种子 20260101、Student‑t(5) 和逐行放缩，得到同一份 FP16 输入、整数点积与 FP16 输出。R2 的实际 SOL-style 判据使用 atol=2^-24、rtol=0.001、matched ratio=0.9999 和 cap=0.5。下表均为提前舍入错误的**元素超限数**；一次调用的通过与否另计。

|输出|元素数|Gemini 宽松对照 atol=rtol=0.01|R2 实际策略|R1 4u|
|---|---:|---:|---:|---:|
|Q|524,288|0|188,810|386,714|
|K|131,072|0|117,431|126,467|
|V|131,072|0|130,308|130,823|
|整次调用|786,432|0|436,549|644,004|

宽松对照放过 1/1 次调用；R2 和 4u 各拒绝 1/1。V 中只有 4/131,072 个尺度乘积精确变零，最大输出误差 0.004646；其主要问题是过早舍入造成的精度损失。Gemini 的 130,823 是 V 分片的元素数，本次也用 R1 interval_fail 复现。研究结果支持保留 R2 判据并加入多尺度回归，未发现需要改写 Task 1 数值政策的严重漏检。
