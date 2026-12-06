# C2 Correctness Policy Calibration：CPU 第一轮

实验计划版本 1，2026-11-20；基于仓库 `59d4575baabcd6ddc749e3564a31cc29cd86b7df`。全部新增工作限于本目录，不改合同、正式 checker、hidden 或历史成绩。默认环境缺 pytest 且 Python 3.13 超出项目支持范围，使用已有 `/home/lyl610/miniconda3/envs/quantdec-figures/bin/python`，无需安装依赖。

## 先验设计（运行前固定）

- RQ1：保持规范 A8 codes **及 scale** 的算术路径是否被 2 ULP 拒绝？用 exact、FP64、FP32 epilogue、FP32 两段归约比较。后者量化映射正确不等于满足现行完整 contract，也不等于误差对应用可接受。
- RQ2：四个明确语义 mutant 与两个边界敏感倒数变体能否被不同规则识别？按源码及手算分类，不用当前验收作为分类标签。
- RQ3：统一输出容差之外，对四个单位尺度见证要求 2 ULP，是否能阻止小幅输出掩盖语义错误？此为实验联合策略，不修改正式测试。
- 开发随机种子 1101/1102，保留验证 2101/2102。两区各两个随机 case、四种单位/微小尺度见证、一个 dense A8 boundary、两个强抵消、一个 FP16/FP32 subnormal 与零行；开发另有一个历史 fixture。每区 14 个独立 case，开发总计 15。
- 保留输入改变随机数、符号、组 scale、输出幅度、K 或抵消项数；与开发属于相同预设家族，并非未知错误家族的盲测。先开发后验证，不据开发结果改候选或阈值。
- 10 个 CPU 算术模型；历史输出仅在一个输入上比较，不混入完整候选覆盖率。不是 GPU 指令仿真或性能测试。FP64 不是通用精确 oracle；参考答案始终由原 exact reference 与 Fraction oracle 全量核对。
- `|candidate-reference| <= t + t*|reference|`，比较运算用 FP64，t=1e-6/1e-4；所有元素必须满足。这里固定以 reference 为相对项，不宣称逐字复制 KernelBench 的实参顺序。ULP 复用现有 checker 的有序 FP32 距离，±0 等价。六种规则共用输入完整性、shape、dtype、finite 门槛。
- 不改变输入分布、参考值或候选来适应阈值。人工输出扰动只用于分析器单元测试。性能未测为 null。

## 独立推导与输入

`candidates.py` 给出计算行为。mapping_preserving 的三个变体直接复用规范量化器和重建，差别只在点积/缩放舍入；两个 reciprocal 变体可能改 codes 或 scale，不能按历史一个 case 推断全域正确。wrong_group 使用 packed-index 式 k//256，missing_zero 漏减 z，swapped_nibbles 对调半字节，round_away 把 ties-to-even 改成 ties-away，均直接违反规范。

四个单位见证：group/zero 复用已有 C1 fixture，在 r=0 的位置加入 X=127，使 C2 scale=1；nibble 使用同一字节不同值及不等激活；rounding 复用已有 X=[127,0.5,...]、r=[0,1,...]，正确 Y=0。每个再仅缩小 sW（开发乘 2^-30，验证乘 2^-32），保留错误的数学结构。

抵消的开发输入 K=4096，sA=sW=1，r=119。左半 1111 个 A=127，右半 1110 个 A=-127，精确差 15113。左部分和 16790543 舍入 FP32 为 16790544；右部分和 -16775430 可精确表示，故 FP32 partial sum 得 15114，误差 1024 ULP。近零版本右半也放 1111 项，最后独立的 b=1 组加 A*r=1；精确差 1，两段 FP32 得 2。保留验证用 K=8192、2221/2220 项；预期精确差仍 15113，近零版精确差仍 1。此例检验数值稳定性，不证明可忽略相对误差。

dense boundary 的最大值 1.0029296875/1.013671875 及半最大值来自现有 `a8_tie_stress` 的构造原理，缩成 4×2×256/512 后全量 oracle；不读取或改写正式 hidden。subnormal/零行检验量级边界，随机生成复用 `random_pair`。

## 复现与产物

在仓库根目录运行（所有命令仅 CPU）：

```bash
export PYTHONPATH=src:experiments/c2_policy_calibration
PY=/home/lyl610/miniconda3/envs/quantdec-figures/bin/python
$PY -m pytest -q experiments/c2_policy_calibration/test_calibration.py tests/test_math.py
$PY experiments/c2_policy_calibration/run.py --split dev --output experiments/c2_policy_calibration/runs/cpu_v1/dev
$PY experiments/c2_policy_calibration/run.py --split validation --output experiments/c2_policy_calibration/runs/cpu_v1/validation
$PY experiments/c2_policy_calibration/analyze.py experiments/c2_policy_calibration/runs/cpu_v1/dev
```

run 拒绝覆盖已有目录。每个 NPZ 保存完整 canonical 输入、reference、oracle、全部 Y 和诊断 A/sA/R；manifest 保存 seed、版本、源码快照/hash、输入完整性及内部差异计数。诊断内部值不参与验收。analysis.json 保存逐 case 的误差分布、六档 pass/fail、失败元素数和最坏位置；matrix.md 为 case 计数，不是统计总体通过概率。joint.json 为联合策略。离线修改阈值只需读取 NPZ，不需要重跑候选。

ULP 是相邻 FP32 可表示数的步数，不等于固定绝对精度。相对误差只在参考非零处定义；零参考单独计数，不加 epsilon 把定义藏起来。近零绝对误差可能小、ULP/相对误差却大，强抵消还应结合运算前大项理解。所有规则仍拒绝 NaN/Inf 和输入修改。
