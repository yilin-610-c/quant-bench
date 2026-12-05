# FP8 规则验证：复现与缩放条件附录

本目录是独立的 CPU 验证，不属于正式 harness、reference 或 oracle。
针对研究材料提交 `6ca7ff9` 的草案；结果与建议见[核验报告](../../reports/fp8_rule_validation.md)。

## Material Passport

- 类型：确定性数值核验；2026-12-05。
- 输入：全部有限 BF16 位模式、全部有限 E4M3FN 编码、全部相邻有限幅值的正负中点、固定种子 20261205 的形状样例。
- 来源：DeepGEMM `09e7d8e7edfb12b84042526bff814844b2c1dbbf` 的 `deep_gemm/utils/math.py`；ml_dtypes 0.5.4。
- 方法：固定源码 CPU 执行，与独立解码表、精确二进制阈值比较；无统计推断，无付费 API 或 GPU 测量。
- 输出：`artifacts/fp8_rule_validation/results.json`。脚本所有断言通过才输出 `status=passed`。

## 复现

需 Python 3.11、NumPy 2.3.5、ml_dtypes 0.5.4、PyTorch 2.13.0；在项目独立环境中安装依赖。先下载固定源码到忽略的产物目录，再运行：

```bash
mkdir -p artifacts/fp8_rule_validation
curl -fL https://raw.githubusercontent.com/deepseek-ai/DeepGEMM/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/utils/math.py -o artifacts/fp8_rule_validation/deepgemm_math.py
CUDA_VISIBLE_DEVICES='' python experiments/fp8_rule_validation/validate.py
```

测试使用 `torch.set_num_threads(1)`、关闭 CPU flush-denormal，另外独立模拟保留符号的非正规数归零。对照表按 E4M3FN 格式公式生成：指数域为 0 时幅值为 `fraction × 2^-9`，否则为 `(1 + fraction/8) × 2^(exponent-7)`；排除 NaN 编码。距离相同选编码最低位为偶数的一侧，保留符号位。

## 缩放条件与下溢

1. 对有限 BF16 输入，最大有限幅值为 `(2 - 2^-7) × 2^127`。规则 B 加 `float32(1e-4)` 下限后，scale 的可达范围为 `2^-22 … 2^120`，共 143 种；倒数范围为 `2^-120 … 2^22`。scale 和倒数全部是 FP32 正规数，倒数精确可表示。
2. BF16 有效精度至多 8 位。乘除一个精确的 2 的幂只移动指数；若真实商在 FP32 正规范围，FP32 可精确表示它。某些非正规商也能精确表示，因此“正规范围”是充分条件，并非必要条件。
3. 商可能小到 `2^-253`（最小 BF16 非正规数 `2^-133` 与同组极大 amax 对应 scale `2^120`），此时 FP32 必然下溢。不能写成无条件的“同一个精确值”。但 `x/s` 和 `x*(1/s)` 的精确实数目标相同；在标准 RNE、渐进下溢语义下，对同一目标做一次 FP32 舍入，结果相同。
4. E4M3FN 的最小正非正规数是 `2^-9`，零与它的 RNE 中点是 `2^-10`。发生 FP32 下溢误差的商位于约 `2^-126` 以下，远低于这个中点，所以无论保留 FP32 非正规数还是归零，最终 FP8 都是对应符号的零。
5. 即使输入 BF16 非正规数先被归零，因 scale 至少为 `2^-22`，原本的归一化幅值也小于 `2^-104`，仍远低于 FP8 的零舍入边界。此结论依赖当前 clamp 下限及保留符号；改变下限或负零规则后必须重新分析。
6. 独立查表使用 float64 保存精确的 BF16/2^e：最多 8 位有效数字、指数最低 -253、合法商至多 448，全部能被 float64 精确表示。因此对照未受到 FP32 中间下溢影响。

脚本穷举 6,763,420 个合法 `(BF16 位模式, scale)` 对，验证 FP32 除法/倒数乘逐位一致，并验证最终 FP8 与精确实数缩放的查表结果一致。FP32 中间数“不精确”和最终 FP8 编码“错误”是两回事；本次前者存在，后者没有发现。

## 可读结论的边界

本文不是对任意 FP32 输入、任意 scale、任意编译器 fast-math 或任意 GPU 指令的证明。H100 上的真实 kernel、负零和转换指令行为仍应在获批后的 GPU 正确性测试中检查。本次没有把推荐方案写入正式合同。
