# Task 2：Llama MLP 的 SiLU、乘法与逐行 A8

固定 OmniServe 修订为 `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`。G128 的 LlamaMLP 用 `SiluAndMulQuant(act_sum=False)` 消费 gate_up_proj 输出，把量化激活和尺度写入 down_proj 的输入缓冲。两个相邻 GEMM 位于题面之外。Llama‑3‑8B 的 intermediate_size 为 14336，因此实际模型宽度输入为 FP16 [M,28672]，输出为 INT8 [M,14336] 和 FP16 [M]。本轮使用合成输入；候选可以一次融合，也可分开计算。[MLP 调用点](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/models/llama_w4a8_unpad.py#L74) · [模型配置](https://huggingface.co/mit-han-lab/Llama-3-8B-QServe-g128/blob/ade8a3884742fb31bcb76fd98cd4ed589aa58a70/config.json)

|上游入口|对数值和外部缓冲的影响|
|---|---|
|SiluAndMulQuant.forward_wo_act_sum → silu_and_mul|输入按最后一维分成 gate、up。设备函数将 gate 提升到 float 计算 x/(1+exp(−x))，返回 scalar_t。该 FP16 SiLU 值与 up 相乘，中间输出数组为 FP16。每个 block 处理一行。|
|invoke_quant 的逐 token 重载 → quant_kernel|从该 FP16 数组以 FP32 取绝对最大值；单独写出 FP16(amax/127)。codes 使用 FP32 的 127/amax，乘输入后通过 cvt.rni.sat.s8.f32 作饱和的最近偶数整数转换。调用没有 sum 输出。|

[Python 调度](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/activation.py#L66) · [第一个 CUDA 核](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/activation_kernels.cu#L12) · [第二个 CUDA 核](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_kernels.cu#L58) · [整数转换](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/utils.cuh#L79)

公开 PyTorch Reference 与评测端 NumPy 真值独立实现上述两个舍入点。CPU 实测发现 PyTorch 的 Python 标量除以 tensor 可以经过倒数乘法，在 7×14336 的 outlier-rich 样本上改变了 2 个临界码；改用 FP32 tensor/tensor 除法表达源码的操作后，两实现的 codes 和 scales 均相同。保留该用例。当前 exact 策略只描述 CPU 原型见证。上游 expf 快数学和硬件除法在中点附近的表现、全零行及极小尺度仍需实机证据，Task 2 未配置 GPU 性能 workload。

## R3 实机验证

当前模型宽度为 11008 和 14336，R2 的 CPU exact 作为研究对照。逐输出原型在固定默认流上分别验证原始双核与融合提交。两次 FP16 舍入和中间缓冲的范围沿用上述源码边界。[H100 结果、政策及局限](../../reports/quantbench/r3/results.md)
