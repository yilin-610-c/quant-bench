# 六个 H100 C2 差异：离线表征

状态：CPU-only 复算已完成；本轮没有 GPU 执行，原 candidate、contract 与 2-ULP policy 未改。详情和逐元素 bits 见 [numerical_details.json](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/reports/numerical_details.json)，可运行 `python -m c1c2_prototype.numerics` 重现。

原始 `(M,N,K)=(16,8,512)`、seed 2 的 C2 有六个非零差异，全部位于从 0 编号的 row 2、channels 0/1/4/5/6/7。当前维护的文本 fixture 提取该行及同一 W，reference 与独立 scalar oracle 一致。

该行 `amax=6.4765625`。按 S1 定义的 FP32 division 得到 scale bits `0x3d50e1c4`；先将 `1/127` 舍入到 FP32、再乘 amax 得到 `0x3d50e1c3`。两种 scale 下的 512 个 A8 codes 均相同，但外层 decode scale 不同。

将倒数乘法 scale、相同 codes 和原 candidate 的 FP64 dot/epilogue 组合，**逐 bit 重现该行全部 8 个已保存 GPU 输出**。六个差异为五个 1 ULP、一个 2 ULP；2-ULP 元素是 channel 4，绝对误差 `1.52587890625e-05`；最大绝对误差 `0.000244140625` 在 channel 7，不能把最大 ULP 与最大绝对误差误认为同一元素。

[PyTorch v2.11.0 CUDA division 源码](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu#L32-L48) 对 CPU scalar divisor 使用先算倒数再乘 tensor 的优化，明确承认精度差异。该代码路径与 `maximum / 127` 的写法及本次离线模式一致；没有直接捕获原 GPU scale，所以仍区分“源码与保存输出吻合”和“实测到该 intermediate”。本轮不将 tensor/tensor division 自动宣布为已验证的正确舍入修复。

paired C1/C2 的 mathematical target 相同，但实际输出只需各自通过 oracle gate。回归明确覆盖两边各差 2 ULP、相互可差 4 ULP 的情形，报告 pair difference 而不添加新 gate。原错误 bitwise 断言仍在外部历史 artifact，维护代码采用独立比较；没有删除历史失败或重新标记其原始进程为无错误成功。

结论限于这一个保存 case。codes 未变不证明靠近 rounding boundary 的其他 case 也安全；下一次 GPU scope 应直接诊断 scalar/tensor division 的 scale 和 codes，而非扩张大量无关 corner cases。诊断输出不加入正式 candidate interface。
