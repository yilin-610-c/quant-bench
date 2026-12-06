# C2 GPU 数值路径验证

范围：独立实验，正式合同、checker、2 ULP、Agent/Pilot 不变。先确认授权 H100 空闲，单卡、不等卡、不抢占；GPU 会话累计上限 30 分钟。仅使用原 baseline、受控数值变体和此前保存的 CPU 输入。

先验判断：K=4096 时任意部分和绝对值 ≤4096×127×128=66,584,576，INT32 足够。现有 dot 与 finish 已经全程整数归约；M=1 的 fused GEMV 也用 INT32。Split-K 有增加并行度的动机，但相同两段分块的 INT32/FP32 workspace 都为 4 字节，提前转 FP32 不提高 INT8 Tensor Core 的吞吐。因此 FP32 split2 仅做诊断，不安排其性能测试。FP32 epilogue 能减少 FP64 转换/乘法，是有合理动机的待测路径。

候选：原 tuned baseline；由原 kernel 仅替换 finish/gemv 的 FP64 缩放为 FP32 的 epilogue；复用原 quantize/dot、固定 SPLIT=2 的 INT32 对照；同样分块但在 finish 中将两个整数部分和转 FP32 再相加的诊断变体。K=128 时后一分块为空，与 CPU 的 K/2 分块不完全相同；这些小见证的整数均能精确表示，仍核对实际输出而不假定等价。

先跑开发集的两个抵消与两个随机输入；baseline 和相同 split 的 INT32 对照通过且 1024 ULP 现象确认后，才继续其余 25 个保存输入。每个输入保存四条路径的完整输出、CPU 预测、reference/oracle、INT32 部分和与编译 PTX/TTIR/LLVM IR/cubin；另检查公共量化器的 A/scale。诊断值不成为正式验收接口。

只有 FP32 epilogue 编译路径与正确性满足进入条件，才用现有 Timer.batch，在 M=1/64、N=K=4096 做 3 轮与 baseline 对照，轮换顺序。每轮 first-run 单列、5 warmup、60 稳态、200 ms 设备预热、逐次清 2×L2，完整 run 边界的当前流 GPU events。全部输入/答案由原 performance.build_answers 在 CPU 预生成；性能 correctness 复用逐次 FP64 4-ULP 筛查及四次精确 2-ULP 的原协议。这个实验不产生正式 SOL/成绩。

源码基于本机 git HEAD，传到新的远端独立目录，不能覆盖旧远端 checkout（旧 checkout 的 HEAD 不同）。使用已有 qkbench 环境，不安装包。数值分析复用上一轮 analyze.py；GPU 空闲检查与计时复用正式 gpu_state.py/timing.py。运行必须显式设置单个 CUDA_VISIBLE_DEVICES，并在最后回传完整 artifacts。
