# 固定版 QServe G128 的 H100 验证

> 历史实验记录。见[实验索引](../../experiments/exploratory/README.md)。原始轨迹和运行日志留在本地，文中的版本与当轮测量对应。

**VERIFIED｜默认流上 21/21 例与 oracle 相同，非默认流上 21/21 例读到了旧输入。** 21 例使用三个真实投影和七个 M。权重来自 Llama‑3‑8B 第 0 层，激活按层生成。两个方向都建立 CUDA 事件依赖后，真实线性模块恢复 21/21 正确。流依赖需要研究者在批准基线调用协议时明确。

## 环境与构建

|项目|实测配置|
|---|---|
|GPU|共享节点空闲卡 0，NVIDIA H100 80GB HBM3（SXM，700 W），Hopper SM90，81559 MiB，板号 692-2G520-0200-000|
|驱动与工具链|驱动 595.58.03（nvidia-smi 所报 CUDA 上限 13.2），实际 nvcc 12.8.61，PyTorch 2.8.0+cu128，Python 3.10.16，主机 GCC 14.3.0，C++11 ABI=1，Compute Sanitizer 2025.1.0.0|
|来源|QServe `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` 的 `kernels/csrc/qgemm/w4a8_per_group/{pybind.cpp,gemm_cuda.h,gemm_cuda.cu}`，原始入口 gemm_forward_cuda|
|构建方式|仅构建本题扩展，PyTorch cpp_extension.load + Ninja 私有构建目录，MAX_JOBS=2，TORCH_CUDA_ARCH_LIST=9.0，compute_90→sm_90。构建时隐藏 GPU。使用上游 setup.py 的 CXX_FLAGS / NVCC_FLAGS 初始列表；架构与链接参数由 cpp_extension 生成。|
|C++ / CUDA 选项|C++ 为 -g -O3 -fopenmp -lgomp -std=c++17 -DENABLE_BF16 -fPIC。CUDA 为 -O2 -std=c++17 -DENABLE_BF16 --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math --threads=32，-gencode=arch=compute_90,code=sm_90，主机 -fPIC。保留上游对 CUDA_NO_HALF、BFLOAT16、BFLOAT162 的 operators 和 conversions 的六个 -U 宏，完整展开见 build.ninja。|
|加载及资源|构建成功后，首次导入提示环境内 libstdc++ 缺少 CXXABI_1.3.15。在验证进程 LD_PRELOAD 主机编译器配套 libstdc++.so.6 后导入成功。按仓库 docs/hpc.md，在每组运行前检查无计算进程、利用率 0%，CUDA_VISIBLE_DEVICES 仅选空闲卡，未改共享环境。本轮只测正确性。|

[原始启动器与写回](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu#L635) · [构建脚本](../../validation/qserve/build.py) · [运行入口与资源检查](../../validation/qserve/run_h100.sh) · 实际编译命令（本地归档 `../../artifacts/qserve/build.ninja`）

## 每个形状的结果

分派标签来自 CUPTI / torch.profiler 逐例捕获的实际 `dense_kernel0` 模板实参。参数依次是 CTA(M,N,K)、warp(M,N,K)、流水级数和组大小。

|标签|CTA|warp|级数|组大小|
|---|---|---|---:|---:|
|A|32,64,128|32,32,64|3|128|
|B|64,64,64|32,32,64|4|128|
|C|64,64,128|32,32,64|3|128|
|D|128,64,64|64,32,64|4|128|

每行默认流分别用 NaN 与 +Inf 预填 Y，调用后同步设备，与 CPU 侧独立解码 W8 的精确点积逐元素比较。两次预填**每行**均为零残留、零不相等；共 6,895,616 个元素比较两遍。下表还列出独立的非默认流负对照。显式双向事件列来自第二组独立种子、原始层 forward 的实际运行。不同 M 共享同层输入的前缀。

|投影|M|N|K|实际分派|默认流差异 NaN/+Inf|非默认流无事件差异|双向事件差异|
|---|---:|---:|---:|---|---|---:|---:|
|o_proj|1|4096|4096|A|0 / 0|4096|0|
|o_proj|31|4096|4096|A|0 / 0|126976|0|
|o_proj|32|4096|4096|A|0 / 0|131071|0|
|o_proj|33|4096|4096|A|0 / 0|135167|0|
|o_proj|127|4096|4096|A|0 / 0|520190|0|
|o_proj|128|4096|4096|B|0 / 0|524286|0|
|o_proj|129|4096|4096|D|0 / 0|528382|0|
|qkv_proj|1|6144|4096|A|0 / 0|6144|0|
|qkv_proj|31|6144|4096|A|0 / 0|190463|0|
|qkv_proj|32|6144|4096|A|0 / 0|196607|0|
|qkv_proj|33|6144|4096|A|0 / 0|202751|0|
|qkv_proj|127|6144|4096|A|0 / 0|780285|0|
|qkv_proj|128|6144|4096|B|0 / 0|786429|0|
|qkv_proj|129|6144|4096|D|0 / 0|792573|0|
|down_proj|1|4096|14336|A|0 / 0|4096|0|
|down_proj|31|4096|14336|A|0 / 0|126976|0|
|down_proj|32|4096|14336|A|0 / 0|131072|0|
|down_proj|33|4096|14336|A|0 / 0|135168|0|
|down_proj|127|4096|14336|A|0 / 0|520192|0|
|down_proj|128|4096|14336|C|0 / 0|524288|0|
|down_proj|129|4096|14336|D|0 / 0|528384|0|

## 内存与流

- **VERIFIED（所测形状）**。对全部 21 例执行无 kernel 过滤的 Compute Sanitizer memcheck；关闭 PyTorch CUDA 缓存分配器并启用 64 字节 padding，双预填各运行一次，报告 0 errors。独立 synccheck 重放同一矩阵，报告 0 errors。它们分别检查被执行路径中的非法访存和核内同步原语。覆盖范围限于这些形状、输入和这块设备。memcheck 日志（本地归档 `../../artifacts/qserve/sanitizer.log`） · synccheck 日志（本地归档 `../../artifacts/qserve/synccheck.log`）
- **VERIFIED（已定位的流缺陷）**。固定启动宏使用三项 launch 配置，未传入 PyTorch 当前流。非阻塞生产者流先延迟、再把非零 A 写入原本为零的缓冲，随后在同一 PyTorch 流上下文提交原始入口。设备同步后，21 例输出全部为零；6,895,596 个元素偏离预期，其余 20 个原本就是零。等待生产者完成后，默认流重放全部正确。无需调整数值阈值即可重现。[原始 launch 宏](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu#L35) · [逐形状实验](../../validation/qserve/h100.py)
- **VERIFIED（调用方对照）**。调用方在默认流等待生产者事件，再在默认流调用原始线性层，让消费流等待该次默认流工作完成；消费流复制 Y 后只同步消费端事件。21 例全部与独立预期相同。**PROVISIONAL** 建议将这个安排限定在官方基线适配器，并把事件与计时边界交研究者审阅。基准若允许任意当前流，候选的流顺序仍须另行验证。[事件实测](../../validation/qserve/runtime_gpu.py)
- **VERIFIED（其他数值见证）**。原始 CUDA 另跑开发、校准、留出各 13 例，在默认流上对 369,600 个合成输出全部与精确点积加源 epilogue 一致，覆盖极小输出、强抵消、FP16 中点、两阶段舍入和有限极值。[数值结果](qserve_tolerance_calibration.md)

原始逐例记录见 GPU 输出（本地归档 `../../artifacts/qserve/device.json`）、CUPTI 分派（本地归档 `../../artifacts/qserve/trace.json`）、实际模块缓冲与事件（本地归档 `../../artifacts/qserve/runtime.json`）。在另一私有工作目录复现时，将上述三个 CUDA 文件放入 src/，固定版 kernels/setup.py 放入根目录，创建 build/，以构建表中的环境执行 `python build.py .`。把 CPU 校验产出的三个投影 .pt 及运行脚本复制到同一目录，确认空闲卡后依次传入 `device`、`trace`、`memcheck`、`synccheck`。runtime 模式另需 original/ 中的固定版 weight_utils.py、quant_config.py、llama_w4a8_unpad.py、w4a8_linear.py，checkpoint/layer.pt 和 config.json。calibration 模式读取 dev/、cal/、hold/ 的输入。实际运行卡号通过 GPU_INDEX 指定。
