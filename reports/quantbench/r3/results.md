# R3 首批量化任务验收

> 历史实验记录。见[实验索引](../../../experiments/exploratory/README.md)。原始轨迹和运行日志留在本地，文中的版本与当轮测量对应。

两份 Agent 题包均可独立运行样例。GEMM 已补全变量、布局索引、实际验证域及计时口径；SiLU + Mul + A8 包含两次 FP16 舍入的公开 Reference 和逐输出判定代码。研究者可据此启动小规模、人工控制的 pilot。[GEMM 题包](../../../examples/quantbench/gemm/problem.md) · [SiLU 题包](../../../examples/quantbench/swiglu/problem.md) · [Pilot 计划](pilot.md)

## Task 1

R1 三个真实 runtime 权重不再变换。新增两阶段保护量化普通档、QKV 多尺度档、ABI 定向组和固定通道离群激活。官方 GEMM 通过 7/7 个合成正确性 workload，包括三个新增样本。本轮未重测 R2 的 GEMM 延迟。真实 QKV 的 CPU 复算显示 R2 判据能识别 FP16 早乘：整次调用中 436,549/786,432 个输出超限，V 分片是 130,308/131,072。Gemini 使用的宽松对照在同一调用上为 0 个超限。保持当前 GEMM 政策。官方合成评测记录（本地归档 `gemm.jsonl.gz`） · [调研取舍与复算](../../../docs/research/workload/integration.md)

## Task 2 正确性与性能

固定 OmniServe `02b2925` 的两个 CUDA 源文件、依赖头和上游编译选项原样构建。薄 C++ binding 在 run 内分配 FP16 中间张量，依次调用 silu_and_mul 和逐行 invoke_quant。独立 Triton 候选每行使用一个 program，在寄存器中保留两处 FP16 舍入。两个入口都由相同 Python worker 启动，官方原 Python 模块的逐层调度用这个 binding 取代；测量对象是提交的整次 run。[原始调用位置](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/activation.py#L66) · [融合候选](../../../benchmark/solutions/fused_swiglu.py)

- **官方与融合各通过 9/9 个 workload。** 涵盖小形状、Llama-2-7B 的 I=11008 和 Llama-3-8B 的 I=14336。输入为有限合成 FP16，覆盖 Gaussian、Student-t 和稀疏位置离群。每个 workload 统计原 seed 和相同地址更换数据后的 seed，各取一次输出，排除重复预填及计时重放。
- 这 18 批输入共 14,849,984 个 codes、1,180 个 scales。与独立 NumPy 真值逐元素比较，官方有 59 个 codes 不同，融合有 4 个，最大差均为 1；两者的 scales 均精确相等。逐输出区间在 529 个码位和 3 个行尺度位置允许不止一个可表示值；所有观测值均落入各自区间。原始记录保留每次检查的差异和界外数。官方记录（本地归档 `official.jsonl.gz`） · 候选记录（本地归档 `fused.jsonl.gz`）
- Checker 先对 SiLU 的 FP32 算法误差作显式估计，保留两个离散 FP16 舍入，再传播到行最大值、码和尺度。区间端点是公开的 pilot 建模假设。逐元素判定不能保证不同元素选择了同一条内部舍入路径。首次实现中区间除法的上界误选分母，导致两条 workload 的 Oracle 自检失败；已纠正正负号对应的分母并用两种符号回归。误差系数未改动。本表仅使用修正后的干净提交。[公开判定公式](../../../examples/quantbench/swiglu/rounding.py)

实测提交 `5328c48`，H100 80GB HBM3（SM90），驱动 595.58.03，CUDA 12.8，PyTorch 2.8.0+cu128，Triton 3.4.0。默认流 CUDA events 包围整次 run，基线中间分配及两次 launch 在内。冷热条件各预热 10 次并采样 100 次，下表为冷 L2 中位延迟，单位 µs。速度比定义为官方延迟除以融合延迟。

|I|M|输入|官方双核|融合单核|速度比|
|---:|---:|---|---:|---:|---:|
|11008|1|Gaussian|17.12|32.45|0.528×|
|11008|32|离群|19.25|35.94|0.536×|
|11008|256|Gaussian|24.74|35.44|0.698×|
|14336|1|Gaussian|19.17|34.42|0.557×|
|14336|32|离群|20.62|34.08|0.605×|
|14336|256|Gaussian|27.46|34.45|0.797×|

六个模型形状的冷、热缓存实测均以官方更快。I=14336、M=256 时官方可观测峰值工作区为 7,340,032 字节，恰等于 FP16 中间数组；融合候选为 0。该统计只覆盖 PyTorch 分配器，无法据此归因延迟差异。单卡资源窗口从首次启动到全部结束为 353 秒，含预检拒绝、排查及重跑，预算为 3,600 秒。最终卡号 3，启动前利用率 0%、4 MiB，无其他计算进程，最终三项运行共 118 秒。[逐形状冷热 p10/median/p90](swiglu-latency.csv) · [资源与软件环境](resource.json)

## 可用范围

两道题可用于首次 pilot。Task 2 的逐输出策略限本轮有限输入、有限中间结果、非零 amax 和有限非零 scale 的域；未校准全零行、全部次正规边界或跨平台最终容差。模型形状来自真实配置，激活均为合成。本轮未运行 Agent API，SOL Score 保持空值。

本地 CPU CI 在 Python 3.11、PyTorch 2.11.0+cpu 下 528 项通过、42 项按条件跳过，旧 C2 dev 25/25 通过。两份导出题包均已在 CPU 运行独立样例。发布前已检查仓库内 Markdown 链接与 pilot workload 选择。

发布题包时将尺度区间与公开的正有限 FP16 域显式取交集。对全部 18 批实测输入逐元素重算，codes 和 scales 的上下界与测量提交完全一致。I=16 仅为已执行的小样例；原始归约使用整 warp shuffle 掩码，这一结果不能外推到所有非完整 warp 的宽度。
