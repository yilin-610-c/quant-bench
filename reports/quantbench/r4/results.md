# R4 封闭资源 Agent Pilot

> 历史实验记录。见[实验索引](../../../experiments/exploratory/README.md)。原始轨迹和运行日志留在本地，文中的版本与当轮测量对应。

两题均用 DeepSeek Flash thinking，分别从零开始，各交两次。模型只收到评审通过的单题题包和本题首轮开发反馈。四次请求均使用同一配置。H100 80GB HBM3（SM90），驱动 595.58.03，PyTorch 2.8.0+cu128，Triton 3.4.0，CUDA 12.8。评测提交 `a9f1970`，题包 `d377eb2`。默认 CUDA 流上计时整次调用，每个形状、每种缓存状态各预热 10 次、采样 100 次。[实验协议与形状](protocol.md) · [逐形状测量](timing.csv)

## 选择与有效成绩

两题均取得有效成绩。下表按 workload 计数，同一 workload 的双预填、更换输入和计时重放合计一次。几何平均对每个公开性能 workload 等权。速度比为官方中位延迟除以候选中位延迟，1 以上表示快于官方。

|任务与提交|开发正确性|公开性能含正确性|冷 L2 延迟几何平均 (µs)|私有正确性|整题速度比（冷 / 热）|
|---|---:|---:|---:|---:|---:|
|GEMM 1，选中|7/7|6/6|113.27|28/28|0.360× / 0.353×|
|GEMM 2|7/7|6/6|142.27|未入选|—|
|SiLU 1|3/3|4/4|33.82|未入选|—|
|SiLU 2，选中|3/3|4/4|17.39|3/3|1.285× / 1.198×|

官方 GEMM、SiLU 的冷 L2 延迟几何平均分别为 40.82 和 22.35 µs。全部必需检查完成后才赋予表内整题成绩，所有记录的 SOL Score 均为 `null`。私有阶段只有选定提交执行了计算，两题所有私有 case 的实际 seed 及其输入更换用 seed 均与本题公开 seed 错开。SiLU 入选版本在本次私有抽样中 codes、scales 均与独立真值逐元素相等。开发正确性（本地归档 `dev.jsonl.gz`） · 完整延迟样本（本地归档 `performance.jsonl.gz`） · 私有结果（本地归档 `private.jsonl.gz`）

## 实现变化与问题归属

**GEMM。** 首次提交在一个 Triton kernel 中按物理索引读 nibble 和组元数据，解码后用 `tl.dot` 做整数点积，并在写回前乘行和通道尺度。第二次提交改为在每次调用中用 `torch.empty` 分配 K×N 的 INT8 临时矩阵，用一个 Triton kernel 解码整张矩阵，再用另一个 kernel 做 GEMM。两版均使用形状分块、通过全部公开要求。第二版在六条公开性能用例上都更慢，三个投影的 PyTorch 可见峰值工作区从 0 增至 16、24、56 MiB。两轮的差距来自候选实现选择；计时覆盖中间分配、转换及所有计算。只有公开记录参与选择。第一版源码（本地归档 `gemm/s1-solution.json`） · 第二版源码（本地归档 `gemm/s2-solution.json`） · 选择记录（本地归档 `gemm/selection.json`）


**SiLU + Mul + Dynamic A8。** 第一版以 Triton 实现逐行融合，用行宽选择 kernel，缓存形状计划。第二版在 Python 模块导入时用 PyTorch 的 `load_inline` 构建 CUDA C++ 扩展，实测形状每行一个 1024 线程块，FP16 中间值暂存于共享内存，warp shuffle 与共享内存完成归约。它保留构建失败时的 Triton 路径。监督进程在开发、性能与私有 Worker 内均观察到候选扩展映射；编译在计时外。四个模型形状的第二版冷缓存中位延迟为 13.97–21.38 µs，均快于本轮官方双 kernel。第一版具有额外的宽行分支，第二版的 Triton 回退将块长封顶在 32768，对更大 I 的尾部覆盖不足；本轮实际评测最大 I=14336。该源代码限制归于提交，本轮仍依照约定 workload 计分。第一版源码（本地归档 `swiglu/s1-solution.json`） · 第二版源码（本地归档 `swiglu/s2-solution.json`） · 选择记录（本地归档 `swiglu/selection.json`）

**题面与 Checker。** 首次 GEMM 的输出在公开及私有记录中与独立真值逐元素一致。SiLU 第一版的公开结果有少量 codes 与单点 Reference 不同，逐输出区间将其判为合法；scales 全部精确匹配。Agent 只用公开题包即可实现打包布局、两次 FP16 舍入及逐输出接口。首轮样本量只支持上述 workload 的结论。GEMM 第一版没有在文字中单列 kernel 与库说明，操作者从原样打包的源码补录。

**Runner。** 原始预检三次将 1%–2% 的瞬时活动报告到 build 阶段，涉及 GEMM 首次开发、第二次性能、首选版本私有启动。三次均发生在候选 build / invocation 和 fixture 校验之前。操作者保留作废记录，等空闲再运行同一源码，未把预检失败写入模型反馈。三次均计入 H100 时长。私有轮仅有一次实际执行候选。评测与 CUDA events 边界保持一致。Worker 账目给出每个阶段的墙钟和 CUDA 延迟，未单独计量 Triton JIT 或原生编译用时。资源记录（本地归档 `gpu.jsonl`）


## 用量与复核

4 次 API 请求均正常返回，无传输重试，最高时段按实际缓存命中估算 **$0.157434**；将全部输入按未命中计为 **$0.166503**，总预算 $2。H100 累计 **302.31 秒 / 1,800 秒**（含两次官方测量共 88.42 秒和三次预检拒绝）。GEMM 两次提交分别占 48.55、29.29 秒，SiLU 两次分别占 19.96、116.08 秒，入选者含私有评价。题包发出至私有评价结束均在每题 20 分钟内。CPU CI 在运行提交通过 528 项、跳过 42 项；旧 C2 dev 25/25 通过。[模型配置](../../../configs/agents/deepseek_flash_thinking.json) · 四次响应及 token 用量（本地归档 `generation.json`） · 逐次 H100 用量（本地归档 `gpu.jsonl`）

研究者可在本目录的 `gemm/` 与 `swiglu/` 中逐轮核查 `s*-messages.json.gz`（输入的完整消息及全部题包文件）、`s*-reply.txt`（公开答复原文）、`s*-solution.json`（含原样源码及入口）、`feedback.txt` 与 `selection.json`。第二版 SiLU 以 Python 入口及 Triton 回退打包，清单标签为 Triton；计时执行的是其内嵌的 CUDA C++。逐输出检查、峰值工作区、p10/median/p90、每次延迟采样与环境保留在逐 workload 记录。操作者的 `artifacts/r4/` 还保留独立进程日志、预检拒绝原始行、私有实际种子、打包与复算脚本。上述研究材料均在 Agent 题包之外。
