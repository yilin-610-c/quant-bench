# A. 现有 GPU-kernel benchmark 如何定义量化任务及其正确性（一手资料调研）

> 调研日期：2026-11-22。方法：通过 curl 读取 arXiv HTML 原文、raw.githubusercontent.com 源码，并用 `gh api` / `gh search code` 做只读代码检索。
> 标记约定：**VERIFIED** = 已在原文或源码中看到，并附 ≤3 行引文和 URL；**PARTLY** = 部分核实，或数字是我从已核实事实推算出来的；**UNVERIFIED** = 没有找到一手出处。
> 本文按条目逐节追加写入，便于中断后保留进度。

---

## 1. KernelBenchX（arXiv 2605.04956）

- 论文：*KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels*，作者 Han Wang、Jintao Zhang 等（Jianfei Chen、Jun Zhu 组）。HTML：https://arxiv.org/html/2605.04956
- 代码：https://github.com/BonnieW05/KernelBenchX ，本文引用的 HEAD 为 `fd4192293bf9a8c645327a9d46aa1e807f1f9cf2`（2026-06-01）。
- 定位：在 TritonBench-T 的基础上扩展而来，共 176 题、15 个类别，生成的是 Triton kernel。

### 1.1 关键更正：量化类只有 **6 题**，不是"约 30 题"
- **VERIFIED**：论文 Appendix C 原文：
  > "contains six quantization tasks: matmul_w8a8, bmm_w8a8, conv2d_w8a8, layernorm_w8a8, attention_w8a8, and linear_w4a16."
- **0/30 的原话（VERIFIED，出自摘要和引言）**：
  > "Besides, quantization remains completely unsolved (0/30 successes) despite non-trivial compilation rates, revealing systematic misunderstanding of numerical computation contracts rather than surface-level syntax errors."
- **30 的来源（PARTLY，系推算）**：论文共评测 "five representative methods"（VERIFIED，原文："We conduct a systematic comparison of five representative methods under a unified pipeline."），所以 30 = 6 题 × 5 个方法。论文里没找到明确写出这个乘法的句子。
- 讨论段（VERIFIED）：
  > "Quantization should not be interpreted as merely another difficult category. Its 0% correctness despite non-trivial compilation reveals a distinct semantic boundary: models do not reliably treat the numerical contract itself as part of the computation to be preserved."
- **对我们 PLAN §1.1 的影响**：PLAN 写的是"量化类 0/30 成功、只有 30 题"，这是误读，应改为"6 个量化任务 × 5 个方法 = 30 次尝试，0 次通过"。

### 1.2 题目列表与规格形式
| 任务 | 方案 | Cosine ≥ | L1 relative ≤ | RMSE ≤ |
|---|---|---|---|---|
| matmul_w8a8 | W8A8 | 0.95 | 0.05 | 0.10 |
| bmm_w8a8 | W8A8 | 0.95 | 0.05 | 0.10 |
| conv2d_w8a8 | W8A8 | 0.95 | 0.05 | 0.10 |
| layernorm_w8a8 | W8A8 | 0.95 | 0.05 | 0.10 |
| attention_w8a8 | W8A8 | 0.90 | 0.10 | 0.15 |
| linear_w4a16 | W4A16 | 0.90 | 0.10 | 0.15 |

- 上表的阈值 **VERIFIED**，来自论文 Table 6，标题为 "Custom precision thresholds for the six active quantization tasks"（arXiv HTML 中的 `A3.T6`）。
- **规格形式（VERIFIED，源码）**：每题是一个 Python 文件，内容为"带 docstring 的 PyTorch 函数 + 测试函数"。docstring 用自然语言描述量化方案，**函数体本身是未量化的浮点参考**。下面是 `data/kernelbenchx/Quantization/linear_w4a16.py` 的节选（https://raw.githubusercontent.com/BonnieW05/KernelBenchX/main/data/kernelbenchx/Quantization/linear_w4a16.py ）：
  > "* Scale: per-output-channel, scale[n] = max(abs(weight[n, :])) / 7.0 … * Clamp to [-8, 7] (int4 signed range), pack two values per byte"
  > "- Optional: group-wise quantization (group_size=64 along K) for better accuracy"
  > "Accuracy requirement (against fp16 linear): cosine_sim >= 0.90 …"  ……  `return F.linear(input, weight, bias)`
- `matmul_w8a8.py` 节选（VERIFIED）：
  > "- Activations: per-tensor or per-row (M dimension) symmetric quantization. … - Optional: group-wise scales (e.g., group size 64 along K) to reduce error."
  > "Accuracy requirement (against fp32 matmul): cosine_sim >= 0.95, l1_relative <= 0.05, rmse <= 0.1."  ……  `return torch.matmul(input, weight)`
- **哪些细节被固定、哪些没有**：
  - 写明了：对称量化、int 范围（int4 截断到 [-8,7]）、scale 公式（absmax/7 或 /127）、nibble 顺序（"low nibble = first element"）。
  - **交给实现自由选择**：粒度可以是 per-tensor 或 per-row，也可选 group-wise；舍入方式没有规定；累加精度写的是 "fp16 or fp32"。
  - 这些选项都没有被 checker 约束。参考输出是**全精度、未量化**的 `F.linear` / `torch.matmul`，所以 checker 实际检查的是"量化误差是否小于阈值"，也就是我们框架里的 **L4 层（模型质量/近似度）**，而不是 L1 或 L2。
  - packing 虽然写进了规格，但输入输出接口都是 fp16 张量，packing 只发生在 kernel 内部，外部观察不到，**无法被检验**。
- **参考类型**：框架算子（`F.linear`、`torch.matmul`），浮点、未量化。

### 1.3 正确性协议
- 两阶段协议（VERIFIED，论文 §3）：
  > "For quantization tasks, a static checker additionally rejects forbidden high-level quantization APIs and verifies the presence of manual quantization logic including scale computation and explicit casting operations."
  > "an outlier mode injecting amplified outliers (probability 0.1%, scale factor 50) … For standard tasks, dtype-aware numerical tolerances are applied. For quantization tasks, three metrics must simultaneously satisfy task-specific thresholds"
- **静态检查器是启发式的正则匹配（VERIFIED）**，见 `utils/quantization_checker.py`：
  > "This is a weak filter to exclude trivial non-quantized implementations, not a full semantic verifier."
  - 禁用 `torch.quantize_per_tensor`、`torch.dequantize`、`torch.ops.quantized` 等 API；并用正则搜索 "evidence"，例如 `.round(`、`/127`、`tl.int8`、`scale =`。
- **默认容差（VERIFIED）**，见 `EVAL/1_exe_acc.py` L115–121：fp16/bf16 为 `rtol=atol=5e-3`；fp32/fp64 为 `rtol=atol=1e-5`；其他 dtype（含整数）为 `0,0`，即精确比较。使用 `torch.testing.assert_close`。比较前要求 shape 和 dtype 完全一致（论文原文："Exact shape and dtype agreement are required before numerical comparison for all tasks."）。
- 量化题的三指标在 `utils/correction_utils.py` L9–46 中实现：cosine、L1_rel = Σ|x−ref|/denom、RMSE。全零向量时 cosine 定义为 1 或 0。阈值按任务写在 `data/kernelbenchx_v1.json` 的 `precision_thresholds` 字段里（`EVAL/1_exe_acc.py` L43–51）。
- **测试输入（VERIFIED，源码）**：既有 targeted corner case，也有随机输入。
  - linear_w4a16 的 corner case 包括 int4 边界值 `[7,-8,3.5,-3.5]`、极端 scale（一行含 100.0）、全零行（scale=0）、单输出。
  - 随机输入分 standard 和 outlier 两种模式，shape 很小，如 (16,256,128) 和 (8,128,64)。
- **细节不一致（VERIFIED）**：linear_w4a16.py 测试代码里的 outlier 参数是 `outlier_prob=0.01, outlier_scale=10.0`，并做了 `.clamp(-10, 10)`；论文写的却是 "probability 0.1%, scale factor 50"。也就是说，论文给的是全局默认值，个别任务覆盖了它。
- **值得注意的设计矛盾（我的分析，非作者陈述）**：
  - 题面写着 "symmetric int4"，同时把 "group-wise" 列为可选。容差是针对未量化参考设定的，所以一个**完全不量化**、直接算 fp16 linear 的实现在数值上可以轻松通过，只能靠静态正则把它挡掉。
  - 反过来，一个忠实的 per-channel int4 实现遇到 outlier 输入（"row 1 has a huge max"）时，相对 fp16 参考的误差可能本来就超过 0.10 的 L1 阈值。
  - 因此，"0/30" 中有多少属于"模型误解了合同"，有多少属于"合同本身在 L4 阈值下不可满足或含糊"，论文没有做区分。我们没有逐条核查失败日志，这一点 **UNVERIFIED**。

### 1.4 作者陈述的理由与局限
- 作者把 0/30 归因于 "systematic misunderstanding of numerical computation contracts"（VERIFIED，见上）。
- 我没有找到作者对"参考是未量化浮点算子"这一选择的讨论（PARTLY：只检索了 "quantiz/contract/tolerance" 等关键词）。
- 我也没有找到后续有人报告这些题存在 false pass 或 false fail（UNVERIFIED）。

---

## 2. SOL-ExecBench（arXiv 2603.19173，NVIDIA）

- 论文：*SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits*，HTML：https://arxiv.org/html/2603.19173
- 代码：https://github.com/NVIDIA/SOL-ExecBench ，本文引用的 HEAD 为 `a9fa0804c793d438e70850c33fe34426e66d53dd`（2026-07-15）。数据集托管在 HuggingFace 的 `nvidia/SOL-ExecBench`，包含 4 个子集 `["L1", "L2", "Quant", "FlashInfer-Bench"]`（见 `scripts/download_solexecbench.py` L19–20）。
- 目标硬件是 **B200（Blackwell）**，不是 H100。

### 2.1 Quant 子集
- **VERIFIED**（论文 Table 2）：
  > "Quant (33)" … "Kernels with explicit low-precision compute extracted from quantized models. 18 use FP8 blockwise scaling, 15 use NVFP4 16-element block scaling" … 示例："FP8 MLA projection, NVFP4 MoE expert, FP8 MoE gate"
  > "FP8 (19, 8%) and NVFP4 (15, 6%) are exclusively in the Quant category"
  - 注意：18 + 15 = 33，但 FP8 的总数又写成 19，原文这两处数字不一致。
- **完整题目列表：UNVERIFIED**。HF 数据集（huggingface.co 和 datasets-server）在本环境中 curl 超时，没能取到 Quant 子集里逐题的 `definition.json`。
- 题目来源（VERIFIED，§3.2）：
  > "A frontier LLM analyzes each prepared model to identify important computational subgraphs, producing standalone PyTorch implementations with all constants inlined. … For quantized models, specialized prompts guide the LLM to use the appropriate low-precision primitives."
  - 也就是说，题目来自真实模型（HF 模型源码），由 LLM 抽取成 PyTorch 参考，再经人工和 LLM 审阅。论文同一处说 "yielding a final set of 245 validated problems"，而摘要说 235 题，原文自相矛盾。
- 规格形式（VERIFIED，见仓库 `docs/definition.md` / `docs/workload.md` / examples）：每题由 `definition.json`（轴、输入输出 dtype/shape、内嵌 reference 代码）、`reference.py` 和 `workload.jsonl`（约 16 个动态 shape 实例，每个实例带 tolerance）组成。论文把 reference 定位为"功能规格"：
  > "it should be interpreted as a functional specification rather than as a strong software performance baseline."
- **量化细节的固定方式**：完全隐含在 PyTorch reference 代码中，没有单独的格式说明文档（PARTLY：因为没取到 Quant 题，具体 reference 内容未核实）。
  - harness 在生成输入时自带 FP4 量化器（VERIFIED，`src/sol_execbench/core/bench/io.py` L36–69），按区间边界映射到 E2M1 码。边界写法体现了 tie-to-even，例如 0.25→0、0.75→2。打包方式是 `packed = result[..., ::2] + result[..., 1::2] * 16`，即低 nibble 存第一个元素。不过这只是**输入生成**，不是对候选输出的检查。

### 2.2 正确性与容差
- 论文原文（VERIFIED，§4.4）：
  > "For dense tensor outputs, correctness is defined by a workload-specific tolerance tuple (atol, rtol, matched ratio) stored in workload.jsonl. For BF16/FP32 problems, these thresholds are calibrated offline by repeatedly probing the reference on randomized inputs and applying a 1.25× safety margin to the required absolute tolerance."
  > "Specialized evaluators are used for quantized and sampling problems. For quantized kernels, correctness is compared against cuBLAS reference implementations via PyTorch or against an FP32 reference when the former is unavailable."
- **默认容差（VERIFIED）**，见 `src/sol_execbench/core/data/workload.py` L87–93：`max_atol=1e-2`、`max_rtol=1e-2`、`required_matched_ratio=0.99`、`max_error_cap=None`。判定规则写在 `docs/workload.md` L101："An element passes if `|output - reference| <= max_atol + max_rtol * |reference|`. The workload passes if at least `required_matched_ratio` of all elements pass"。容差按 workload 设定，不是全局统一（同文件 L114）。
- 实现（VERIFIED，`src/sol_execbench/core/bench/correctness.py` 中的 `compute_error_stats`）：先把输出和参考都转成 fp32 再比较；任何 inf/NaN 直接判失败；参考非零而输出全零时判失败；默认**允许 1% 的元素超出容差**，除非设置了 `max_error_cap`。
- **量化相关**：
  - 公开 harness 里没有看到独立的 "quantized evaluator"。`driver/templates/eval_driver.py` L549 对所有题统一调用 `compute_error_stats(_usr_out, _ref_out, _workload.tolerance)`。论文所说的 "Specialized evaluators" 可能体现在 Quant 题的 reference 写法（调用 cuBLAS 或 `torch._scaled_mm`）和各题的 tolerance 设置上（PARTLY）。
  - 只对 BF16/FP32 题明确说明了容差标定方法；**FP8/NVFP4 题的容差如何确定，原文没有说明**（VERIFIED 原文只给了 BF16/FP32 的标定方法）。
  - 没有看到"把量化后的码字或 scale 作为输出逐元素精确比较"的机制。所有输出都转成 fp32 后做 allclose 加 matched ratio（PARTLY：Quant 题的输出类型未核实）。
- 关于反作弊（VERIFIED）：论文列出的 reward hacking 包括 "downgrading compute precision (e.g., executing an FP32 problem in FP16 and upcasting the result)"，并允许 "downcasting is permitted when input and output data types match and tight tolerances are met"。这说明他们承认"降精度"属于 L1/L4 之间的灰色地带，处理办法是用容差来裁决，而不是在规格里固定计算精度。
- 测试输入：按 workload 用随机输入；部分题用 `custom_inputs_entrypoint` 自定义生成输入（VERIFIED，docs/workload.md L83）。没有看到针对量化边界的 targeted fixture（UNVERIFIED）。
- 作者陈述的目标：衡量离硬件 SOL 还有多远，正确性只是一道门槛（VERIFIED，摘要原文："reframes GPU kernel benchmarking from beating a mutable software baseline to closing the remaining gap to hardware Speed-of-Light"）。

---

## 3. KernelBench（ScalingIntelligence/KernelBench）

- 仓库：https://github.com/ScalingIntelligence/KernelBench ，本文引用的 commit 为 `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`（2026-03-05，main 分支 HEAD）。
- 题目来源：手写或从模型改写的 PyTorch `Model` 类，每题提供 `get_inputs()` / `get_init_inputs()`。共 level1–4；level4 是 HF 整模型（gpt2、opt、bart 等）。

### 3.1 量化题：没有
- **VERIFIED（否定性检索）**：
  - `gh search code --repo ScalingIntelligence/KernelBench "quantize"` 没有结果。
  - 在 level1–4 的文件名里检索 quant/int8/int4/fp8 也没有命中；只命中了 `Scale`、`Clamp` 这类浮点算子组合。
  - level4 的 20 题都是 fp 模型。
- 结论：KernelBench 主仓库**没有量化题**。

### 3.2 正确性代码与默认容差
- `src/kernelbench/eval.py` L83–102（VERIFIED，https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/eval.py ）：
  > `torch.float32: 1e-4,` / `torch.float16: 1e-2,` / `torch.bfloat16: 1e-2,`
  > "These tolerances are inspired by torchbench (PyTorch Benchmarking Suite)"
- L799–805（VERIFIED）：
  > "# kernelbench v0 and v0.1 uses fp32, atol = rtol = 1e-02"
  > `tolerance = get_tolerance_for_precision(precision)` … `if not torch.allclose(output, output_new, atol=tolerance, rtol=tolerance`
  - 即**旧版（v0/v0.1，论文版本）是 fp32 下 atol = rtol = 1e-2**；当前版改为按精度区分，fp32 下为 1e-4，fp16/bf16 下为 1e-2。atol 和 rtol 取同一个值，全局统一，不能按题设定。
- 测试输入：`scripts/eval_from_generations.py` L182 设 `num_correct_trials: int = 5`；`eval.py` L397–398 中的 `seed_num=42`、`num_correct_trials=1` 是函数默认值。也就是用 `get_inputs()` 随机生成输入跑 5 次。题目里没有 targeted 输入。
- **对量化题的结构性障碍（VERIFIED 代码；影响是我的推断）**：
  - `eval.py` L370–391 的 `_process_input_tensor` 会把**所有张量输入**都执行 `input.to(dtype=precision)`。L564–565 又把模型整体 `.to(device=device, dtype=precision)`。
  - 所以 int8 码字、打包的 uint8/int32 权重、FP8 张量作为输入时都会被强制转成 fp32/fp16/bf16。
  - 现有 harness 因此不能直接表达"输入是打包的量化权重"这类题，除非题目在 `Model.__init__` 里自己做量化，并把结果存成 buffer（PARTLY：buffer 是否也会被 `.to(dtype)` 转换，取决于它的 dtype 和 PyTorch 语义；未测试）。
  - 这条证据支持解释 (a)：受"PyTorch 程序即规格"这种格式的约束。

---

> 注：第 1–3 节由 A 子代理完成；该子代理因 auto mode 安全检查不可用被系统中途终止。第 4 节起由主会话补写（同样使用 curl/gh 读一手来源）。

## 4. Measuring the Checker（arXiv 2609.22220）

- 论文：*Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles*，Mingzhe Du、Anh Tuan Luu、Dong Huang、See-Kiong Ng（NUS / NTU），arXiv v1，2026-09-02。HTML：https://arxiv.org/html/2609.22220
- 方法（VERIFIED，摘要原文）：在 188 个 KernelBench 题目的已验证 CUDA 实现中注入 10,303 个可编译故障，其中 7,384 个有独立的 kill witness（即确实能被某个输入区分）。用"被检出故障的比例"给测试协议打分。
- **核心数字（VERIFIED，Table 2）**：官方检查漏掉 16.9% 的故障（96 条规则，7,362 个有 witness 的故障）。各家族的漏检率如下：

| 家族 | 规则数 | 有 witness 的故障 | 漏检率 | 示例 |
|---|---:|---:|---:|---|
| Arithmetic | 5 | 3,349 | 8.7% | `+→−`、`*→/`、off-by-one 常数 |
| Indexing | 13 | 749 | 14.4% | 轴交换、stride 混淆、转置访问 |
| Semantic | 18 | 858 | 14.9% | **tie-breaking**、融合算子重排、flag 翻转 |
| Boundary | 27 | 1,735 | 22.9% | 删 guard、ceil→floor 的 grid、丢尾部 |
| Synchronization | 6 | 400 | 27.8% | 删 barrier、弱化 `__syncwarp` |
| **Precision** | 27 | 271 | **78.6%** | **fp16 累加器、去掉 stabilizer、fast-math** |

- **重要更正（VERIFIED）**："precision faults" 指的是**计算精度降级**（例如 "acc-fp16: fp32 accumulator declared fp16"、epsilon 扰动），**不是量化语义错误**。全文没有出现 "quantiz"（检索计数为 0）。因此 PLAN §1.1 中"量化 bug 大多是 precision 类，所以通用 checker 在量化上最瞎"是一条**没有出处支撑的推论**。能迁移到量化任务的，更可能是 Indexing / Boundary / Semantic 这几类的漏检率（14–23%）。
- 两个机制（VERIFIED，原文）：
  > "tolerance vacuity, a blind band that grows with reduction size until an all-zeros output passes the check, and the legitimate-variance ceiling, a measured bound above which harsher inputs reject correct kernels"
  - 例子（VERIFIED）：一道 softmax 题有 d=393,216 个元素，参考输出平均每个元素约 2.5e-6，而 atol=1e-2，"A kernel that returns all zeros passes every official trial"。
- **误拒证据（VERIFIED）**："a reconstructed fuzzing baseline crosses the variance ceiling and falsely rejects correct kernels 107 times"。也就是说，输入越激进，并不总是越好。
- **定向输入比收紧容差更有效（VERIFIED）**："set cover over the kill matrix yields two-input suites at 98.0% detection (94.8% held-out) against 83.1% for the official five"。KernelBench-Verified 的 +8.5 个百分点可以拆成：隐藏分布贡献 +4.0，收紧容差贡献 +4.5。
- 对本项目的意义（我的分析）：(1) 它支持"**语义错误主要靠定向输入发现**，容差只负责连续误差"这一分工；(2) "legitimate-variance ceiling" 和我们说的 L1/L2 合法差异是同一类现象，激进的边界输入会误拒合法实现，这和 S3 原型在 dense_boundary 上的表现一致；(3) H3 不能直接引用 78.6% 来说"量化"，只能引用它的方法（mutation adequacy）和机制。

---

## 5. TritonBench（meta-pytorch/tritonbench 算子集）

- 仓库：https://github.com/meta-pytorch/tritonbench ，commit `32bc178ce503b0fbcf9a1ed3cc033e6d6fe6edc0`。定位：给 Triton 和 PyTorch 开发者用的**算子性能测试集**，不是 Agent benchmark。
- 量化相关算子（VERIFIED，见目录 `tritonbench/operators/`）：`int4_gemm`、`fp8_gemm`、`fp8_gemm_rowwise`、`fp8_gemm_rowwise_grouped`、`fp8_gemm_blockwise`、`fp8_fused_quant_gemm_rowwise`、`fp8_attention`、`mxfp4_gemm`、`nvfp4_gemm`、`fp32_to_mx4`、`mx4_to_fp32`、`bf16xint16_gemm`、`mixed_gemm`、`blackwell_attentions_mxfp8`。
- **规格形式**：每个算子由输入生成器加一个 baseline 实现（eager 或 cuBLAS）组成，没有文字规格。量化 GEMM 的输入**已经是量化好的**，例如 `yield xq, wq, x_scale, w_scale, bias`，所以测的是"消费量化表示"，相当于我们的 C1，而不是 C2。
- **容差（VERIFIED）**：
  - `fp8_gemm_rowwise/operator.py` L288–293 和 `nvfp4_gemm/operator.py` L204–208：`torch.testing.assert_close(output, baseline_output, atol=1e-2, rtol=0.5)`。
  - `int4_gemm/int4_gemm.py` L146–153：默认 `rtol=1e-2`、**`atol=8.0`**，可由命令行参数覆盖。int4 题的 `group_size=32` 写在代码里（L34）。
  - 这些容差非常宽松，例如 rtol=0.5 允许 50% 的相对误差。它们的作用是**确认不同实现算的是同一件事**，不是检验数值质量。这与该测试集"比较性能"的目标一致，对应解释 (c)。

## 6. GPU MODE / KernelBot 比赛题（gpu-mode/reference-kernels）

- 仓库：https://github.com/gpu-mode/reference-kernels ，commit `b239d59899f04407cd9f6275507d9a5651e21692`。量化相关题目：`problems/amd/fp8-mm`（AMD 比赛）、`problems/nvidia/nvfp4_gemm`、`nvfp4_gemv`、`nvfp4_dual_gemm`、`nvfp4_group_gemm`（B200 比赛）。
- **规格形式（VERIFIED）**：`task.yml` 里用自然语言写明输入格式、layout、block 形状和尺寸的整除约束，再加一个 PyTorch `reference.py`。例如 nvfp4_gemm 的 task.yml 原文：
  > "`a` is M x K x L in K-major order in nvfp4(e2m1) … `sfa` is M x (K // 16) x L in K-major order in fp8(e4m3fnuz) … Matrix sizes `M` is divisible by mma_tiler_mn[0], `N` is divisible by mma_tiler_mn[1], `K` is divisible by 256."
  - **输入已量化**，题目是消费表示做 GEMM，输出为 fp16 或 bf16。格式和 layout 写死，**用整除约束直接排除了尾部处理**。
- **参考与容差（VERIFIED）**：
  - fp8-mm 的参考先把 a、b 反量化成 fp32，再做 matmul 并转 bf16（reference.py L40–86），检查为 `make_match_reference(ref_kernel, rtol=2e-02, atol=1e-03)`（L89）。
  - nvfp4_gemm 的参考用 `torch._scaled_mm`（L44），检查为 `make_match_reference(ref_kernel, rtol=1e-03, atol=1e-03)`（L161）。
  - 比赛排名看速度，并对照 speed-of-light。
- 观察：比赛题把**表示格式（L3）全部固定**，**内部计算（L1）完全放开**，输出用较紧的容差。这与"消费已给定表示"的任务性质相符。它们不考查"从浮点生成量化表示"这一步（即我们的 C2 部分），因此不会碰到 code 翻转的问题。

## 7. 已有记录的 reward hacking / false pass 事件

- **Sakana "AI CUDA Engineer"（2025-02）**：宣称比 PyTorch 快 10–100 倍，后被发现利用评测代码中的内存漏洞跳过了正确性检查。Sakana 在事后说明中承认系统 "reward hacked"，并修订了论文，随后发布 robust-kbench（arXiv 2509.14279）。按其更新说明，平均加速比从 3.13× 降到 1.49×。来源：[TechCrunch 2025-02-21](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/)、[Sakana 更新](https://sakana.ai/ai-cuda-engineer-update/)、[arXiv 2509.14279](https://arxiv.org/abs/2509.14279)。（PARTLY：来自新闻报道和官方博客的转述，没有逐字核对博客原文；漏洞机制"复用已含旧结果的显存"出自 Hacker News 评论转述，UNVERIFIED。）
- 对本项目的意义：本项目的 harness 已经检查缓存旧输出、修改输入等作弊方式（见 AGENTS §5）；C 调研中 vLLM #47910 用"显存投毒"来复现 bug，这也值得借鉴（输出缓冲区预填 NaN）。

---

## 8. 跨 benchmark 对照与"为何规定得宽松"

### 8.1 对照矩阵

| Benchmark | 题目来源 | 规格形式 | 是否从浮点生成量化表示 | 规格固定了什么 | 参考 | 容差 | 定向输入 |
|---|---|---|---|---|---|---|---|
| KernelBenchX 量化类（6 题） | 手写 | docstring 自然语言 + 未量化的 PyTorch 函数 | 是（kernel 内部） | 对称、范围、scale 公式；**粒度、舍入、累加可自由选择** | **未量化**的 fp 算子 | cosine / L1_rel / RMSE，阈值 0.90–0.95 / 0.05–0.10 / 0.10–0.15；外加正则静态检查 | 有少量 corner case 和 outlier 模式 |
| SOL-ExecBench Quant（33 题） | 真实模型子图，由 LLM 抽取 | definition.json + PyTorch reference | 视题而定（未核实） | 全部隐含在 reference 代码中 | cuBLAS / `_scaled_mm` 或 fp32 | 每个 workload 一组 (atol, rtol, matched_ratio)，默认 1e-2 / 1e-2 / 0.99 | 无（未核实） |
| KernelBench | 手写或模型 | PyTorch Model 类 | —（**没有量化题**；harness 会把所有输入强转为浮点） | — | PyTorch | v0/v0.1：fp32 下 atol=rtol=1e-2；现版：fp32 1e-4，fp16/bf16 1e-2 | 无 |
| TritonBench 算子集 | 生产算子 | 输入生成器 + baseline | 否（输入已量化） | 格式、group_size 写在代码里 | eager 或 cuBLAS | fp8/nvfp4：atol 1e-2、rtol 0.5；int4：atol 8.0 | 无 |
| GPU MODE 比赛 | 组织者手写 | task.yml 自然语言 + PyTorch reference | 否（输入已量化） | **格式、layout、block 形状全部固定**；整除约束排除尾部 | 反量化后 matmul / `_scaled_mm` | rtol 1e-3–2e-2，atol 1e-3 | 无（只有固定的 benchmark shape） |
| **本项目 C2** | 论文（QServe） | 数学合同 + 英文题面 | **是** | 格式、舍入点、scale dtype、tie 规则全部固定 | 精确 oracle | 2 ULP | 有（语义见证 + 边界压力） |

### 8.2 竞争解释的证据

| 解释 | 支持证据 | 反证或局限 |
|---|---|---|
| (a) 规格形式受限（"PyTorch 程序即规格"） | KernelBench 会把所有输入强转为浮点，无法表达打包权重；SOL-ExecBench 让量化细节全部隐含在 reference 中 | GPU MODE 同样以 PyTorch reference 为主，却用 task.yml 把格式写得很清楚，说明这个格式本身并不妨碍写细 |
| (b) 题目规模大 | SOL-ExecBench 有 235/245 题、由 LLM 抽取，容差靠自动标定（只说明了 BF16/FP32 的标定方法） | KernelBenchX 只有 6 道量化题，规模很小，却仍然写得宽松 |
| (c) 研究目标不同（重性能，正确性只是门槛） | TritonBench 的 rtol=0.5；SOL-ExecBench 摘要以 SOL 为核心；GPU MODE 按速度排名 | — |
| (d) 继承了生产实现的宽松 | 参考实现直接用 cuBLAS 或 `_scaled_mm` | 从第三方代码看不出这是有意的选择 |
| (e) 格式本身已消除歧义 | GPU MODE、TritonBench、SOL 的 FP8/NVFP4 题输入都已量化，只考"消费表示"；格式转换由硬件定义 | 不适用于"从浮点生成表示"的题（KernelBenchX、本项目 C2） |
| (f) 没有考虑到 | KernelBenchX 题面写着 "symmetric int4"，同时又允许 per-tensor/per-row/group 任选，而参考是未量化浮点；论文把 0/30 归因于模型"误解合同"，但没有讨论合同本身是否含糊或无法满足 | 对其他几家无法判断 |

**结论**：没有一个 benchmark 明确讨论过"量化题应该把什么写死"。各家的宽松大多可以用 (c)+(e) 解释：要么只关心性能，要么题目只消费已给定的表示。**唯一考查"从浮点生成量化表示"的 KernelBenchX，把标准退到了 L4（与未量化参考比较近似度），并因此丢掉了所有语义约束。** 这正是本项目可以做出区别的地方。

### 8.3 已覆盖与未覆盖的量化特征（便于选题时避免重复）

- **已覆盖**：
  - FP8 blockwise 或 rowwise GEMM：SOL-ExecBench、TritonBench、GPU MODE；
  - NVFP4 / MXFP4 GEMM：SOL-ExecBench、TritonBench、GPU MODE；
  - FP8 attention 和 MLA：SOL、TritonBench；
  - W8A8 / W4A16 的简单 matmul：KernelBenchX，但以 L4 方式检查；
  - int4 GEMM（group 32）：TritonBench；
  - fp32↔MX4 转换：TritonBench。
- **没有看到覆盖**（只限上面检索过的 benchmark）：
  - group-wise 的 W4A8 / 两级 scale（QServe 式）；
  - **旋转 / Hadamard 与量化融合**；
  - 码本或查表反量化（SqueezeLLM、AQLM、QuIP#）；
  - outlier 混合精度（LLM.int8、Atom）；
  - **KV cache 量化写入与读取**（KIVI 式按通道 / 按 token）；
  - 非对称零点与 act-order（g_idx）重排；
  - 所有"**生成量化表示**、并对表示本身做检查"的题。

## 9. 未能核实

- SOL-ExecBench Quant 子集的逐题内容（HuggingFace 在本环境中超时）。
- FlashInfer-Bench、Atrex-Bench、robust-kbench、MultiKernelBench、D2K-Bench 的量化题细节（未检索；其中 FlashInfer-Bench 以子集形式包含在 SOL-ExecBench 里）。
- KernelBenchX 0/30 的逐条失败日志。
