# C. 生产级量化 kernel 真实 bug 挖掘

> 状态：已完成（2026-11-22），共 39 条 bug，另有 14 条“测试放宽/收紧”的证据。表中每一行的链接都实际用 `gh pr view` / `gh issue view` / `gh pr diff` 打开过；“判断”列是我的推断，不是原文。

## 方法与检索查询

- 工具：只读 `gh` CLI（`gh search prs --merged`、`gh api "search/issues?q=..."`、`gh pr view --json title,body,mergedAt,files`、`gh pr diff`、`gh issue view`）。
- 原计划查询（第一轮占位稿留下的）："fix marlin wrong output"、"fix awq dequant"、"fix gptq act_order"、"fix fp8 scale"、"fix zero point"、"fix int4 kernel accuracy"，再加上任务书给的关键词（g_idx、pack/unpack、interleave、overflow、tail、k not divisible、hadamard、kv cache quant 等）。
- 实际用法：长查询经常返回空，所以改成短关键词并限定标题，如 `gh api "search/issues?q=repo:vllm-project/vllm+is:pr+is:merged+in:title+marlin+fix&sort=created&order=asc"`。实际执行的查询见文末“检索记录”。
- 纳入标准：有合并的修复（或有维护者确认的根因），并且量化 kernel 或它的 quant/dequant/打包逻辑算出了错误或不准确的数值。排除纯构建、安装、OOM、性能问题，以及纯 crash/IMA（非法内存访问）且没有数值错误描述的问题。

## Bug 表

| # | Repo / 链接 | 日期（合并） | 量化方案 | 故障类别 | 根因（一句话） | 如何发现 | 既有测试是否漏检 | 修复 | 随机输入 allclose 能否抓到（判断） |
|---|---|---|---|---|---|---|---|---|---|
| 1 | vllm [#8741](https://github.com/vllm-project/vllm/pull/8741) | 2024-09-29 | GPTQ W4/W8 Marlin MoE，act_order | group indexing / stride | 每个 expert 的 scale 指针偏移按 `prob_k/group_size` 计算；在 `is_k_full=False`（TP 切分 K 后）的情况下，实际组数 `num_groups` 不等于这个值，导致 expert>0 读到错误的 scale；scale 缓存大小也少算了一半 | 开发者修复（PR 未写明来源） | 是：测试原本没有对 `is_k_full` 做参数化，PR 加上了 `is_k_full∈{True,False}` | 改用 `num_groups*prob_n/8*expert_idx`，并加 TORCH_CHECK | 判断：能抓到，但前提是测试覆盖“act_order + K 被切分 + 多个 expert + 各 expert 的 scale 不同”；单 expert 或 K 完整时触发不了 |
| 2 | vllm [#10464](https://github.com/vllm-project/vllm/pull/10464) | 2024-11-20 | GPTQ 2:4 稀疏 Marlin（W4A16） | shape/tail（tile 配置） | 当 M 很大时（>256）选中 `thread_k=32, thread_m=512` 这个 tile 配置，结果出错（PR 原话 “this is broken, TODO figure out why”） | 修复者称 “returning incorrect results for large M” | 是：原测试形状最大 M=67；PR 新增了 (257,13,11)、(658,13,11) | 删掉这个 tile 配置，并加 dtype 检查 | 判断：只要 M>256 就能抓到（错误很大）；关键是形状要覆盖每一种 tile 分派分支 |
| 3 | vllm [#33972](https://github.com/vllm-project/vllm/pull/33972)（修复 issue #33560、#33461） | 2026-03-27 | NVFP4 / W4A16 Marlin，fp16 激活 | accumulation overflow / 动态范围 | 激活为 fp16 时，GEMM 输出超出 fp16 的动态范围，溢出成 Inf/NaN | 用户报告 + lm_eval（lambada）在 fp16 下崩溃，bf16 正常 | 是：kernel 单测用的是小幅度随机输入 | GEMM 前对输入做动态缩放 | 判断：randn 输入抓不到；需要真实激活的幅度（大 outlier 或大 K 累加），并且要检查 NaN/Inf |
| 4 | vllm [#1295](https://github.com/vllm-project/vllm/pull/1295)（修复 issue #1236） | 2023-10-11 | AWQ W4A16 GEMM（split-K） | accumulation overflow / int32 索引溢出 | 输出指针按 `blockIdx_z * M * OC` 计算，用的是 int32；Mistral 的 OC=28672 时，M 超过约 10.7k 就溢出 | 用户报告长序列（prefill M 大）时输出出错 | 是：单测的 M 很小 | 改成 `static_cast<long long>` | 判断：小形状随机测试抓不到；需要 M·OC·split 超过 2^31 的大形状（可以只在一个“大形状 smoke”上测） |
| 5 | vllm [#13227](https://github.com/vllm-project/vllm/pull/13227) | 2025-02-14 | AWQ W4A16 GEMM | shape/tail（N 不是 128 的倍数） | `m16n64k32` kernel 写回结果的循环写死了 `ax1_0_1 < 4`（对应 N=128），N=64 时写回的列错位 | 开发者拿 AutoAWQ_kernels 做参考对比（输入用单位阵 `torch.eye`），发现结果不同 | 是：没有覆盖 N%128≠0 的形状 | 循环上界改成 `N/32` | 判断：只要测到 N=64（或 N%128=64），随机输入就能抓到（错误很大）；PR 用 identity 输入，可以直接看出反量化后的权重 |
| 6 | vllm [#30719](https://github.com/vllm-project/vllm/pull/30719) | 2025-12-29 | GPTQ（exllama 风格 q_gemm.cu），ROCm 上暴露 | race/synchronization | 输出由 `blockIdx.z==0` 的 block 在 kernel 内清零，其他 z-block 用 atomicAdd 累加；`__syncthreads` 不能跨 block 同步，所以出现竞争 | ROCm 测试 / 开发者；PR 写到 “numerical errors up to 45x”，K>128 时出现，集中在 m-block 边界的行 | 是：结果取决于调度，在 NVIDIA 上可能长期没暴露 | host 端用 `torch::zeros` 预清零，删掉 kernel 内的清零 | 判断：K>128 时随机输入通常能抓到，但不稳定（依赖调度）；需要多次重复运行 + K≥多个 block |
| 7 | vllm [#45656](https://github.com/vllm-project/vllm/pull/45656)（回归来自 #43409） | 2026-06-18 | GPTQ/AutoRound 对称 INT4 MoE（Marlin） | zero-point | 重构时删掉了 `is_sym` 守卫，对称量化模型也把没有意义的 `qzeros` 传给 Marlin，被当作非对称的零点使用 | 回归后用户/开发者发现输出错误（Autoround 模型） | 是：kernel 单测本身没错，错在调用层的参数组装（对称和非对称的分派） | 恢复 `is_sym` 守卫 | 判断：kernel 级 allclose 抓不到（kernel 是对的）；要做“端到端层级”测试，并且对称模式下 qzeros 要填非默认值，才能暴露 |
| 8 | vllm [#30292](https://github.com/vllm-project/vllm/pull/30292) | 2025-12-12 | FP8 per-token-group 动态量化（ROCm e4m3fnuz） | rounding/conversion（饱和值域） | fnuz 平台上 fp8 的 min/max 直接用 `finfo`（±240），没有用约定的 ±224，scale 与其他实现不一致，并导致精度问题 | CI 测试失败 + 不同实现之间对不上 | 部分是：原测试的 scale 容差是 `rtol=1e-9, atol=1e-8`，修复后“just barely out of range”，于是**放宽**到 `rtol=2e-7, atol=2e-8` | 改用 ±224，并放宽 scale 比较的容差 | 判断：随机输入能抓到“值域常数用错”（scale 会按 240/224 的比例整体偏移约 7%）；但 scale 本身的逐元素比较需要 fp32 量级的容差，`1e-9` 过严 |
| 9 | vllm [#34914](https://github.com/vllm-project/vllm/pull/34914) | 2026-02-19 | FP8 block-scale MoE（FlashInfer CUTLASS，Hopper） | scale dtype/precision（极端 scale 值） | 有些“死”expert 的 block scale 接近 1e-23，kernel 输出 NaN，而不是接近 0 的值 | 模型（Qwen3.5-397B-FP8）输出乱码；换 Triton kernel 就正常 | 是：单测的 scale 都在正常范围 | 在 vllm 侧把很小的 block scale 截断（clamp） | 判断：随机 scale 抓不到；测试要专门构造极小/次正规（subnormal）scale、全零 block，并检查 NaN |
| 10 | vllm [#37054](https://github.com/vllm-project/vllm/pull/37054) | 2026-03-18 | FP8 KV cache（MLA、FlashInfer） | scale 语义 / 广播（用错了哪个 scale） | FlashInfer 在 bf16 KV 下也无条件乘 q/k/v scale；MLA 路径里 k_scale、v_scale、k·v 三种用法混在一起 | 生成乱码 | **是，原文明确写了**：“The current tests are passing because the qkv_scales are mocked to be 1.0, which silently avoids this bug” | 统一只用 k_scale；测试里把 v_scale 设为 NaN，保证“一旦被误用就出错” | 判断：scale=1.0 的测试必然漏检；需要 scale≠1（最好每个 scale 用不同的非 1 值），并用 NaN 当“毒值”来检测不该被用到的参数 |
| 11 | vllm [#37329](https://github.com/vllm-project/vllm/pull/37329) | 2026-03-20 | W8A16 / W4A16 per-channel（Conch Triton kernel） | granularity/broadcast（per-channel 的哨兵值） | 把 `group_size=-1`（表示 per-channel）直接传进 kernel，算出 `stride_mul = 64/-1 = -64`，第一个之后的 K-block 都从负偏移读 scale；原文：“silently corrupt output (no crash)” | 用户跑 per-channel 模型，输出乱码（“Silver Silver Silver…”） | 是：没测 per-channel 这条分派路径 | 在调用层把 -1 映射成 K | 判断：只要测到 group_size=-1 且 K>BLOCK_K，随机输入就能抓到（错误大）；关键是要覆盖粒度的每一种取值，包括哨兵值 |
| 12 | vllm [#39705](https://github.com/vllm-project/vllm/pull/39705) | 2026-04-13 | GPTQ W4A16 G32（Triton，ROCm） | granularity / group indexing | 一个 BLOCK_K tile 只取一个 group 的 scale/zero；launcher 没有强制 `BLOCK_K <= group_size`，G32 时 tile 尾部的行用了错误 group 的 scale | 用户发现模型在 10K+ token 的 agent 工具调用里循环、做幻觉操作；原以为是“模型本身就这样” | 是：原文 “silently corrupts”；模型并没有完全乱码，所以表现得像精度略差 | 强制 BLOCK_K ≤ group_size | 判断：只要 group_size < BLOCK_K、并且每个 group 的 scale 差异明显，随机输入能抓到；如果 scale 都差不多（比如由同一分布的随机权重量化得到），误差可能落在容差附近。**这类粒度错误在模型层面表现为“轻微变笨”，很难靠端到端评测发现** |
| 13 | vllm [#45072](https://github.com/vllm-project/vllm/pull/45072) | 2026-06-10 | GPTQ act_order（desc_act，g_idx 重排） | layout/permutation（act-order） | Conch kernel 不支持 g_idx 重排，但仍然可能被选中，于是 g_idx 被静默忽略 | ROCm CI 上 `test_quant_model_lora` 失败；CUDA 上因为 Marlin 优先被选中而没暴露 | 是：kernel 选择顺序掩盖了问题 | 有 g_idx 重排时跳过 Conch | 判断：只要 g_idx 是真正打乱的排列（不是单调递增），随机输入就能抓到；g_idx 等于 `arange//G` 时是退化情况，抓不到 |
| 14 | AutoGPTQ [#325](https://github.com/AutoGPTQ/AutoGPTQ/pull/325)（合并后被 [#354](https://github.com/AutoGPTQ/AutoGPTQ/pull/354) 回退） | 2023-09-26 合并 / 09-27 回退 | GPTQ 非对称 INT2/3/4/8 打包 | zero-point（存储约定） | 打包时执行 `zeros -= 1`、解包时再 `+1`（历史约定）；当非对称零点为 0 时，减 1 变成 -1，按位截断后成了 2^b-1，零点被破坏，所以 `sym=False` 实际上不可用 | 贡献者发现关闭 sym 后 ppl 异常 | 是：kernel 与打包函数一起测（自洽），两边用的是同一个约定，所以测不出来 | 删掉 ±1；但因为与旧 checkpoint 和 exllama kernel 不兼容，次日被回退（原文 “it may breaks exllama kernels”） | 判断：在“自己打包、自己解包”的往返测试里抓不到；需要用独立的参考实现，并且零点覆盖边界值 0 和 2^b-1。**这说明合同必须写明零点的存储约定（是否带 -1 偏移）** |
| 15 | bitsandbytes [#1160](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1160)（关联 issue [#1157](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1157)） | 2024-04-02 | NF4/FP4 blockwise 量化 | other（模板分派参数错误）/ 只在特定 block 大小出现 | 只有 `blocksize==4096` 这个分支实例化 `kQuantizeBlockwise` 时把 `DATA_TYPE` 写死成 0，忽略了 fp4/nf4，按错误的码本量化；其他 blocksize 的分支都正确 | 用户请求更大 blocksize 时，作者顺带发现 | 是：原测试 `test_fp4_quant` 只测 blocksize=64、fp4 | 改模板参数；测试扩展为 {fp4,nf4}×{64…4096}，并且**按 blocksize 分档放宽 err/relerr 阈值**（原文 “With larger block sizes, we can expect this to blow up. At blocksize>=1024, don't even bother looking at relerr.”） | 判断：随机输入能抓到（码本错误时误差很大），前提是参数网格覆盖每个分派分支。注意：这里的测试是“往返误差统计（mean err）”，不和参考实现逐元素比较，对细微的语义错误（比如舍入方向）不敏感 |
| 16 | bitsandbytes [#1061](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1061) | 2024-02-14 | 分位数估计（用于构造 NF4 之类的码本） | race/synchronization | `kEstimateQuantiles` 少了一次同步步骤，在 ROCm 上给出意外的结果 | 移植到 ROCm 时发现 | 是：在 CUDA 上调度恰好没暴露 | 加同步 | 判断：随机输入 + 多次运行可能抓到；最好比较多次运行的结果是否一致（确定性检查）+ 换硬件 |
| 17 | AutoAWQ [#383](https://github.com/casper-hansen/AutoAWQ/pull/383) | 2024-03-02 | AWQ W4A16 GEMM 模块 | other（epilogue：bias 加了两次） | 内部已经加过 bias，`forward` 末尾又执行了一次 `out + self.bias` | 维护者修复（PR 无描述） | 推测是：带 bias 的层很少（Llama 系列没有 bias），测试多半用 bias=None | 删掉重复的加法 | 判断：只要 bias≠0 且量级不小，随机输入就能抓到；bias=None 或 bias≈0 时抓不到。**epilogue 里的可选项（bias、激活、输出 scale）必须用非零值测试** |
| 18 | AutoAWQ [#519](https://github.com/casper-hansen/AutoAWQ/pull/519)（关联 #498、#516） | 2024-06-24 | AWQ 量化算法（缩放搜索） | scale dtype/precision（fp16 值域） | 权重缩放后部分 mlp 权重超出 fp16 范围，加载后变成 0，计算 scale 时出现 0/0 → NaN；之前的 workaround 是把 nan/inf 直接设成 1 | 量化 Qwen2-72B 时出现 NaN | 是：小模型权重没有超范围 | 分母加一个小量，并修改缩放公式 | 判断：随机输入抓不到；需要接近 fp16 上限的权重或激活（真实大模型的统计特征），并检查 NaN/Inf |
| 19 | flashinfer [#2261](https://github.com/flashinfer-ai/flashinfer/pull/2261) | 2025-12-24 | FP8 blockwise-scale GEMM（CUTLASS，SM120/121） | shape/tail（N 不能被 ScaleGranularityN=128 整除） | SM120 的 CUTLASS blockwise kernel 要求 N 是 128 的倍数；Nemotron-Nano-v3 的 N=10304 不满足，算出的结果不对 | 跑真实模型时遇到这个形状 | 是：测试形状都是 128 的倍数 | host 端先 pad 再 slice | 判断：只要测试形状包含 N%128≠0，随机输入就能抓到；**合同要么明确只支持对齐的形状，要么必须测非对齐的尾部** |
| 20 | flashinfer [#3932](https://github.com/flashinfer-ai/flashinfer/pull/3932) | 2026-07-31 | NVFP4 W4A4（b12x，e4m3 block scale） | scale dtype/precision（subnormal 解码）+ rounding/conversion | (a) 量化器用手写公式解码 subnormal 的 e4m3 scale，最多偏差 4.5 倍，而 tensor core 解码是对的；(b) `fast_math=False` 路径里 pack 乘数取反，把所有值量化成 0 | 现象：同样的 benchmark 分数下，推理 token 比 Marlin 多很多（即“轻微变笨”）；`fast_math=False` 这条非默认路径没人用 | 是：原文 “The default fast path is unaffected, which is why it went unnoticed”；现有数值测试没有覆盖 subnormal 的 scale | 改用硬件转换解码；修正乘数；加测试。另外**把一个 flaky 阈值从固定常数改成“按实测的 run-to-run 噪声设界”** | 判断：(b) 只要测非默认路径就一定能抓到（输出全 0）；(a) 需要专门构造很小的 block scale（subnormal 区间），randn 权重几乎不会产生这种值 |
| 21 | torchao [#330](https://github.com/pytorch/ao/pull/330) | 2024-06-10 | INT4 weight-only（tinygemm 的 `tensor_core_tiled` 打包布局） | packing/layout | 打包后的 tiled 布局张量在执行 `view` 时不重新打包，把打包数据当成普通行优先矩阵 reshape，结果不正确 | 开发者重构时发现（原文 “which is incorrect”） | 不明确（PR 只列了测试命令） | 去掉 view 支持，只允许 transpose，并记录转置状态 | 判断：一旦走到 view 路径，随机输入就能抓到；**打包后的张量不能当普通张量操作**，合同里应把打包格式视为不透明的，只通过官方的 unpack 去比较 |
| 22 | torchao [#309](https://github.com/pytorch/ao/pull/309)（修复 issue [#289](https://github.com/pytorch/ao/issues/289)） | 2024-06-03 | affine 量化原语（int4/int8 dequantize） | other（原地修改输入） | `dequantize_affine` 原地修改了 `input`，同一模型、同一输入，第二次运行的结果就变了 | 用户发现多次运行输出不一致 | 是：单次调用的测试测不出来 | 不再原地修改，并加了幂等性检查 | 判断：单次调用 + allclose 抓不到；**需要“同一输入调用两次，结果应一致，且输入未被改动”的检查**（这也是本项目反作弊清单里的“修改输入”） |
| 23 | TensorRT-LLM [#3675](https://github.com/NVIDIA/TensorRT-LLM/pull/3675) | 2025-04-21 | FP8 KV cache attention（DeepSeek-R1，Blackwell） | scale 组合（漏乘了一个因子） | FP8 KV 路径的 `scaleSoftmaxLog2` 没有乘 RoPE scaling 因子 | 模型评测：GSM8K 只有 70%，修复后 96.06%（与 BF16 KV 相同） | 是：模型没有乱码，只是掉点 | 把 rope scaling 乘进 softmax scale | 判断：kernel 级随机测试只要参考实现带上 rope scaling（≠1）就能抓到；如果测试的 scaling=1，则恒等漏检。**“漏乘一个 ≠1 的标量”这一类错误需要所有标量参数都取非平凡值** |
| 24 | TensorRT-LLM [#6881](https://github.com/NVIDIA/TensorRT-LLM/pull/6881)（nvbugs 5451373） | 2025-08-15 | FP8 context MLA（fmha） | scale 组合 | FP8 MLA 的 bmm1 scale 应为 `q_scale·kv_scale·1/(q_scaling·sqrt(d))`，bmm2 应为 `o_scale·kv_scale`；原实现缺了部分 quant/dequant 因子 | 内部 bug 报告，表现为精度问题（PR 摘要写 “sporadic deviations”） | 是：推测测试中的 q/kv scale 为 1（PR 未说明） | 补全各个 scale 的乘积 | 判断：同 #23 和 vllm #37054，scale=1 时必然漏检；需要 q/k/v/o 各自取不同的非 1 scale |
| 25 | sglang [#4362](https://github.com/sgl-project/sglang/pull/4362) | 2025-03-13 | FP8 per-token 动态量化（sgl-kernel） | rounding/conversion（乘倒数 vs 除法） | kernel 里先算 `1.0f/block_max` 再相乘，参考实现（vllm）是直接除；原文：“Scale is computed correctly but quantized output has precision issue for small input sizes” | 和 vllm kernel 的 diff 检查 | 部分是：scale 是对的，只有量化输出和参考不一致 | 改成直接除法，与参考实现一致；同时把测试里 scale 的 atol 从 1e-3 **收紧**到 1e-5 | 判断：`x*(1/s)` 和 `x/s` 只在少数接近舍入边界的元素上差 1 个 fp8 码；严格的逐码比较会报错，atol=1e-2 的 allclose 可能放过。**这正是“±1 码差异是否算错”的典型争议：这里维护者选择对齐参考的运算顺序，而不是放宽容差** |
| 26 | sglang [#16886](https://github.com/sgl-project/sglang/pull/16886) | 2026-01-13 | FP8 per-token 动态量化（sgl-kernel） | race/synchronization + granularity | 一个 CTA 里有多个 warp，每个 warp 处理一个 token，但 `scale` 声明成了 `__shared__ float`，所有 warp 共用；token 之间互相覆盖对方的 scale | PR 正文是空模板，发现方式未写 | 推测是：如果测试里各个 token 的幅度相近，或每个 CTA 只有一个 token，就不会暴露（推断） | 改成每个 warp 的寄存器变量（代码注释写明了原因） | 判断：输入每一行的幅度必须差别很大（比如逐行乘以 10^k），否则“用错了别的 token 的 scale”误差很小。**per-token/per-row 粒度的测试需要行间动态范围差异大的输入** |
| 27 | sglang [#20819](https://github.com/sgl-project/sglang/pull/20819) | 2026-03-20 | FP8 block-wise W8A8（Triton，group_k=128） | group indexing | 当 `BLOCK_SIZE_K < group_k`（如 64 和 128）时，`scale_step_k` 算成 0，scale 指针永远不前进，所有 K-block 都用第一组的 scale | 换成调优后的配置（BLOCK_SIZE_K=64）时，MMLU 等端到端评测出现异常 | 是：默认配置下 BLOCK_SIZE_K==group_k，这条路径从来没走到过 | 按“每个 group 包含几个 block”来推进指针 | 判断：只要 autotune 的配置空间里包含 BLOCK_K<group_k 并且对每个配置都测，随机输入就能抓到（各 group 的 scale 不同时）。**和 vllm #39705 同构：tile 大小与量化 group 大小不一致时，group 索引出错** |
| 28 | DeepGEMM [#343](https://github.com/deepseek-ai/DeepGEMM/pull/343)（相关 issue [#365](https://github.com/deepseek-ai/DeepGEMM/issues/365)） | 2026-07-06 | FP8 1D1D k-grouped GEMM（SM90 wgrad，per-128 scale） | race/synchronization（TMA tensormap 原地更新） | 调度器切换 group 时原地修改 GMEM 里的 tensormap，但没有等之前发出的 TMA load 读完，导致输出被污染 | 反复跑单测偶尔失败；issue #365 中用户在 FP8 训练里观察到“某个 expert 恰好 128 token + 某一列全 0”时结果不确定地出错 | **是，而且原文给出了原因**：单测指标是全局 `calc_diff < 0.001`，被污染的结果 diff=0.00103，多数时候低于阈值；“Even when the test doesn't fail, the corruption still happens”，两次运行的 `torch.norm` 不同 | 切换 tensormap 前先 drain 掉在途的 TMA；新增触发问题的形状。#365 的复现者另加“每次调用的输出与第一次逐位相等”的检查来确认 | 判断：全局相对误差这类宽松指标基本抓不到，逐元素 allclose 也只是偶尔能抓到；**最有效的是重复运行 + 逐位一致性（确定性）检查**，再加上 group 边界形状（某 group 恰好 128）和全零列 |
| 29 | fast-hadamard-transform [#5](https://github.com/Dao-AILab/fast-hadamard-transform/pull/5) | 2024-04-22 | Hadamard 变换（12·2^k 维，QuaRot/QuIP# 类旋转量化会用到） | rotation/Hadamard（分派错误） | pybind 把 `fast_hadamard_transform_12N` 绑定到了 `..._20N` 函数，CUDA 分派也用了 20N 的 kernel traits（复制粘贴错误），12N 实际上算的是另一种变换 | 贡献者实现 12N 支持时发现 | 是：当时 12N 没有正确性测试 | 修正绑定和 traits，并加入 had_12 矩阵 | 判断：只要和稠密参考（`x @ H`）比较，随机输入一定能抓到；只测“正交性”（`H@H.T` 是否为对角阵）可能抓不到（另一个合法的 Hadamard 也是正交的）。**合同必须指定具体是哪个矩阵，而不是“某个 Hadamard”** |
| 30 | fast-hadamard-transform [#8](https://github.com/Dao-AILab/fast-hadamard-transform/issues/8)（open） | 2024-07-25 提出，未修 | 12×12 Hadamard（与 QuaRot 搭配使用） | rotation/Hadamard（约定不一致） | 代码生成器默认用 `had_12_paley`，而 QuaRot 用的是 `had_12`；两个都是合法的 Hadamard 矩阵，但离线融合进权重的旋转和在线旋转必须是同一个，否则结果错 | 用户对照 QuaRot 代码发现 | 不适用（维护者回复这是有意的选择：“I opted to use had_12_paley to follow the original implementation… configurable, but you need to recompile”） | 未改；需要重新编译才能切换 | 判断：单 kernel 的正交性测试抓不到，**只有和指定矩阵的参考实现比较、或做端到端的“离线旋转 + 在线旋转”组合测试才能发现**。这是“合法但不兼容”的语义差异 |
| 31 | vllm [#9212](https://github.com/vllm-project/vllm/pull/9212) | 2024-10-10 | Machete（Hopper W4A16，group scale，TMA 加载） | group indexing / 大 K 形状 | 传给 TMA 的 scale 张量形状写成了 `(M, group_size, L)`，应为 `(M, scale_k, L)`；当组数 `num_groups > group_size`（如 G=128 时 K>16384）时，id>group_size 的组被 TMA 当作越界，scale 读成 0 | 某些大 K 的模型输出乱码 | 是：原单测的 K 不够大（num_groups≤128）；PR 新增了 num_groups>128 的大 K 形状 | 修正 TMA 的形状 | 判断：随机输入能抓到，但**前提是 K/G > G**（G=128 时 K>16K）；常规测试形状覆盖不到。说明大 K 不仅关系到溢出，也会触发“组数维度”的 bug |
| 32 | vllm [#38148](https://github.com/vllm-project/vllm/pull/38148)（关联 flashinfer issue #2861） | 2026-04-01 | NVFP4 MoE（TRT-LLM `mm_fp4`，8x4 swizzled scale 布局） | shape/tail（padding 区的 scale 未初始化） | 用 `torch.empty` 分配 swizzle 后的 scale 张量；m<rounded_m 时 padding 行是旧显存，若恰好是 fp8 NaN（0x7F），`m<=32` 时走 8x4 布局的 kernel 会把 padding 的 scale 用到真实行上 | GB200 上 DeepSeek-R1-NVFP4 的 prefill 偶发 NaN（expert token 数 ≤32 时触发） | 是：测试里分配的显存通常是“干净”的，padding 没有 NaN | 改用 `torch.zeros`（在调用侧绕开 kernel bug） | 判断：常规 allclose 抓不到（取决于残留显存）；**需要“毒化”内存：用 NaN/随机字节填满 padding 和输出缓冲区，再检查输出没有 NaN、并且 padding 不影响真实行** |
| 33 | vllm [#47910](https://github.com/vllm-project/vllm/pull/47910)（issue #47303） | 2026-07-07 | MXFP4 MoE（Hopper，Triton kernels，swizzled scale） | shape/tail/alignment（scale 越界读） | (E,M,K=90) 的 scale 被 swizzle 成 (…,184,2880)，按 (8,128) 的 tile 读取时 2880:2944 越界；K 需要是 4 的倍数 | 端到端：GPT-OSS 20B 的 GSM8K 在“memory poisoning”下准确率 0%，修复后 100% | 是：不毒化内存时越界读到的多半是 0，结果正确 | 把 swizzled scale 填充到 K 是 4 的倍数（与上游 triton 的修复相同） | 判断：普通随机测试大概率抓不到；**PR 用的就是“mem poisoning”方法**：越界区域填 NaN，就能把隐蔽的越界读变成必定出错 |
| 34 | vllm [#63382](https://github.com/vllm-project/vllm/pull/63382)（回归来自 #53568，此前 #45739 修过一次） | 2026-10-29 | NVFP4 融合的 act+quant（`silu_and_mul_nvfp4_quant`，swizzled block scale） | shape/tail（padding 区的 scale 未初始化）——**反复出现的回归** | 融合 kernel 不初始化 swizzled scale 缓冲区里 padding 的部分；而 #53568 又把分配器从 `torch.zeros` 改回了 `torch.empty`，padding 区是旧显存 | NaN logits 和乱码（“other other other …”），logprobs 接口返回 HTTP 400 | 是：同一类 bug 在 #45739 修过之后，又因为分配器改动重新出现 | 让融合 kernel 自己写 padding（和非融合的 `scaled_fp4_quant` 一样） | 判断：同 #32；**合同应规定 padding/对齐区域的输出语义（例如必须写 0），并用毒化过的输出缓冲区测试**，这样就不依赖分配器碰巧清零 |
| 35 | vllm [#58032](https://github.com/vllm-project/vllm/pull/58032) | 2026-10-14 | FP8 per-group 动态量化，UE8M0（2 的幂）scale，供 DeepGEMM 使用 | rounding/conversion（运算顺序破坏不变量） | 先把 scale 舍入到 2 的幂，再与 `_FP8_MIN_SCALING_FACTOR` 取最大；全零或很小的 group 被 clamp 成一个非 2 的幂的值，违反 UE8M0 “符号和尾数位必须为 0” 的要求 | DeepGEMM warmup 时触发 device assert（GB300，Qwen3-30B） | 是：边界用例测试没有覆盖“全零 group + UE8M0” | 先 clamp 再舍入；测试加入全零输入，并断言 scale 的尾数位为 0 | 判断：随机输入抓不到（不会出现全零 group）；需要全零/极小 group，并且**直接检查 scale 的位级不变量**（是 2 的幂），不能只比较反量化后的数值 |
| 36 | vllm [#46915](https://github.com/vllm-project/vllm/pull/46915)（issue #46585） | 2026-06-27 | MXFP4 W4A16 MoE（FlashInfer CUTLASS，SM90 mixed-input GEMM） | packing/interleave order（**测试一侧**的 bug） | 测试自己准备输入时，scale 用的是手写的 interleave，4-bit 权重**完全没做 interleave**；SM90 的 mixed GEMM 要求特定的交错布局，K>128 时 FP4→BF16 的查表从错误的字节位置读数 | Hopper 上测试失败，89% 的元素不匹配（阈值是 0.2 的不匹配比例） | 不适用：kernel 是对的，测试过时了；但说明“打包布局约定”很容易在生产者与消费者之间不一致 | 改用 flashinfer 官方的 interleave 辅助函数 | 判断：随机输入在 K>128 时能抓到（K≤128 时布局退化，抓不到）。**合同必须把打包/交错格式写成可执行的参考 pack 函数，并测试 K>一个 tile** |
| 37 | sglang [#4556](https://github.com/sgl-project/sglang/pull/4556)（issue #4462，系列 1/3） | 2025-03-22 | AWQ INT4 反量化（DeepSeek-V3） | scale dtype/precision（输出 dtype 的动态范围） | `awq_dequantize` 只能输出 fp16，DeepSeek-V3 的反量化权重和激活超出 fp16 的范围（PR 原话 “may due to the overflow of fp16”），导致精度问题 | 用户报告 DSv3-AWQ 精度差 | 是：kernel 测试用的小幅度随机权重不会溢出 | 加入 int4→bf16 的反量化路径 | 判断：randn 输入抓不到；需要 scale×(q−z) 接近或超过 65504 的输入，并检查 Inf。**同类问题：vllm #33972、AutoAWQ #519** |
| 38 | sglang [#31762](https://github.com/sgl-project/sglang/pull/31762) | 2026-07-22 | NVFP4 Marlin MoE | other（同一个缩放因子被应用两次） | `routed_scaling_factor` 在 topk 里已经乘过一次，`moe_sum_reduce` 中又乘了一次 | 输出乱码（GLM-5.2-NVFP4） | 是：kernel 单测通常不带这个因子，或者因子取 1.0 | marlin_nvfp4 路径不在 topk 里融合这个因子 | 判断：只要因子≠1（GLM/DeepSeek 实际是 2.5 左右这样的值），端到端层级测试就能抓到；kernel 级测试里因子取 1 时恒等漏检。**与 AutoAWQ #383（bias 加两次）、TRT-LLM #3675（漏乘因子）同类：epilogue 标量的“漏乘、重复乘”** |
| 39 | TensorRT-LLM [#11256](https://github.com/NVIDIA/TensorRT-LLM/pull/11256) | 2026-02-05 | FP8 block-scale GEMM 的激活量化（per-block amax→scale） | scale dtype/precision（极小 amax 的边界值） | 原代码只防了 `amax==0`（这时 scale=1），amax 非零但极小（如 subnormal）时 `448/amax` 溢出成 inf，后续得到 NaN | 内部发现 NaN（PR 无详细说明） | 是：随机输入不会出现极小但非零的 block | 统一 `amax=max(amax,1e-10)` 后再求倒数。注意：这同时改变了全零 block 的 scale 约定（从 1 变成 4.48e12），和 vllm 的 `_FP8_MIN_SCALING_FACTOR` 约定不同 | 判断：randn 抓不到；需要 block 内全是极小值（1e-38 量级）或 subnormal 的输入。**合同应写明全零 block 和极小 block 的 scale 取值约定，否则不同实现之间的 scale 无法逐位比较** |

## 综合分析

### 故障类别分布（39 条）

注意：这个样本是有偏的。检索主要靠标题关键词，并且偏向“已合并的 PR”，vllm 占了 21/39；TRT-LLM 的大部分修复在内部完成，GitHub 上可见的很少；exllamav2、QuaRot、omniserve 没找到合格的样本。下面的数字只说明“这类 bug 真实存在而且不罕见”，不代表总体比例。

| 类别 | 条数 | 编号 |
|---|---|---|
| scale 极值 / 动态范围（subnormal scale、极小 amax、接近 fp16 上限） | 6 | #3 #9 #18 #20 #37 #39 |
| shape/tail/对齐/padding（N 或 K 不对齐、tile 分支、padding 区未初始化、越界读） | 6 | #2 #5 #19 #32 #33 #34 |
| 粒度 / group 索引（per-channel 哨兵值、BLOCK_K≠group、大 K 时组数维度错、TP 切分后 expert 偏移） | 5 | #1 #11 #12 #27 #31 |
| scale 语义与组合（用错 scale、漏乘或多乘标量、bias 加两次） | 5 | #10 #17 #23 #24 #38 |
| race/同步 | 4 | #6 #16 #26 #28 |
| rounding/conversion（饱和常数、乘倒数还是除法、clamp 与舍入的顺序） | 3 | #8 #25 #35 |
| zero-point（对称/非对称的分派、存储时的 −1 约定） | 2 | #7 #14 |
| packing/layout/interleave | 2 | #21 #36 |
| rotation/Hadamard（分派错误、矩阵约定） | 2 | #29 #30 |
| act-order 置换（g_idx 被静默忽略） | 1 | #13 |
| int32 索引溢出（导致数值错误的那种） | 1 | #4 |
| 其他（模板分派参数、原地修改输入） | 2 | #15 #22 |

还有不少 int32 溢出只造成 crash/IMA，不产生错误的数值（例如 vllm #42201、#6649，DeepGEMM #226），按纳入标准排除了。

### 既有测试为什么漏检（根据原文说法和我的归纳）

1. **测试里的标量参数是平凡值。** 最直接的证据是 vllm #37054 的原话：“The current tests are passing because the qkv_scales are mocked to be 1.0, which silently avoids this bug”。同一机制可以解释 #23（rope scaling 漏乘，GSM8K 70%→96%）、#24、#38（routed_scaling_factor 乘了两次）、#17（bias 加两次）。scale、bias、缩放因子取 1、0 或 None 时，这类错误不会出现在输出里。
2. **分派分支或配置没被测到。** 例如 #2（M>256 才会选中的 tile）、#15（只有 blocksize=4096 那个分支错）、#20b（非默认的 `fast_math=False` 路径，原文 “which is why it went unnoticed”）、#27（只有调优后的配置才有 BLOCK_K<group_k）、#13（CUDA 上 Marlin 优先被选中，问题被掩盖）、#11（group_size=-1）。
3. **测试形状不够。** N%128≠0（#5、#19）；**K/G>G 的大 K**（#31，G=128 时要求 K>16K）；M·N 超过 2^31（#4）；K>一个 tile 时布局才不退化（#36）。
4. **输入里没有边界值。** 全零或极小的 block（#35、#39）、subnormal 的 e4m3 scale（#9、#20a）、接近 fp16 上限的值（#3、#18、#37）。randn 输入基本碰不到这些情况。
5. **残留显存掩盖了问题。** padding 区或越界区恰好是 0（#32、#33、#34）。vllm #47910 用 “mem poisoning” 复现：毒化前 GSM8K 正常，毒化后 0%。#34 是同一类 bug 的第二次回归。
6. **指标太宽松，或者问题本身不确定。** DeepGEMM #343 用的是全局 `calc_diff < 0.001`，被污染的结果多数时候低于阈值（失败的那次是 0.00103），原文写 “Even when the test doesn't fail, the corruption still happens”。
7. **往返测试自洽。** 打包和解包用同一个约定，自己验证自己（#14 的 zeros−1；bnb #1160 的测试只看往返误差的均值）。
8. **单次调用。** 原地修改输入的问题要调用两次才能看出来（#22）。

### 只在特定形状或特定值下出现的 bug

- 尾部不对齐：#5（N=64）、#19（N=10304）、#33（K=90 经 swizzle 后越界）。
- 大 K：#31（组数>128）、#28（组边界恰好是 128 个 token）。
- 大 M：#2（M>256）、#4（M 约 10.7k 时 int32 溢出）。
- 小 M：#32（m≤32 时走 8x4 scale 布局）。
- TP 或配置组合：#1（act_order 加 K 切分加多 expert）、#27（BLOCK_K=64 而 group=128）。

### 用随机输入 allclose（atol=rtol=1e-2）能抓到多少（我的判断）

- **“能抓到，但需要特定形状或分支”**（大约 13 条）：#1 #2 #5 #11 #12 #13 #15 #19 #20b #21 #27 #29 #31。错误一旦触发，量级通常很大，所以难点在覆盖，不在容差。
- **“随机输入基本抓不到”**（大约 20 条）：标量平凡值造成的（#10 #17 #23 #24 #38）；边界值（#3 #9 #18 #20a #35 #37 #39）；显存状态（#32 #33 #34）；不确定或竞争（#28，以及 #6、#16 只能偶尔抓到）；状态类（#22）；约定类（#14 #30）。
- **“容差处在临界区、有争议”**：#25（乘倒数和除法相差 ±1 个 fp8 码）、#26（如果各行幅度相近，用错 token 的 scale 只带来很小的误差）。

## 因“无害差异”而放宽（或收紧）测试的案例

这一节是本次调查最有价值的部分。下面每条都打开原文核对过。

| 链接 | 发生了什么 | 原文要点 |
|---|---|---|
| vllm [#46944](https://github.com/vllm-project/vllm/pull/46944) | FP8 per-token-group 量化的测试原来用 `rtol=0.15`；某个元素正好落在两个 e4m3 值的中点，PyTorch 向下舍入、ROCm Triton 向上舍入，相差 1 个 ULP（相对误差约 0.333） | “Both roundings are numerically valid (round-to-nearest with tie-breaking)”。最后合并的不是放大 rtol，而是**改成 ULP 距离判定**：所有元素 ≤1 FP8 ULP，并且有差异的元素 <0.05%（实测最坏 0.049%）。scale 仍然保持 `rtol=1e-5` |
| vllm [#46658](https://github.com/vllm-project/vllm/pull/46658) | 融合的 RMSNorm+quant 与参考实现的 fp32 归约顺序不同（HIP 上还有 FMA 收缩），偶尔让某个 group 的 bf16 amax 差 1 ULP，或者让某个元素跨过 E4M3 的 tie 边界 | “1 group out of 16k–32k; 2 elements out of ~3M, one FP8 ULP… not a kernel bug”。放宽方式：block scale 允许 rtol=1e-2（约 1 个 bf16 ULP），fp8 输出允许 `numel//100k + 8` 个离群点，**其余元素仍要求完全一致**；per-token 和 fp32 路径保持严格 |
| vllm [#58252](https://github.com/vllm-project/vllm/pull/58252) | group-64 的 int8/fp8 rms_norm scale 比较（rtol=1e-5）在 H200 上大约每天失败一次 | “can flip by one ULP on isolated groups (reduction order)”。把 ROCm 上已有的放宽规则推广到 CUDA。作者也写了：“If the fused path's deviation exceeds rtol=1e-2, the real fix is in the kernel, not the test” |
| vllm [#30292](https://github.com/vllm-project/vllm/pull/30292) | 修了 fnuz 平台的 fp8 值域常数之后，scale 比较“just barely out of range” | scale 容差从 `rtol=1e-9, atol=1e-8` 放宽到 `rtol=2e-7, atol=2e-8`，相当于 fp32 的 ULP 量级 |
| vllm [#10364](https://github.com/vllm-project/vllm/pull/10364) | fused MoE 测试在大张量上偶尔超过容差 | “For some randomly generated input data, we go above it when running on large tensors”，atol 从 1e-2 改成 2e-2 |
| vllm [#48847](https://github.com/vllm-project/vllm/pull/48847) | block-FP8 fused MoE 在 K=7168 时超出容差 | **拒绝放宽，改为修正参考实现**：参考实现自己做 fp8 量化时与生产 op 的舍入不同，“~0.06-0.10% of elements flip to the adjacent fp8 code. Over K=7168 these accumulate”；于是让参考实现使用同一个生产量化 op（逐位一致），再用 fp32 做 matmul。早先的版本曾把 ROCm 容差放宽到 0.08，评审后撤回 |
| vllm [#53590](https://github.com/vllm-project/vllm/pull/53590) | **收紧**：FP8 KV attention 测试的 atol=0.15 过松 | 参考实现和 kernel 反量化的是同一份 fp8 cache，e4m3 的舍入误差相互抵消，剩下的误差在 bf16 量级，所以 0.15 “far too loose to catch meaningful regressions” |
| sglang [#4362](https://github.com/sgl-project/sglang/pull/4362) | 乘倒数和除法造成 ±1 码差异 | 选择**对齐参考实现的运算方式**，同时把 scale 的 atol 从 1e-3 收紧到 1e-5 |
| sglang [#28082](https://github.com/sgl-project/sglang/pull/28082) | 权重校验器原来用手工阈值 `dequant_mean_err_threshold` | “a mean threshold lets per-element corruption hide in a large tensor”。改成**逐元素按 ULP 设容差**：两边各自是同一源权重的一次忠实量化，允许 `expect_ulp + actual_ulp`；NaN 一律判失败；位翻转仍然能被抓到 |
| flashinfer [#3932](https://github.com/flashinfer-ai/flashinfer/pull/3932) | 一个 flaky 的阈值 | 两个 API 跑的是同一个 kernel，差异只来自 run-to-run 噪声，所以改成“按实测噪声设界”，不再用固定常数 |
| bitsandbytes [#1160](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1160) | 往返误差阈值按 blocksize 分档 | “With larger block sizes, we can expect this to blow up. At blocksize>=1024, don't even bother looking at relerr.” |
| DeepGEMM [issue #4](https://github.com/deepseek-ai/DeepGEMM/issues/4) | 用户问 FP8 输出为什么和 BF16 参考对不上 | 维护者答：“We normally use this diff function or MSE as precision reference”。也就是用全局相似度，而不是逐元素比较。#28 说明这种指标会漏掉真实的竞争错误 |
| marlin [issue #27](https://github.com/IST-DASLab/marlin/issues/27) / [#38](https://github.com/IST-DASLab/marlin/issues/38) | Marlin 用锁做跨 block 归约，有轻微不确定性；batch size 不同时结果有微小差异 | 这些是设计上就会有的差异；逐位比较或批不变性检查会误报 |
| vllm [#46915](https://github.com/vllm-project/vllm/pull/46915) | MXFP4 MoE 测试用“不匹配比例 ≤0.2”作判据 | 这是很宽的统计判据；这次是因为错误太大（89% 不匹配）才被抓到 |

**规律**：维护者能接受的“无害差异”有明确的形状：(a) 量化码最多差 1 个 ULP 或 1 个码，并且只出现在 tie 或舍入边界附近；(b) 这类元素占比极低（0.05% 量级，或每 10 万个元素 1 个）；(c) scale 的差异在 fp32/bf16 的 1 个 ULP 以内，只出现在个别 group；(d) 原因是归约顺序、FMA 或 tie-breaking。有经验的评审会**拒绝笼统地放大 rtol**（#48847），更倾向于修正参考实现，或者改用 ULP 判据（#46944、#28082）；而全局指标、均值指标会掩盖真实错误（#28、#28082 的原话）。

## 对 benchmark 合同的启示（每条都对应上面的证据）

1. **标量参数都不能取平凡值，而且彼此不同；没用到的参数填 NaN 作为“毒值”**（#10 原文做法；#17 #23 #24 #38）。
2. **每行、每组的 scale 要拉开差距**：逐行乘 10^k，各组 scale 分散到几个数量级。这样“用错了行或组的 scale”才会产生大误差（#12 #26 #27 #31 #1）。
3. **形状网格要覆盖每个分派分支**：N、K 不是 tile 的倍数；有 K/G>G 的大 K；M 跨过各个 tile 阈值；K 大于一个打包 tile；包括非默认路径和 autotune 的每个配置（#2 #5 #15 #19 #20 #27 #31 #36）。只在 1 个“大形状 smoke”上测 int32 溢出（#4）。
4. **边界值用例单独列出**：全零 group、subnormal 或极小的 amax、接近 fp16 上限的值；断言输出没有 NaN/Inf，并直接检查 scale 的位级不变量（例如 UE8M0 必须是 2 的幂）（#3 #9 #35 #37 #39）。**合同要写明全零 block 的 scale 约定**，因为各实现不一样（#39 与 #35 对比）。
5. **毒化缓冲区**：输出、padding、越界区都预先填 NaN，并规定 padding 区的输出语义（#32 #33 #34）。
6. **重复运行检查逐位一致；调用后输入不能被改动**（#28 #22 #6 #16）。如果候选实现本身允许不确定性（比如用原子操作做 split-K，见 marlin #27），这一项要单独声明。
7. **参考实现必须独立，存储约定要写成可执行的代码**：零点是否带 −1 偏移、用哪个 Hadamard 矩阵、打包和交错的格式。不能只做“自己打包、自己解包”的往返测试（#14 #21 #29 #30 #36）。
8. **判据**：量化码和 fp8 输出用 ULP 或码距判定，允许 tie 附近差 ≤1 个码，并限制这类元素的比例（参考 #46944 的 0.05%），超过 1 个码就判错；fp32 scale 只允许 ULP 级别的差异；反量化后的 GEMM 输出用逐元素 allclose，不用全局或均值指标（#25 #28 #46658 #28082 #48847）。这与 memory 里记录的“set-valued oracle”提议一致。

## 局限

- 抽样偏差：只做了标题关键词搜索（`in:title`），偏向已合并、标题写得清楚的 PR；vllm 占了一半以上。时间上偏向 2024–2026，也包含 ROCm、SM120、GB200 等非 H100 平台。我按“kernel 逻辑类别可以迁移”的理由把它们收进来，但并不说明它们在 H100 上会复现。
- 根因大多来自 PR 描述和 diff 的片段，我没有逐个读完整代码。#17、#26 的 PR 正文是空的，根因来自 diff 或代码注释，“如何发现”一栏写的是“未写明”或“推测”。
- 最后一列“allclose 能否抓到”全部是我的判断，没有运行任何代码验证。
- #14（AutoGPTQ）的修复被回退了；#30（fast-hadamard-transform）是没有修复的 open issue，因为它们能说明“约定”问题才收进来。#36 是测试一侧的 bug，不是 kernel 的 bug。
- 只造成 crash/IMA 的 bug 都排除了，所以溢出类的样本被低估了。
- 本次调用大约 75 次 gh/curl，网络中途有几次连接被重置。

### 检索记录（实际执行过的查询，节选）

- vllm：`in:title marlin fix`、`awq fix`、`gptq fix`、`fp8 fix kernel`、`"kv cache" fp8 fix`、`group_size OR act_order OR g_idx OR "zero point"`、`incorrect`、`wrong OR garbage OR gibberish OR nan`、`azp OR asymmetric OR rounding OR round`、`tolerance`、`pack OR packing OR interleave OR unpack`（都加了 `is:pr is:merged`）
- AutoGPTQ：`is:pr is:merged fix`；issues：`act-order OR desc_act OR g_idx wrong OR garbage OR gibberish`
- bitsandbytes：`is:pr is:merged in:title fix quant OR nf4 OR blocksize OR dequant`
- AutoAWQ：`is:pr is:merged fix`；llm-awq：`fix`；omniserve：列出全部 issue
- flashinfer：`in:title fp8` 和 `in:title fp4`，再按 fix/bug/nan/accuracy 过滤；另查 `in:title tolerance`
- torchao：`in:title fix int4`，`fix float8 OR zero_point OR fp8 OR int8`
- TensorRT-LLM：issues `in:title accuracy quant…`；PR `fix fp8 accuracy`、`fix nvfp4 accuracy`、`fix nan`、`fix int4 OR awq OR w4a8…`
- sglang：`in:title fp8 fix`、`awq OR gptq OR marlin OR w4a8 OR int4`、`tolerance OR atol OR rtol`
- DeepGEMM：issues `precision OR accuracy OR wrong OR nan`；PR `fix`
- IST-DASLab/marlin、Dao-AILab/fast-hadamard-transform、spcl/QuaRot：列出全部 issue/PR；exllamav2（turboderp-org/exllamav2）：issues `gibberish OR garbage OR wrong`
