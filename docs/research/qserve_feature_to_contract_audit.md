> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# QServe/QoQ：从 method feature 到 kernel task contract 的审计

日期：2026-10-05（Asia/Shanghai）。状态：**feature archaeology / contract candidate design，等待人工 review；没有冻结 contract。**

本报告将论文作为 feature provenance，将未来冻结的 contract 作为 correctness authority。没有实现 CPU reference、CUDA/Triton kernel 或 evaluator，没有修改已有 benchmark，没有运行 GPU/agent 实验。按本轮新增授权，仅通过 SSH 做了只读环境查询；未安装软件、下载模型或在 HPC 创建项目文件。公开源码下载和文档解析在本地完成。

## 1. 核心判断

**建议优先 review C2：固定低比特 weight representation＋runtime per-token INT8 activation quantization＋group-dependent integer reconstruction＋linear。C1 可作为同一 pilot 的隔离对照。** 这不是两项独立 novelty，也不是最终选题决定。

这项建议有四个前提：

1. SOL-020 已经有“预量化权重＋动态 activation quantization＋GEMM”。新增评价必须落到 **整数 group metadata、INT8 可表示的逻辑重建、跨组语义依赖，以及 setup/storage/runtime 成本边界**，不能仅以组合流程或 paper 名称宣称新增覆盖。
2. `r = b(q-z)` 确实保留论文 progressive group quantization 的消费端性质，但**不评价 FP→INT8→INT4 的表示生成过程，也不能证明 agent 使用了 INT8 Tensor Core 或在线解码**。
3. 若允许 setup 无限预展开成 INT8/FP16 权重，并仅排名 steady-state latency，则 group metadata 的数学影响仍存在，但 **QServe 要解决的低比特存储与在线重建开销之间的耦合可能被移出计时区**。资源政策未定之前，不能把该题描述成已经可靠评测“runtime reconstruction”。
4. QServe 源码中存在必须显式区分的路径：paper 的 nibble zero、runtime 中的 scaled-zero byte、较新 DeepCompressor 的 post-scale offset；per-channel 的原始 activation 行和修正；KV4 对历史 token 与当前 token 的不同处理。它们不能合并成一个含糊的“INT4 dequantization”公式。[P41][P52][O-linear][D-utils][O-decode]

本轮提出五个候选：

| ID | 最小 feature | 主要可观察增量 | 本轮建议 |
| --- | --- | --- | --- |
| C1 | 分组整数重建的 pre-quantized W4A8 linear | 整数 metadata、合法重建值域、group dependence | C2 的隔离对照；也可独立做较小 pilot |
| C2 | 动态 A8 producer＋C1 consumer | 行级量化语义与整数分组重建的联合正确性、全流程成本 | 首选 pilot 候选 |
| C3 | per-channel W4A8 的双统计量修正 | INT8 dot 与原始浮点 activation 行和共同决定结果 | 独立后备；不冒充 group feature |
| C4 | protective progressive representation generation | 表示输出、保护值域、两个量化阶段的依赖 | 第二阶段；先决定 producer 算法边界 |
| C5 | SmoothAttention-aware KV4 decode 与 cache append | reciprocal Q/K scaling、动态 per-token/head KV4、历史状态读写 | 后续 stateful candidate |

表中“增量”是相对于本报告有限对照样本的设计判断，**不是全领域空白结论**。

## 2. 固定来源、版本与证据范围

### 2.1 使用的版本

| 来源 | 固定版本 / revision | 选择与限制 |
| --- | --- | --- |
| QServe 论文 | **arXiv:2405.04532v3，2025-05-01 02:14:05 UTC**；标题 *QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving* | 主要依据 §3、§4.1–4.3、§5.1–5.3、§6.1。2026-10-05 在线核对版本页；不使用浮动 arXiv URL 作为版本标识。[P] |
| QServe 官方 serving 代码 | `mit-han-lab/omniserve`，**`02b2925aa6fa3b92b06316a1524b7f38922cd9c8`**，2025-02-21 06:56:37 UTC | 使用已有来源快照，并另取该 commit 补读旧快照未保存的 attention template。官方仓库已包含 LServe；只将有 QServe 论文或相应路径支持的内容归于 QServe。[OS] |
| QoQ 官方算法 / exporter 补充来源 | `mit-han-lab/deepcompressor`，**`69f3473f5e1c1504bae35cc50c7858ef900a9b17`**，2025-03-27 21:50:40 UTC | 该 commit 合并 `dev/v0.1.0`；论文附录指向该旧分支。本次可见远端 refs 中旧分支名已不存在，故读取完整历史中的固定 commit。它和上行 serving commit **不是已验证的配套 release**，本轮未验证 checkpoint 互操作。[DC] |
| SOL-020 数据 | `nvidia/SOL-ExecBench`，**`63699402f003496acc3af4eb534a5304a8ac1ea9`**，`data/Quant.parquet`，row `020_nvfp4_linear_layer` | 沿用已有调研冻结版本；直接读取本地 decoded definition、reference、workloads，不用最新数据替换旧对照。[SOL] |
| 最接近的 INT4 consumer | `thunlp/TritonBench`，**`603e28a5050e8c268f6883a69709d477a272d49a`**，`data/TritonBench_G_v1/int4_matmul.py` | 具体函数 `matmul_dequantize_int4_s2`；另仅补读同仓库 `kv_cache_filling.py` 对照 C5。[TB-int4][TB-kv] |
| 表示生成边界反例 | `BonnieW05/KernelBenchX`，**`fd4192293bf9a8c645327a9d46aa1e807f1f9cf2`**，`linear_w4a16.py` | 已有调研中的浮点输入、runtime W4 题；用于判断 C4 增量。[KBX] |
| exact repack 反例 | `flagos-ai/KernelGenBench`，**`e3cad63b93af155ddaad05795fa39289f89284eb`**，`test_marlin_int4_fp8_preprocess.py` | 仅对照“外部表示输出＋exact 检查”并非新能力；不扩展到全套任务调查。[KGB] |

论文版本、serving commit、algorithm/exporter commit 分别固定；不声称三者逐行一致，也不把较新 exporter 的细节回填成论文原始规定。

### 2.2 本地证据与完整性

- 已阅读用户指定的 [既有审计 PDF](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)，并对照其 [Markdown 源报告](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)、[SOL-020 摘录](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md) 与实际 reference。PDF 经已有 PyMuPDF 提取，读到 58 页；技能的 PDF page-anchor preflight 因缺少 `pypdf` 返回 **UNAVAILABLE**，未安装依赖、未冒称 PASS，本报告不依赖该 PDF 的页码锚点。
- OmniServe 本地 manifest 所列 **212 个已保存文件的 SHA-256 全部匹配**。原 manifest 明确跳过部分大文件，因此“212 匹配”不等于原快照包含完整仓库。补取源码固定在同一 commit，尤其补读 `fused_attention_fine_grained/dense_attention/decoderMaskedMultiheadAttentionTemplate.hpp`。
- 本轮读取的 TritonBench、KernelBenchX、KernelGenBench 对照文件均核对了既有 manifest hash。没有运行它们的 evaluator；关于检测能力的表述仅限静态接口和检查代码。
- `audit/protocol.md` 是此前 `StoreKVCacheFP8MLA` 单任务审计协议，其冻结参数、faults 与执行授权不适用于本轮。早期 brief 的 CPU 实现要求和暂定合同亦不构成本轮授权；本轮只提出修订建议，不改写 brief。

关键内容 hash，便于复核：

| 内容 | SHA-256 |
| --- | --- |
| 既有调研 PDF | `c5c232f44dcdf1fc9e095aea80de32d17151d20cad2da4b070f1cdc0e760e6b7` |
| 本地 QServe v3 HTML | `8e7409469ea3f4fd4d57230811d0a525efeca189c9a20e9a63fe0803be4bf319` |
| OmniServe 原下载 archive（既有 manifest 记录） | `42559680e877650d1c9dbf861c4c243b5bd98d97c24abe73f2d75262ee6e893c` |
| 补读 dense decoder template | `54875aba713c5de1c71cce9e7292ee45af536e3fd0f21ebf35952c2a488fd6fe` |
| DeepCompressor `qoq-g128.yaml` | `6c1fd9f5b42c214ccc34e5ee0a68518cd535e00b4f709b18e3e1fda6bf13525e` |
| DeepCompressor `backend/qserve/utils.py` | `a1a64a1d17f8660abfd8b98bb96eb4b9a781c216f1bd0ac17e55533521835c32` |
| SOL-020 decoded `reference.py` | `f40424e68e2e777c64604e4f644f54a9f4d22fcaa5b6165d84c7c46d497d1b87` |

## 3. 证据标签与 A/B/C 分类原则

- **[P] paper fact**：论文有明确叙述或公式。
- **[C] code observation**：固定 commit 中能定位的行为；不能据此自动推广到全部 QServe 配置。
- **[I] inference**：依据上述证据推导出的实现或可观察性结论。
- **[D] design proposal**：本报告提出的候选条款，尚未批准。
- **[U] unspecified by source**：来源没有规定本 benchmark 所需的决定，或不足以给出覆盖所有输入的唯一规则。
- **[O] benchmark designer must decide / open design decision**：必须在 contract freeze 前由设计者选择。来源有实现选择而我们尚未选择是否沿用时，只标 [O]，不误称来源 unspecified。

**A. method-essential semantics** 是相对于“候选声称保留的 feature”而言。例如 C1 必須保留整数分组重建，却不要求校准数据集；C4 若声称评价 protective producer，就不能删除保护步骤。**B. representation/runtime constraints** 约束对外表示、合法输入域和生命周期。**C. original implementation choices** 是作者采用的算法调度与机器映射；只要满足 A/B，应允许替代。

| 内容 | A：保留 feature 时不能删除 | B：影响合规的表示 / runtime 条件 | C：应开放给 agent |
| --- | --- | --- | --- |
| Progressive group quantization | 整数 group affine reconstruction；重建结果可由 INT8 表示；外层 channel scale | 分组轴、codes/metadata 解释、合法组合和值域 | unpack 方法、是否物化 INT8、融合或拆分、整数或等价浮点计算 |
| Protective generation | 若是 C4，先限制中间阶段，再做下一阶段，并保证重建合法 | 量化参数生成规则、round/clamp、zero domain、退化组 | reduction、pass 数、向量化、producer 的 GPU 调度 |
| Runtime A8 | 每次由当前输入产生 token/row scale 与量化后的数学作用 | 哪个 activation tensor 被量化、encode/decode scale 精度 | 融合到 norm/activation、独立量化 kernel、tile 或 row buffer |
| Per-channel correction | 若选择 C3，原始 X 的行和是结果定义的一部分 | 与 A8 scale、scaled zero 的配对关系 | 行和与 amax 同时 reduction；修正融合位置 |
| SmoothAttention | 对 Q/K 作互逆缩放；K 在指定边界进入量化；Q 不作 KV4 式量化 | λ 与 head 映射；声称 pre-RoPE folding 时必须满足旋转通道配对条件 | 离线 fold 或显式 runtime multiply；attention 调度 |
| KV4 append/read | 动态 per-token/head metadata、历史状态消费、声明的写集合 | 当前 token 采用哪种精度；packing、cache 索引、mask、GQA | 连续或分页私有布局、fused update/attention、prefetch、softmax实现 |
| Compute-aware reorder | 本身通常不是独立数值 feature；必须保持映射等价 | 对外 ABI 与转换成本要清楚 | 32×32 tile、lane 顺序、128-bit load、swizzle、RLP、split-K 等均不应强制 |

## 4. QServe low-bit runtime archaeology

### 4.1 Progressive group quantization 的核心不是“两个 scale”

[P] 统一用 `W[N,K]` 表示权重、`g(k)=floor(k/G)` 表示 K 轴分组，避免论文不同位置转置记号造成歧义。论文 §4.1 Eq.4–5 的消费端可写为：

$$
r_{nk}=b_{n,g(k)}(q_{nk}-z_{n,g(k)}),\qquad
\widehat W_{nk}=s^W_n r_{nk}.
$$

`q` 是 UINT4 code，`z` 是 UINT4 group zero，`b` 是整数 group scale（论文记为 UINT8），`s^W` 是 channel FP16 scale。生成端先作 channel INT8 quantization，再把中间权重作 group INT4 quantization。**第二次量化有损，不能把它说成对第一阶段所有原始整数值的无损压缩。** 后续 GEMM 使用的是最终表示重建出的 `r`。[P41]

[P/I] 与普通 group W4A16 或把 group floating scales 再量化的 double quantization 相比，这里的特殊点是：**group 参数可以在整数域内吸收，最终浮点尺度沿 output channel 因式分解**，允许 INT8×INT8→INT32 的整段 K reduction，而不必在每个 group 结束后对 INT32 partial sum 作浮点缩放。浮点 dequantization 是另一种合法实现路径，但不是保留此数值结构的必要条件。[P41][P52]

[P] 保护区间 `[-119,119]` 针对第一阶段 INT8 quantization。论文给出的反例是第一阶段组范围 `[-113,120]`，第二阶段 `b=16,z=7`，120 可重建为 128，超出 signed INT8。保护区间是为避免这种第二阶段重建溢出；**它不是要求最终重建出的每个 r 也必须在 [-119,119]**。[P41]

[C] 官方 runtime wrapper 持有 packed `qweight`、FP16 `s1_scales`，以及 int8 storage 的 `s2_scales` 和 `s2_zeros`。旧 exporter 把逻辑 zero 乘上 group scale 并取负，重排后存入 byte；kernel 先 unpack，再作 packed multiply 和 `__vadd4`，最后使用 `mma.sync...s32.s8.s8.s32`。最终 epilogue 乘 activation/channel scales，输出 FP16。[O-linear][O-group]

这里有三个必须分开的层次：

| 层次 | 数学意义 | 不能混淆之处 |
| --- | --- | --- |
| 论文逻辑 zero | `r=b(q-z)`，`z∈[0,15]` | `z` 不是 runtime 的原始 `s2_zeros` byte |
| 旧 exporter 的 runtime byte | 逻辑偏移 `c=-bz` 的 byte 编码；kernel 执行 `bq+c` | byte 存成 int8，不意味着偏移的数学值总能直接按普通 signed int8 解释 |
| 补充 DeepCompressor PostScale | `r=bq-d`，`d` 是整数 offset；导出时存 `-d` | 一般的 `d` 未必是 b 的整数倍，未必能写成合法 UINT4 `z=d/b` |

[C] 补充 DeepCompressor 配置明确使用 `zero_point: PostScale`、FP16 外层 scale、`sint8` subscale、INT8 intermediate、`needs_dequant_saturation: false`；converter 同时支持 PreScale 与 PostScale。它显式检查 `q*b∈[0,255]`，并把 zero 取负转 byte。[D-config][D-utils]

[I] 例如整数offset形式中的 `b=3,d=4,q=2` 给出 `r=2`；因为 `d/b` 不是整数，不能把这组参数不加改变地解释成UINT4 zero。这是说明两种逻辑域差别的例子，不是声称该组合来自某个实际checkpoint。[C] 另一个来源边界是：旧`from_linear`中`[-119,119]`断言被注释，实际检查为`[-128,127]`，且输入已是fake-quant weights；因此不能只引用该converter就证明它重新执行了paper的protective producer。[O-linear]

[I] 因而不能把论文中关于 RLP 的“INT8 range”表述机械理解为所有乘法临时值都必须 ≤127。例：`q=15,b=16,z=8` 时，`bq=240` 可作为 unsigned byte lane，最终 `r=112` 合法；packed 32-bit multiply 所需的是没有跨 byte carry，最终再正确解释 signed r。**无溢出的逻辑整数结果、lane 的物理 byte 编码、特定饱和指令行为是不同合同。** benchmark 可以用简单未缩放 zero ABI，避免要求 agent 模拟作者的 byte trick。

### 4.2 Weight storage 与 GEMM execution path

[P/C] per-group 路径的结构是：

```text
offline: W / calibration → progressive quantization → q,b,z,sW → optional reorder/packing
online:  current X → token A8/scale → load packed W → integer group reconstruction
         → dot/reduction → outer floating scales → Y
```

GPU 难点包括 nibble 提取与符号、group metadata 的索引和复用、K tile 穿越 group 的对应关系、INT8 运算输入布局、register pressure，以及低带宽存储节省是否足以抵销 unpack/metadata/转换工作。**“INT4 GEMM”不能准确描述作者的计算类型：权重存为 4 bit，主矩阵计算是 INT8。**[P52][O-group]

[I] 若只冻结上述数学函数，以下变换都应合法：

$$
D_{mn}=\sum_g b_{ng}\left(\sum_{k\in g} A_{mk}q_{nk}
                   -z_{ng}\sum_{k\in g}A_{mk}\right),
\qquad Y_{mn}\simeq s^A_m s^W_n D_{mn}.
$$

它是同一整数语义的 group 因式分解；不需要逐个元素物化 r。采用它是否快是实验问题，不能因其不是 QServe kernel 就判错。对较一般的 offset 形式，group 修正对应 `-d_ng Σ A_mk`，同样不能漏掉 group 依赖。

### 4.3 Runtime activation quantization 与 per-channel 的特殊修正

[P] §5.1 将 A8 quantization 融入 QKV/FFN 输入前的 layernorm 或 activation；attention output projection 前还有独立 quantization 节点。§6.1 指定 per-token symmetric INT8 activations。这里的“Q 不量化”指 attention 的 Query 数据；QKV projection 的输入 activation 仍可量化为 INT8，二者不矛盾。[P51][P61]

[C] standalone quantization kernel 从当前 row 计算 FP32 amax，用 `127/amax` 生成 INT8 codes，把 `amax/127` 四舍五入存成 FP16 decode scale。转换 helper 使用 `cvt.rni.sat.s8.f32`。因此 **按未舍入 amax 生成 code，再使用舍入后的 FP16 scale 解码**，不必与“先舍入 scale，再以该 scale 生成 code”完全一致。源码这一选择明确，但是否成为我们 contract 的必要数值细节仍是 [O]。[O-quant][O-round]

[P/C] per-channel 路径与 per-group 路径不能只按 `G=K` 视为同一源码语义。§5.2.2 把 zero subtraction 放进 epilogue 时，明确用原始 `X` 近似替代量化后 `X̂=s^A A`。对应源码：

$$
Y_{mn}\simeq s^A_m s^W_n\sum_k A_{mk}q_{nk}
              -(s^W_n z_n)t_m,
\qquad t_m=\sum_k X_{mk}.
$$

代码将 `t` 存为 FP16；epilogue 读取它，而 group wrapper 明确不使用 `input_sum`。[P52][O-sum][O-channel][O-linear]

与精确 affine quantized linear 的差为：

$$
Y^{\mathrm{source}}_{mn}-Y^{\mathrm{affine}}_{mn}
\simeq s^W_nz_n\left(s^A_m\sum_k A_{mk}-\sum_kX_{mk}\right)
$$

（暂不计 scale、sum、epilogue rounding）。所以“把 zero correction 移到 epilogue”是可替换优化；**一旦选择原始 X 行和公式作为 C3 feature，该额外数值依赖就成为语义**。不能一边采用它一边宣称任意 `A(q-z)` 实现都严格等价。

### 4.4 SmoothAttention 与 KV4：哪些必须留在题内

[P] SmoothAttention 的核心是 `Q'=QΛ`、`K'=KΛ⁻¹`，在未量化时保持 `QKᵀ`。论文根据 Key 的 channel magnitude 构造 λ，实验取 α=0.5；为将 scaling fold 入 Q/K projection 并与 half-split RoPE 交换，要求每个 head 内 `λ_i=λ_{i+D/2}`。校准与 weight folding 可以离线完成。[P42][D-smooth]

[I] 若题目只接收已经平滑、已经量化的 KV，它评价的是 **KV4 消费**，不直接评价 SmoothAttention。如果输入输出间没有量化、又仅检查 `QKᵀ`，λ 完全相消，忽略 smoothing 也可能得到合法结果。因此想显式评价 SmoothAttention，需要将 reciprocal scaling、RoPE 边界及 K 量化的相互作用留在 contract 可观察路径中，或将相关表示作为外部输出。

[P/C] QServe 使用 dynamic per-head KV quantization；代码进一步明确为 **每个 token、每个 KV head** 一组 scale/zero，而非同一个 head 对全部历史共用一组参数。K 在 RoPE 后写入 KV4；每 page 中 codes 后附 FP16 metadata。该具体 page 拼接方式属于实现选择。[P51][O-kvwrite]

[C] 所读 asymmetric KV4 路径对一个 token/head 的向量取 min/max，存储：

$$
s=\operatorname{FP16}((x_{max}-x_{min})/15),\quad
z=\operatorname{FP16}(-15x_{min}/(x_{max}-x_{min})).
$$

producer 使用存储后的 scale/zero 量化到 unsigned 4-bit；consumer 使用对应 affine reconstruction，并通过 half2 bit tricks/FMA 降低开销。**这里 z 是浮点 metadata，可以非整数；它不是 W4 group zero 的 UINT4 语义。** 简化为整数 zero 是新的 variant，不能静默声称与此代码逐数值一致。[O-kvwrite][O-kvcodec]

[C] dense decode template 将历史 K/V 从量化 cache 解码；当前 K/V 则从本次 QKV tensor 读取，当前注意力计算可直接使用这些浮点值，同时将其量化写入 cache，供之后调用使用。prefill wrapper 也将 KV 写入 cache，而当次 attention 调用读取 QKV activation buffer。**“先量化当前 token，再用量化后的当前 token 参与当步 attention”不是该路径的等价替换**。[O-decode][O-model]

[P/C] §5.3 的目标是降低 KV4 unpack/dequant 与控制逻辑开销，避免省了 memory traffic 却变成 CUDA-core compute bottleneck。论文讨论 FP16 运算、bit tricks、metadata prefetch。代码仍可见 FP32 logits、max/reduction 与 `__expf`，不宜把论文的优化概述推广成“所有 attention 中间值必须 FP16”。对本 benchmark，accumulation/softmax precision 应由误差契约决定，而不是强迫照抄。[P53][O-decode][O-kvcodec]

### 4.5 Offline preparation / setup / timed runtime 的边界

| 工作 | QServe 来源边界 | 对 candidate 的建议 |
| --- | --- | --- |
| calibration、clip 搜索、rotation、SmoothAttention λ、activation-aware channel grouping、GPTQ 等 | 模型准备；不是每次 inference 工作。[P43][D-config] | C1–C3/C5 可外供固定参数；C4 也不应默认纳入完整校准或质量搜索 |
| fake-quant weights → codes/metadata → runtime packing | checkpoint 转换；旧 converter 输入已有 `model.pt/scale.pt`，不是从任意原始 W 开始的完整 QoQ algorithm。[O-convert] | 若任务输入是量化表示，属于 prepare；若 C4 声称生成表示，其生成成本必须计入该任务 |
| compute-aware W/metadata reorder | 静态权重准备。[P52][O-linear] | 可 setup，计 setup time 和 persistent storage |
| 当前 X 的 amax、codes、scale、sum、必要 layout conversion | online；可以与前序算子融合。[P51][O-quant] | 必须在本次调用计时内；若前序算子不在题内，不可假装融合成本为零 |
| 当前 K/V 的 RoPE、min/max、codes、metadata、append | online；历史 cache 会跨调用保留。[O-kvwrite][O-decode] | C5 明确计时并检查状态；不可视为固定权重 setup |
| 编译、shape autotuning、graph capture、初始化 workspace | 不是论文定义的 kernel-agent policy | [U] unspecified by source；[O] benchmark designer must decide，尤其不能把真实输入统计量带入预热缓存 |

### 4.6 两种 reorder 不应混为一谈

[P] **activation-aware channel reordering**（§4.3.3）根据 channel salience 改变哪些元素共用量化 group，可能改变最终量化近似；它属于 producer/模型变换，要求 activation/weight 的通道对应保持正确。**compute-aware weight reorder**（§5.2.1）则把既定 codes 和 metadata 按计算消费顺序重排，目标是更少地址计算、更连续的 load。[P43][P52]

[C] 原 kernel 围绕 32×32 tile、thread/lane 对应、nibble interleave、metadata transpose、128-bit load、`__vadd4`、shared-memory swizzle、异步 copy、多阶段 pipeline 和 small-M K partition 构建。[O-linear][O-group]

[D] 这些可作为 optimization inspiration，不能全变成必须满足的合同。**不建议把“复刻 QServe reorder”单独列为首个 feature**：若固定所有输出 byte，它容易变成已存在的 repack task；若只是 setup 内自由转换，则它是所有 linear candidates 的优化轴。只有外部 interoperability 本身是目标时，才有理由强制某个物理 layout。

## 5. 三种 task input boundary 的比较

下表是 [D] 设计比较，不统一规定全部候选的入口。

| 边界 | 最小入口 | 实际保留 | 留在题外 / 无法据结果证明 | 主要代价 |
| --- | --- | --- | --- | --- |
| B0：pre-quantized input | `A8,sA,qW,group metadata,sW` | C1 的整数分组重建和 linear；表示消费者的正确性与优化 | runtime A quantization、protective producer、校准、模型质量 | 最容易隔离 feature，但 setup 预展开可吸收 consumer 工作 |
| B1：固定低比特 W＋runtime A quantization | 当前浮点 `X`，固定 `qW,metadata,sW` | B0＋row amax/quantization/scale 的数据依赖；C3 可增加原始行和 | W 的生成、校准；未把 norm 放入入口就不评价 norm fusion | 最接近首 pilot 偏好；但与 SOL-020 的流程边界已有重叠 |
| B2：更完整 representation generation | 浮点 `W` 与已声明的量化策略/参数；可另接 X | C4 的 progressive producer、保护机制、外部 codes/metadata；若附 consumer，可查 producer-consumer 一致性 | 若固定 scale/clip，则不评价它们的选择；若不供校准数据则不评价 QoQ 质量优化 | 离线准备可能主导成本；exact producer 规则与 benchmark 范围更难冻结 |

**B2 还需拆开两个容易混淆的入口。** “给 fake-quant W 与已有 scale/zero，让 agent 转换/packing”更接近官方 checkpoint converter，但主要评价 representation conversion；“给原始 W，让 agent 生成两个阶段的参数和 codes”才评价 progressive representation generation。二者不能共用一个模糊的 correctness 说明。[O-convert][D-utils]

推荐先比较 B0/B1，保留 B2 作为独立 producer 题。把全部 QoQ calibration/GPTQ/model quality 纳入一个最小 kernel task，会改变评价对象；本报告不建议这样扩张。

## 6. Representation ABI、setup 与可观察性的共同设计轴

### 6.1 Fixed canonical ABI 与 logical-representation-only

| 维度 | Fixed canonical external ABI | Logical-representation-only |
| --- | --- | --- |
| 对外接口 | 明确 byte packing、axes、scale/zero dtype 与意义 | 只固定逻辑 q、b、z/offset、scale 和 decode 关系；仍须有实际输入适配接口 |
| 合理示例（未冻结） | `qW:uint8[N,ceil(K/2)]`，相邻 k 的偶数 code 在低 nibble；metadata 独立连续数组 | prepare 接收逻辑 codes/metadata，agent 自行生成内部 packed object；也可提供注册的 decoder/export adapter |
| 核心好处 | 同一输入 byte 可交给所有 agent；容易 exact 检查外部表示、检查跨实现消费 | 便于试验新 layout，减少把特定 storage ABI 当方法本身的风险 |
| 实现自由 | setup 可转换成任意私有布局；不要求内部 byte 一致 | 更大，但必须公布编码/解码接口与对象所有权，否则不可执行、不可验证 |
| 风险 | 简单 ABI 的 unpack 代价可能不同于 QServe；padding/nibble 顺序是设计选择 | 若允许一个不透明对象暗藏 FP16 权重，仅凭 Y 正确不能证明 low-bit representation 被使用 |
| C4/C5 的外部输出 | 若 codes/metadata/state 是 contract 输出，可以按冻结规则 exact 检查 | 多种等价表示不宜逐 byte 比同一 oracle；需固定可解码内容、允许集或 canonical export，否则 oracle 不唯一 |

**logical-only 不等于连 q 的逻辑意义也让 solver 任意定义。** 逻辑 zero domain、group 轴、scale 意义必须固定，才能建立可执行 oracle。建议第一 pilot 使用简单 canonical 外部表示＋私有内部布局；这是当前偏好，仍为 [O]。source 没有定义我们这个 ABI，因此 nibble 顺序、tail padding、stride 支持等均为 **[U] unspecified by source；[O] benchmark designer must decide**。

### 6.2 必须面对的 setup 预展开问题

[I] 对固定 W，C1/C2 的 `r` 与 `sW*r` 都与当前 activation 无关。允许权重预处理便意味着完整 INT8/FP16 expansion 也有可能成为合法策略，除非资源合同另有限制。这不是输出 checker 能凭数值检测的错误；它可能是合法的时间换空间。

建议人工选择以下之一，或两者分轨：

| 方案 | 合规与评价含义 | 优缺点 |
| --- | --- | --- |
| R-compressed | 允许 reorder/repack，但对 persistent representation 的总存储或 expansion 设公开预算；预算须足够容纳必要 metadata 与合法优化 | 更直接保留低比特存储→runtime 消费压力；会引入资源观察机制与边界设计 |
| R-lifecycle | 允许完整展开；同时报告 setup、persistent/peak memory、runtime 与按调用次数 R 的摊销曲线 | 保留策略选择自由；只看其中 runtime 一列不能解释为在线重建能力 |

**本报告不自行决定 expansion 禁令、内存上限或 R 值。** 目前可安全声称的题意是“给定分组整数表示的 linear 计算”；若要升级为“受限存储条件下的在线重建”，必须在冻结前补上可验证的资源合同。

建议将生命周期写成 `prepare(fixed_weight_representation, public_shape_info) → prepared_object` 与 `run(current_input, prepared_object) → output`。prepare 可以读取固定 codes/metadata，不可读取将来每次变化的 X、Q/K/V 或 cache 内容。修改固定 W/metadata 后必须重新 prepare；不应拿“修改了 W 却复用旧 prepared object”的未定义调用来判错。

计量至少含 `T_setup`、persistent extra bytes、peak temporary bytes、`T_run` 和

$$
T_{amortized}(R)=T_{setup}/R+T_{run}.
$$

R 是 scenario 轴而非隐藏常数。原始 canonical buffers 是否长期保留、内部副本能否替换它们、CPU/GPU setup、H2D/D2H、JIT 和 autotuning 是否分列，都为 [O]。实际每调用必需的 conversion、reduction、workspace initialization、同步和跨 kernel 依赖必须包含在被计时的 computation flow 中；不能只计最终 GEMM。

### 6.3 Evaluator 的观察边界

- **外部数值**：对照冻结的量化函数所得结果；不能对照原始 FP16 linear 后以宽松误差近似替代 feature oracle。Y 的 shape/dtype、finite 规则、atol/rtol 和误差聚合方式待决定。
- **外部表示 / state**：只有其确实是 contract 输出时才要求 exact codes/metadata/state。canonical bytes 可 exact；浮点 metadata exact 检查须先固定 producer 的 rounding/reduction 规则。私有 intermediate 不要求物化或导出。
- **写集合**：若声明输入只读则必须保持；C5 的合法 cache slots 与未写区域必须检查，不能仅检查返回 tensor。
- **生命周期与资源**：若选择 R-compressed，需要可覆盖私有分配的持久/峰值存储观察；仅 tensor list、源码 regex 或输出一致不足以证明合规。若只做到成本记录，应如实标明没有强制 compressed-only。
- **实现路径**：Y 正确不证明具体 Tensor Core、RLP、fusion、INT8 buffer 物化或 HBM traffic。可在后续实验将 profiling 作为解释证据；不把某条指令列为 correctness 必要条件。

## 7. Candidate C1：分组整数重建的 pre-quantized W4A8 linear

**一句话定义。** 给定 A8 与外层 activation scale，将 group-dependent 的 4-bit weight codes 和整数 metadata 解释为合法 INT8 逻辑权重，再完成带外层 scale 的 linear。

| 项目 | 候选设计及审计结论 |
| --- | --- |
| Paper/code provenance | §4.1 Eq.4–5、§5.2.3；旧 `from_linear` 的两级参数导出、group kernel 的 reconstruction 和 scale epilogue。[P41][P52][O-linear][O-group] |
| GPU 非平凡性 | 解包、group indexing、整数 scale/offset、8-bit lane 与 signed 运算衔接；tile 内重用、寄存器/共享内存压力与不同 M 的带宽/算力权衡 |
| 最小 input/output | 输入 `A:int8[M,K]`、`sA[M]`、`qW[N,K]` 的 packed representation、`b[N,K/G]`、`z[N,K/G]`、`sW[N]`；输出 `Y[M,N]`。这里是逻辑 shapes；physical packing、scale/output dtype 尚未冻结。bias 不是 retained feature，可省略 [D] |
| 必须固定的 semantic contract | 选择 paper 型 `r=b(q-z)` 或明确命名的 offset 型 `r=bq-d`；group 沿 K、作用于哪个 n；r 可由 signed INT8 表示；数学 dot 与外层 scales；合法输入范围及溢出政策。feature variant 的 b/z 必须能逐组变化并影响结果 |
| Implementation freedom | 任意内部 packing、重排、fused 或多 kernel、INT8/浮点等价计算、group factorization、split-K；不要求完整 r 物化。setup expansion 按 §6.2 待定政策 |
| Evaluator 观察 | Y；read-only inputs；跨 group metadata 的见证输入；prepare invalidation；若声称 runtime 低比特消费，还需对应资源/cost 观察。只看 Y 不能辨别是否先展开 |
| Representation output / state / mutation | 不必输出 q/r；stateless 数值 task。允许不可变 prepared object，不等同于动态 KV 状态；输入不应被未声明修改 |
| Setup / timed runtime | W/metadata reorder、packing 可 prepare 并记成本；本次 A 的转换、在线 reconstruction 或其等价算法、dot、scale 均在 run。若完整 r 预展开，按 R-lifecycle 记录并单独解释 |
| H100 合理性 | 合理，UINT4 storage→INT8 dot 可利用 H100 INT8 Tensor Core；small-M 更敏感于读取/launch，大 M 更敏感于解码能否喂满矩阵计算。源码是否能直接编译运行未测试 |
| 最简单正确实现 | [I] run 内完整解包/重建 INT8 r，调用可用 INT8 GEMM，再 scale；若库约束不允许则使用朴素独立计算。该多阶段实现可作为 correctness baseline，不预设为性能基线 |
| 高性能空间 | 读 packed W 时局部重建；提前重排 b/z；pipeline；按 M 分派；group sums 的代数改写；workspace与fusion折中 |

**最小区分见证（设计示意，未实现）。** 两个 group 各只保留一个非零 activation，均为 1；相应 `q-z=1`，`b₀=1,b₁=2`，外层 scale 均为 1，则 `D=3`。把两组 b 当同一个 1 会得 2。真实 G 可仍为 128，其余位置 activation 为 0。还应有跨 n 的不均匀 metadata、nibble 交换、负 r、unsigned product 超过 127 但最终 r 合法的见证。

**有限 nearest-neighbor。** 相比 SOL-020，C1 没有动态 A producer，整体边界更小；增量不能说成更完整，而是显式的整数重建域。相比 TritonBench `int4_matmul.py`，两者都有 `group(q-zero)*scale` 和在线解包，真正区别是 **整数 b、INT8 r 合法域、外层 per-channel scale、A8 输入与整数 dot 语义**。若只说“group metadata→dequant→GEMM”，已有 INT4 题已覆盖。[SOL-ref][TB-int4]

**[O] open design decisions。** pre-zero vs post-scale offset；b 的合法域是否仅按实际 q 保证 r 合法还是要求全 codebook 安全；G；canonical bytes；sA/sW/Y dtype；累加与最终 tolerance；setup expansion 与内存政策。其余数值和退化输入项见 §12。

## 8. Candidate C2：动态 A8 quantization＋分组重建 linear

**一句话定义。** 从本次浮点 activation 计算 per-token symmetric A8 representation，并消费固定的 progressive W4 group representation，返回同一量化语义下的 linear 输出。

对普通非零有限 row，其候选数学骨架为：

$$
a_m=\max_k|X_{mk}|,\quad
A_{mk}=\mathcal Q_8(X_{mk};a_m),\quad
s^A_m=\mathcal S_8(a_m),\quad
Y_{mn}\simeq s^A_m s^W_n\sum_k A_{mk}r_{nk}.
$$

`Q8` 的 rounding/clamp、`S8` 的存储精度、二者使用舍入前还是舍入后的 scale 需固定。它们不是 agent 可随意更改的量化算法；本轮仍保留 [O]。不要求 agent 对外返回 A 或 sA。

| 项目 | 候选设计及审计结论 |
| --- | --- |
| Paper/code provenance | §5.1 的 runtime activation quantization、§6.1 的 per-token symmetric A8，加 C1 的来源；standalone `quant_kernel`；attention output 后调用 quant 再调用 linear 的模型路径。[P51][P61][O-quant][O-model] |
| GPU 非平凡性 | 先完成 row reduction 才能量化该行，随后 GEMM 消费；A 的写回/再读、量化与GEMM的fusion粒度不同；同时保留 W 的分组重建开销 |
| 最小 input/output | 浮点 `X[M,K]`＋C1 固定 weight inputs，输出 `Y[M,N]`。输入可选 FP16 或 BF16；原代码 FP16 不自动约束 benchmark dtype |
| 必须固定的 semantic contract | C1 全部数值语义＋row scale 轴、Q8/S8 规则、全零 row、数值有限域。每次 X 变化都要对应本次量化函数；不得直接计算未量化 `X·Ŵᵀ` 来替代 |
| Implementation freedom | 一个 entrypoint 可调度多个 kernel；A/sA 可为私有 transient buffer，也可融合/重算；有合法的数值等价变换时，不要求显式执行一次 quant kernel |
| Evaluator 观察 | Y 与 input preservation；每次调用变化的 X、row magnitudes、rounding 边界、零 row；输入身份相同而内容变化时不能复用陈旧 A；C1 的 group metadata 见证；全 run 时间和 setup/storage |
| Representation output / state / mutation | 首版可仅输出 Y、stateless；A8 表示是内部语义，不强制 materialize。另设 producer-output variant 会改变题目边界，应独立标注 |
| Setup / timed runtime | 固定 W 的 prepare 合法；当前 X 的 reduction、scale、量化、转换与所有后续计算须计时。norm/activation 若没有作为输入计算包含，不能把其 fusion 收益算作已测能力 |
| H100 合理性 | 合理；small-M 中量化 launch 可显著影响总延迟，larger-M 中 producer bandwidth 与矩阵计算吞吐共同重要。比直接在 H100 搬 SOL 的 native NVFP4 `_scaled_mm` 更适配已有 INT8 能力，但不预言更快 |
| 最简单正确实现 | [I] 独立 row quantization → 独立 W reconstruction → INT8 GEMM → scale，全部算进 run；固定 W 展开若移到 setup，必须在允许的 track 中报告其成本 |
| 高性能空间 | row quantization 向量化、不同 M 的 launch 合并、量化输出适配消费布局、producer/consumer融合或pipeline、按需重建 W、metadata reuse |

**Evaluator 的关键语义见证。** 选择至少一个 row 有 outlier 与多个非格点值，使 `X·Ŵᵀ` 和 `Q8(X)·rᵀ` 的差超过未来 tolerance；同时安排多个幅度显著不同的 row，区分 per-token scale 与全 tensor scale。不能只用可被精确量化的 X 来验证 runtime quantization。若该差始终被最终容差吞掉，需要重新设计见证/误差规则，而不是强制导出内部 A。[D]

**有限 nearest-neighbor。** SOL-020 是最强对照，已有 BF16 X→动态 NVFP4→GEMM，权重也在输入生成阶段预量化。C2 增量是 **A8 token scale 与整数 group reconstruction 的联合数值结构、相对 generic INT4 的 INT8 重建合法性、受控 group control，以及 setup/storage/runtime 的可解释成本**。若拿掉这些，只留下“动态量化＋低比特 linear”，C2 的新增覆盖很弱。相对 TritonBench W4A16 consumer，C2 还把 activation producer 纳入题内，但 producer＋GEMM 不是领域新事物。[SOL-ref][TB-int4]

**[O] open design decisions。** C1 的所有 [O]，再加 X dtype、Q8 与 S8 的精确数值模型、zero row、量化饱和范围、是否附加 norm/activation（建议首 pilot 不附加）、是否准许库调用及编译/graph capture 政策。

## 9. Candidate C3：per-channel W4A8 的原始行和修正

**一句话定义。** 同时消费当前 X 的量化整数 dot 和未量化行和，使 per-channel asymmetric W4 的 zero correction 按 QServe 的原始 X 近似公式作用于输出。

| 项目 | 候选设计及审计结论 |
| --- | --- |
| Paper/code provenance | §5.2.2 Eq.11–13 中 `X̂→X` 替代；`quant_kernel_fuse_sum`；per-channel epilogue 的 `psums*wscale*ascale-w_sz*a_ssum`。[P52][O-sum][O-channel] |
| GPU 非平凡性 | amax 与行和两个 reduction；sum精度/大数抵消；A8 dot与浮点修正的数据依赖；small-M 下融合统计量的收益可能重要 |
| 最小 input/output | `X[M,K]`、packed `qW[N,K]`、`sW[N]` 与 `sW*z[N]`（或 z）；输出 Y；A8 scale 和原始 row sum 在调用内生成 |
| 必须固定的 semantic contract | §4.3 的双路径公式，特别是 `t=ΣX` 而非 `sAΣA`；A8 规则；scaled zero 的意义和精度；t 的存储/累加数值语义。此候选没有 group b |
| Implementation freedom | 单/双reduction、row sums融合、任意dot路径、epilogue fusion或独立修正；可以用数学等价形式，不要求作者的寄存器布局 |
| Evaluator 观察 | Y、非零 zero、`ΣX≠sAΣA` 的见证、多尺度rows、sum overflow/cancellation domain；全流程时间。t不是外部输出则不要求 exact 中间值 |
| Representation output / state / mutation | 无必要表示输出；stateless；不修改输入；prepared W只读 |
| Setup / timed runtime | W reorder和scaled zero预计算可setup；当前X的amax、quant、sum、dot和修正全部timed |
| H100 合理性 | 合理；与per-group重建具有不同瓶颈，可比较small/large M。未测性能，不将“融合一定零开销”当事实 |
| 最简单正确实现 | [I] 分别量化X、求原始行和、unpack q，做dot并按公式修正；合规但不保证快 |
| 高性能空间 | 共享X读取以同时求amax/sum、统计量与前序kernel融合、q只unpack到非负INT8、修正移到epilogue |

**有限 nearest-neighbor。** SOL-020 的 FP4 representation 无整数 weight zero correction；TritonBench group INT4 kernel 使用 `(q-z)*floating_scale`，不包含原始 X 行和这一独立数值分支。因此 C3 明确增加了一个来源可定位、Y 可观察的依赖。一般 asymmetric quant GEMM 本来就有 zero correction，不能把“有行和修正”本身当成未覆盖；这里的可区分点是 **原始 X 而非量化 X 的修正语义**。[SOL-ref][TB-int4]

**限制与建议。** C3 的特色部分来自作者为性能采取的近似选择；若团队认为只应保留 progressive group 的核心方法，完全可以不选 C3。它被列为候选，是因为选定该近似后 correctness 可清晰定义，而非因为所有 QServe-inspired tasks 都应强制它。不要把 C3 当 C1 的简单 `G=K` control。

**[O] open design decisions。** 是否有研究价值去冻结该近似；是否保留 FP16 t 的 rounding；sum可能overflow的输入域；量化与输出容差；pre-scaled zero ABI；runtime setup政策同前。

## 10. Candidate C4：protective progressive representation producer

**一句话定义。** 将浮点权重按公开的两阶段量化规则生成 codes、整数 group metadata 与外层 scale，使重建值处于约定 INT8 域，并把这些表示作为可独立消费的外部输出。

| 项目 | 候选设计及审计结论 |
| --- | --- |
| Paper/code provenance | §4.1 的两阶段与protective range；DeepCompressor `ProtectiveQuantRange.construct`、多阶段quantizer配置、QServe exporter。[P41][D-range][D-info][D-config][D-utils] |
| GPU 非平凡性 | channel统计量→第一阶段→group统计量/参数→第二阶段→pack 的多粒度数据依赖；近量化边界的舍入、退化组、读写流量和不必要intermediate |
| 最小 input/output | 输入 `W[N,K]`＋冻结的量化策略；最小可控版本另供 `sW[N]`，省去校准/scale选择。输出 canonical `qW,b,z或d,sW`。若sW为输入，可只原样引用而不再生成；consumer输出Y不是必需 |
| 必须固定的 semantic contract | 两阶段的先后与保护域；第一阶段量化规则；第二阶段b/zero/code生成规则；输出每字段含义；合法重建域。仅保证 `r∈INT8` 不够，否则任意全零表示也可能合规 |
| Implementation freedom | fusion、多pass、重算、vectorized packing、并行reduction；不要求中间r0物化；若canonical输出已定，则必须在返回前完成其转换 |
| Evaluator 观察 | 外部codes/metadata按冻结producer规则检查；解码/重建域；独立consumer一致性作为附加检查。仅检验Y或重建误差不能证明选定producer规则正确；不能只验证self-consistency |
| Representation output / state / mutation | **需要外部representation output**；可stateless。若选择logical-only可多种等价表示，必须先定义允许集/规范化decoder，否则exact输出无唯一答案 |
| Setup / timed runtime | 编译、固定策略表可setup；本任务每次变化的W、相关统计量、量化与packing都是被测producer工作。在serving应用中它属于offline成本；不要伪装为每token在线工作 |
| H100 合理性 | 作为大矩阵producer吞吐任务合理；主要是reduction/转换/带宽，不是INT8 GEMM性能题。其优先级低于C2，因服务生命周期上的摊销可能非常大 |
| 最简单正确实现 | [I] 多阶段通用张量运算：按channel处理第一阶段，再按group生成参数/codes，最后canonical pack。未实现、未执行 |
| 高性能空间 | 融合第一阶段与group statistics、减少全矩阵temporary、复用scale广播、tile局部packing、用固定量化政策减少分支 |

**一个可讨论的最小 producer 边界。** 供给 `sW` 与已选 clipping 参数，从 `r0=Q8_protect(W/sW)` 开始，再生成 group b/zero 与q。这样保留“保护域影响后续可表示性”，删去模型校准、Hessian/GPTQ与质量搜索。若改成只给 fake-quant W和全部参数再pack，则应改名为representation conversion，不能声称测试了protective参数生成。

**不能把简化的 RTN producer 叫作完整 QoQ。** 补充配置启用了GPTQ；较新PostScale的protective range按dtype/zero domain搜索，不是源码中一个普遍硬编码的119。论文pre-zero路径可采用其 `[-119,119]` 依据，但我们不把该常数无条件移植到所有exporter模式。[D-config][D-range]

**有限 nearest-neighbor。** SOL-020在`get_inputs`中生成W表示，agent的run边界不包含这部分；其A量化虽在run内，却没有将codes/metadata作为输出。TritonBench同一文件含`quantize_int4` helper，但consumer task与独立producer评价不是一回事；KernelBenchX `linear_w4a16`已有“浮点W、runtime W4”的题意，reference却是`F.linear`且不外露codes。KernelGenBench的INT4 preprocess已经exact检查表示输出。因此C4的可解释增量应限定为 **两阶段依赖＋protective重建合法性＋明确producer oracle**，不能泛称首个representation-generation题。[SOL-ref][TB-int4][KBX][KGB]

**[O] open design decisions。** supplied scale还是生成scale；RTN还是保留GPTQ；pre-zero还是post-offset；全零/常量group；rounding和scale下界；输出ABI；是否包含独立consumer；exact浮点metadata规则。来源不定义我们的简化producer整体，故该整体为 **[U] unspecified by source；[O] benchmark designer must decide**。

## 11. Candidate C5：SmoothAttention-aware KV4 decode 与 append

**一句话定义。** 对当前浮点Q/K应用相互配对的smoothing与RoPE，读取历史KV4 cache计算decode attention，同时用当前token/head统计量生成并追加新的KV4状态。

这里选“单个decode step＋append”作为最小entrypoint，而不是完整serving。旧history已含最终KV4 codes/metadata。可先用连续cache和显式slot mapping，去掉allocator、调度与稀疏attention；这不等于删除状态语义。[D]

候选语义骨架（按所读source的当前token行为）：

$$
Q'_t=\operatorname{RoPE}_t(Q_t\Lambda),\quad
K'_t=\operatorname{RoPE}_t(K_t\Lambda^{-1}),
$$

$$
K^*=[\operatorname{Dec}(C^K_{<t}),K'_t],\quad
V^*=[\operatorname{Dec}(C^V_{<t}),V_t],\quad
O_t=\operatorname{softmax}(Q'_t(K^*)^T/\sqrt D+mask)V^*.
$$

并把 `Quant4(K'_t)`、`Quant4(V_t)` 及相应metadata写入指定slot，供下一次调用读取。若改为当前token也先量化再attention，那是显式的 **current-token-quantized variant [D/O]**。两者均可设计，但不能共用oracle而默默混换。

| 项目 | 候选设计及审计结论 |
| --- | --- |
| Paper/code provenance | §4.2 Eq.7–9，§5.1 KV管理，§5.3 KV4优化；SmoothAttention权重fold、RoPE后cache写入、dense decode template。[P42][P51][P53][D-smooth][O-kvwrite][O-decode] |
| GPU 非平凡性 | nibble解码与动态metadata读取、当前min/max/reduction、RoPE与量化边界、GQA复用、历史cache带宽、softmax稳定性、append写集合；fusion减流量也可能增加register/ALU负担 |
| 最小 input/output | `Q_t[B,Hq,D]`,`K_t,V_t[B,Hkv,D]`，历史packed K/V及各自`scale/zero[B,T,Hkv]`，λ、position/RoPE参数、length/slot mapping；输出`O_t[B,Hq,D]`，以及追加后的cache/state（返回或声明in-place） |
| 必须固定的 semantic contract | head映射、λ对应关系、RoPE配对/位置、K量化边界、动态per-token/head统计轴、KV4 codec、mask、当前token精度选择、追加slot及未写区域保持；历史K/V必须来自指定状态 |
| Implementation freedom | 多kernel或融合、连续/分页私有layout、KVmetadata预取、向量化dequant、按T分块并合并softmax统计量；允许数值合规的higher-precision accumulation；不要求half2 bit trick |
| Evaluator 观察 | O与可观察cache mutation；codes/metadata在canonical规则冻结后检查；未写slots不变；至少两步链式消费以发现“当步O正确但没有写cache”；position、head和slot边界的见证 |
| Representation output / state / mutation | **需要cache state和mutation观察**。如果只返回O而丢弃调用后的state，就没有完整评价此feature。私有cache layout可用声明的adapter，但不能让adapter把错误state重新生成正确答案 |
| Setup / timed runtime | λ校准、固定cos/sin表、cache容量分配可setup并报告；当前scaling、RoPE、KVquant、append、history解码和attention均timed。变化的history不能在setup无成本展开成持久FP16副本 |
| H100 合理性 | 合理，尤其长历史decode；KV4节省读流量但decode可能受ALU/metadata/launch限制。较大prefill query块不具有同样memory-bound假设，需独立解释；不把QServe A100收益当H100预测 |
| 最简单正确实现 | [I] 分别smooth/RoPE，解码history到临时浮点tensor，与当前浮点K/V拼接后attention，另量化append；完整flow可正确但代价高，临时存储需报告 |
| 高性能空间 | history按tile解码消费、current统计量与append融合、GQA复用、metadata向量读、split-context softmax合并、减少控制/地址计算、按T/B分派 |

**SmoothAttention 的 retained feature 要诚实命名。** 若输入已经是平滑后的Q/K且λ不可观察，此题只能声称测试“SmoothAttention准备后采用的KV4 runtime”。上面选择显式λ是为了使其参与量化结果；相较作者离线fold入projection的常用路径，它引入额外runtime工作，属于benchmark抽象，不应将其开销归为原QServe不可避免成本。

**关于GQA与RoPE。** 每个KV head的K尺度必须与共享它的Q heads对应；若要声称pre/post-RoPE的fold等价，则需相同旋转pair共享λ。可先限定MHA或明确的GQA mapping简化接口，但不能任由head-axis broadcast含糊。若题目从post-RoPE raw Q/K开始，则旋转计算不在题内；不要再声称评价了RoPE兼容性。[P42][D-smooth]

**有限 nearest-neighbor。** SOL-020与TritonBench INT4 GEMM都没有attention history或cache写集合，只是间接的codec/scale对照；为避免虚假差异，本报告补查同一TritonBench的`fill_kv_cache`，其已有INT4/INT8、scale/zero和分页写入接口。因此C5不能宣称“新增量化cache mutation”。在所查样本内，更明确的增量是 **reciprocal smoothing＋RoPE边界＋动态KV4＋历史读/当前写/后续再读的联合合同**。既有总调研也已发现其他量化cache组合任务，本轮不据有限样本宣称首次生命周期评价。[TB-kv][Prior]

**[O] open design decisions。** 连续还是paged canonical state；是否显式λ；pre/post-RoPE入口；MHA/GQA；当前token行为；浮点zero还是整数zero；常量head处理；cache reset/计时重放；重复slot、alias、padding、mask、最大T；state exact与O tolerance。来源没有给出我们这个最小entrypoint，因此整体为 **[U] unspecified by source；[O] benchmark designer must decide**。

## 12. 来源差异与尚未冻结的决定台账

以下内容不会因本报告给出建议而自动冻结。“来源有某实现”与“benchmark已选它”分开记录。

| 决定 | 来源是否明确 | 当前结论 / 建议 |
| --- | --- | --- |
| 首pilot入口 | 来源含离线W、在线A等多个层次；没有我们的task边界 | **[U] unspecified by source；[O] benchmark designer must decide**。倾向B1，B0作隔离对照 |
| C1/C2 zero domain | 论文/旧exporter是nibble zero；补充算法支持PostScale | **[O]**。先选一个命名清楚的variant；不能用`group_zero`一个字段同时表示两者 |
| Group scale dtype与域 | 论文记UINT8；runtime byte；补充converter检查非负且≤127 | **[O]**。逻辑范围与storage dtype分别规定；不要复制早期brief的`[1,8]`并声称来自paper |
| INT8 reconstruction的合法输入域 | 来源要求最终可表示；具体producer约束随路径变化 | **[O]**。说明按实际q还是全部codebook验证；禁止用溢出/饱和偷偷改变数学映射 |
| Protective range的对象 | paper明确第一阶段`[-119,119]`；补充代码按zero domain计算 | **[O]**。C1/C2可外供合法表示；C4若用paper路径保留此来源，不推断所有mode都相同 |
| G与shape集合 | paper/所读group kernel用128，kernel中G编译为128 | **[O]**。G=128是有依据的起点，不是方法唯一G；不把kernel当前支持shape当未来agent限制 |
| Canonical layout、nibble顺序、metadata排列 | 原实现给特定layout；未定义我们建议的简单ABI | **[U] unspecified by source；[O] benchmark designer must decide**。倾向简单canonical＋setup转换 |
| Metadata/output FP16、BF16或FP32 | paper/runtime有FP16；早期brief选FP32 | **[O]**。换dtype是显式benchmark variant；不能归为完全源码数值复现 |
| Activation rounding、saturation、scale舍入位置 | 源码有rni.sat、FP32 amax与FP16 decode scale | **[O]**。可采用来源，也可制定简化模型，但必须说明rounding与scale阶段 |
| 全零A row、常量KV head、scale下溢/零值 | 所读runtime直接除以amax或range，缺少覆盖全部退化输入的明确数学保证 | **[U] unspecified by source**（健壮的benchmark行为）；**[O] benchmark designer must decide**：定义分支或排除合法域，不能把NaN当正确输出 |
| NaN/Inf、负scale、异常metadata | 来源不是公共benchmark合法域规范 | **[U] unspecified by source；[O] benchmark designer must decide**。倾向先限有限输入/有效metadata并明确拒绝方式 |
| Bias、residual、activation/norm fusion | serving存在；最小feature不必包含 | **[O]**。建议首pilot省去；未测算子不可宣称已评价 |
| 累加数值语义与整数溢出 | source group kernel用s32累加；paper不是任意K的整数溢出规范 | **[U] unspecified by source**（通用K上界/overflow policy）；**[O] benchmark designer must decide**。用公开合法K/值域保证数学整数和可实现，别要求INT64指令 |
| Y的atol/rtol与聚合 | QServe没有我们任务的evaluator；早期brief只是草案 | **[U] unspecified by source；[O] benchmark designer must decide**。先正对照和数值分析，不能沿用SOL99%或brief阈值当已验证标准 |
| C3原始sum vs量化sum | 来源明确用原始sum近似 | **[O]**。若保留C3则是必需语义；若改量化sum则明确不同variant |
| C4 parameter generation / calibration | 配置含GPTQ、clip/smoothing等；旧converter输入已fake-quant | **[O]**。需选RTN简化或更大producer；paper没有给我们删减版唯一算法，删减版属 **[U] unspecified by source** |
| KV zero dtype与当前token路径 | 所读code是FP16 zero；当前token使用本次浮点K/V | **[O]**。若改变，写variant并换oracle，不能仅称layout优化 |
| λ校准、下界、显式/折入权重 | paper给α和配对约束，code有fold；benchmark输入域另需规定 | **[O]**。λ可外供正有限值；其允许范围/零channel处理为 **[U] unspecified by source** |
| Cache state ABI、slot重复/alias、padding保持 | 来源有paged实现，但没有我们最小接口的全部行为 | **[U] unspecified by source；[O] benchmark designer must decide**。先限制唯一有效slots等可简化，必须公开 |
| 可否持久展开、persistent/workspace limit | QServe选择压缩runtime，不等于benchmark禁止其他实现 | **[U] unspecified by source；[O] benchmark designer must decide**。R-compressed/R-lifecycle二选或分轨 |
| Setup成本、摊销R、warm/cold cache | 无适用于本benchmark的来源规定 | **[U] unspecified by source；[O] benchmark designer must decide**。至少报告setup/storage/run/摊销，不隐藏input-dependent工作 |
| 库调用、inline PTX、autotuning、graph capture、timing统计 | 非QServe method定义 | **[U] unspecified by source；[O] benchmark designer must decide**。允许多launch已由用户明确；其余待freeze |

## 13. 对早期“分组 code＋整数 metadata→重建→GEMM”种子的专项裁决

### 13.1 它保留了什么

**有条件地保留了有意义的algorithm/system coupling。** 将组间浮点scale的自由度限制为整数b与共同channel scale，使每个group的重建仍落入INT8，提供了低比特存储与INT8计算之间的连接。b/z实际逐组变化时，其作用无法一般地移到一个channel epilogue scale，因而不像per-channel普通INT4解包那样简单。[P41][O-group]

但这种结构 **在数学上仍是group-affine quantized linear的一种受限表示**：令普通group浮点scale为 `sW_n*b_ng`，即可表示相同权重。不存在仅凭函数形式证明它全新、或强制某个GPU实现的结论。相对已有INT4任务，价值在于这个子域、生命周期和受控评价是否被清楚暴露与验证。

### 13.2 什么时候会退化

| 简化 | 后果 |
| --- | --- |
| b恒1、z恒8，且当作feature主任务 | 只剩固定偏移的nibble decode；group-dependent feature消失。只能作公开control |
| 每个n仅一个group，并忽略metadata变化 | 很接近per-channel量化；难观察跨group的索引/尺度错误 |
| b改成任意浮点scale，去掉INT8 r约束 | 变成更普通的group W4A16/dequantized GEMM，删除了声称保留的整数耦合 |
| 给agent完整r或FP16 W作为同等输入 | reconstruction问题被预先解决；可作baseline，不能冒充同一输入边界 |
| 允许无成本persistent expansion，仅报最后GEMM | 数学依赖尚在，但runtime reconstruction的系统压力被隐藏 |
| 只用round-trip良好的codes和常量metadata、宽松输出误差 | 可能无法区分错group、漏zero、跳过A量化；来源结构虽写在题面，实际未被观测 |
| 要求必须生成r、必须单launch、必须`vadd4` | 误杀合法factorization或不同硬件路径，变成复刻实现题 |

### 13.3 对早期 brief 的具体修订建议（未改文件）

1. 将“G=128、b∈[1,8]、FP32 scales/Y、固定tolerance”移入待决定栏。`[1,8]`让所有`b*q≤120`，确实是方便的安全子域，但消除了unsigned product>127的lane区分场景；`r∈[-120,120]`也不等于source的protective producer或完整合法域。
2. 保留 `r=b(q-z)` 作为 **paper-pre-zero variant** 的清楚公式，同时记录PostScale支持；不直接用`int8 s2_zeros`的storage解释替换它。
3. 保留“r是逻辑值、不强制物化”、group factorization和内部reorder自由。这些正是避免把作者实现当contract的正确边界。
4. 增加C2入口比较，去掉“本阶段必须实现CPU原型”的执行性要求；本轮只报告。
5. 将F0/F1定义为已公开的feature controls；F1至少两个有效group且非均匀metadata有见证。对F0等价的故障不能被算作漏检。
6. 将setup/persistent expansion提升为首要freeze议题，而不是未来性能实验的附带项。它决定题目可声称测到的runtime feature。

## 14. 有限 nearest-neighbor 检查的结论

### 14.1 直接读到的对照边界

| 对照 | 确认的接口/计时内语义 | 对本设计的约束 |
| --- | --- | --- |
| SOL-020 | `X:BF16[B,S,8192]`；packed E2M1 W、每16元素E4M3 scale、global decode scale；`get_inputs`量化W，`run`动态量化X、重排A/W scales、`_scaled_mm`输出BF16后再乘global scales。固定revision有16 workloads，M=B×S为128至16384 | **动态quant＋低比特linear已有覆盖**。本题应解释整数重建结构与small-M/resource/control的增量，不把“多kernel flow”当新能力。[SOL-ref] |
| TritonBench `int4_matmul.py` | packed INT32 W与packed zeros，group_size默认128；kernel提取q/z，乘floating scale后cast到activation dtype，`tl.dot`累加；已有group-dependent reconstruction | “group metadata影响GEMM”本身不是新增。C1/C2要明确INT8可表示域、整数metadata与外层scale结构。[TB-int4] |
| KernelBenchX `linear_w4a16` | 浮点X/W输入，题面要求runtime W4 quantization；reference为`F.linear`，没有codes输出 | 不可宣称原始W入口无人覆盖；C4增量在明确producer及其外部表示，而非仅bit-width。[KBX] |
| KernelGenBench INT4 preprocess | packed INT4输入，baseline与candidate输出以`torch.equal`比较，并计preprocess时间 | exact representation/repack已有先例；C4若退化成固定layout转换，增量弱。[KGB] |
| TritonBench `fill_kv_cache` | `quant_policy`支持4/8，外供cache、block offsets与scale/zero输出buffer | mutation与INT4 cache写入已有覆盖；C5需保留smoothing/位置/历史消费的组合特征。[TB-kv] |

补充核对：SOL reference 的 global activation amax 与 block scale属于NVFP4格式路径；C2的row A8 scale并非同一规则。SOL的scale conversion有rows%128限制，现有workloads亦从M=128起；将M=1/8/32纳入H100 candidate是新增**显式workload regime**，不是新的量化方法。SOL workload的`.005/.02/99%`是该题记录，未被采用为本候选tolerance。

### 14.2 每题实际新增或显式控制什么

| 候选 | 相对SOL-020 | 相对最近INT4/表示对照 | 不能宣称 |
| --- | --- | --- | --- |
| C1 | 删去A producer；显式整数group scale/offset和INT8 reconstruction domain | 从floating-scale W4A16子域中明确出整数重建结构；可控metadata controls；setup-expansion政策 | 更完整的量化流程；首个group INT4任务 |
| C2 | 流程已有；新增A8 row quant与C1结构的联合合同、small-M候选与lifecycle度量 | 增加runtime A producer＋整数consumer的组合及清楚quantized oracle | 首个动态量化linear；只换FP4→INT4就有充分研究增量 |
| C3 | 多一条原始X行和修正依赖，SOL无整数zero-point分支 | 与普通affine反量化可由特定输入区分的原始sum近似 | 所有asymmetric quant方法都有该近似；它代表progressive group |
| C4 | W producer从输入生成移入被测边界，外露其表示 | protective二阶段规则与输出oracle；不是仅调用已有pack | 首个producer或exact representation task；完整QoQ质量复现 |
| C5 | 数值linear升级为具体attention/state接口，非同类替换 | 在已有KV4写入基础上控制smoothing/RoPE/current-token/history消费 | 首个量化KV mutation或首个生命周期任务 |

检查范围止于上述已在原调研中的近邻。额外在既有inventory及所读KernelGenBench vLLM13/TritonBench目录中有限查找`qserve/w4a8/progressive`命名，并抽查TritonBench另外两个相邻INT4文件的scale/dot路径，未发现需要替换主对照的直接命名匹配；该关键词检查不证明语义等价题不存在。没有重新统计量化题总量、追查所有benchmark最新分支或运行checker；“该项在所读接口中未见”不等于“全领域不存在”。

## 15. H100 环境观察与 representative workload 建议

### 15.1 本轮只读观察

2026-10-05，经授权查询的远端节点 `<COMPUTE_NODE>` 返回：

| 项目 | 观察值 |
| --- | --- |
| GPU | 8 × `NVIDIA H100 80GB HBM3` |
| 报告显存 / compute capability | 每卡81559 MiB；9.0 |
| Driver | 595.58.03 |
| PATH中nvcc | `/usr/local/cuda-12.8/bin/nvcc`，CUDA 12.8，V12.8.61 |
| base Python | `<USER_HOME>/miniconda3/bin/python`，3.13.12 |
| 已存在的候选环境 | `<HPC_WORKSPACE>/envs/kernel_bench`；Python 3.10.16 |
| 该环境包metadata | `torch 2.11.0+cu128`，`triton 3.6.0` |

查询命令只涉及`hostname`、`nvidia-smi --query-gpu`、`command -v`、`nvcc --version`、Python版本、环境目录/conda列表、`python -m pip show torch triton`。`pip show`不是安装。没有导入并执行QServe，没有启动CUDA kernel，没有测空闲GPU/性能、没有验证库API兼容性。部分不存在的备选目录/base package查询非零退出，不影响上表已返回的观察；不将其描述成环境可用性测试通过。

[P/I] QServe论文的实测主要在A100/L40S，H100收益需重新验证。H100具有INT8 Tensor Core能力；其TMA、shared memory、L2等与原平台不同，可改变最佳layout/pipeline。NVFP4 native Tensor Core路径是Blackwell代际的能力，不能假定SOL-020中的FP4 `_scaled_mm`可在H100原样作为性能baseline。因此nearest-neighbor主要比较合同与边界，而不是跨硬件raw latency。[P61][HW-h100][HW-hopper][HW-fp4]

### 15.2 候选 shapes；全部是 [D/O]，不是已冻结 workload

| 候选 / regime | 可选代表值 | 为什么值得保留 |
| --- | --- | --- |
| C1–C3，small-M / decode-like | M∈{1,8,32,64,128}；(N,K)∈{(4096,4096),(8192,8192),(28672,8192)} | 既看单请求也看batched decode；避免把decode等同于M=1。三个矩阵规模改变launch、cache、HBM与metadata成本的相对作用 |
| C1–C3，larger-M / prefill-like | M∈{512,2048,8192}，从上列选两组(N,K) | 增加weight复用和矩阵计算强度，检查producer/reconstruction是否成为供数瓶颈；无需把所有组合做满 |
| C1/C2 correctness边界 | 至少两个有效group；M=17/129等非整齐值；跨group最后/首元素；tail N/K按将来合法域选择 | 避免只检验友好tile、常量metadata。未决定支持K tail前不能拿不合法shape判错 |
| C4 producer | W[N,K]取(4096,4096)、(8192,8192)，另设小矩阵手工边界 | producer没有M。按每weight字节/元素吞吐和完整生成时间评价，不制造“decode producer”概念 |
| C5 decode | B∈{1,8,32}；(Hq,Hkv,D)可先选(32,8,128)，另MHA对照；历史T∈{128,1024,8192} | 分别改变并行度、GQA共享和cache读流量；同时保留两步append/read场景 |
| C5扩展prefill-like | query块长度∈{16,128}，明确历史/块内因果关系 | 仅作为后续设计轴；原decode的当前token规则不能不加说明地推广到整个块 |

[I] cache regime需要专门报告。H100文档给出50 MB L2；4096² packed W只有8 MiB，8192² packed W为32 MiB，可能大量受warm-cache复用影响；28672×8192 packed W约112 MiB，更能暴露容量之外的读流量。实际cache驻留还依赖其他buffer、并发和访问模式，不能由尺寸直接断言命中率。只重复同一小权重可能低估“压缩权重减少HBM traffic”的价值。[HW-hopper]

建议后续分别记录warm fixed-weight与公开定义的更大working-set场景，不偷偷flush cache改变baseline，也不先假定需要cold-cache。量化codes、group metadata、X内容分布应同时包含来源可生成表示与有针对性的合法合成见证；两者分开标注，synthetic表示不冒充真实checkpoint。所有具体分布与shape权重仍是 **[U] unspecified by source；[O] benchmark designer must decide**。

## 16. Freeze 前需要 review 的可观察性与后续小实验问题

这些是后续工作的建议，**本轮没有执行**。

| 要回答的问题 | 最小后续证据 | 什么结果会削弱该候选 |
| --- | --- | --- |
| C1/C2能否稳定区分group依赖与普通固定INT4？ | 同一shape/packing下的公开常量control与非均匀group variant；有针对性的错误见证和合法factorization正对照 | 只有换bit-width叙事；错group/漏zero在合法输入与容差下不可观察 |
| C2是否评价了A8函数而非近似FP linear？ | exact-quantized与绕过quantization的结果分离，以及合理GPU正对照误差范围 | 依赖很宽的tolerance让跳过量化也普遍通过 |
| 压缩runtime与展开策略的代价在哪里？ | 同contract的分阶段正确baseline、融合候选、合法setup expansion方案；setup/run/persistent/peak memory与R曲线 | 只比较最后GEMM，或完全隐藏权重展开成本 |
| C3是否值得成为独立feature？ | 原始sum与量化sum的可区分输入、误差大小、性能策略差异 | 差异总在约定tolerance内，或其近似语义对研究问题无实际价值 |
| C4的表示检查是否唯一而公正？ | 明确producer算法、独立decoder/consumer、边界/退化输入定义 | 不同合法producer无唯一oracle；以完整model quality替代kernel contract |
| C5是否真的验证未来状态？ | 当步O、更新后的state、未写slots、下一步history消费同时检查 | no-op append当步输出正确即可通过；只做producer/consumer自洽而无独立语义检查 |

控制变量的解释必须保守：F0/F1 latency之差包括feature本身的真实工作量，不等于agent能力差；应使用各自同contract、同setup和同资源政策下的baseline，报告相对效率和失败类型。论文kernel可以作为参考实现来源，但未经移植与正对照验证不能当H100性能上限。

## 17. 精确 provenance 定位

以下链接均定位本报告采用的版本。源码行号服务于review；引用文件中的其他模式不自动成为候选要求。

| ID | 定位与支持内容 |
| --- | --- |
| P | [QServe arXiv v3版本页][P]；作者、日期及版本历史 |
| P41 | [§4.1 Progressive Group Quantization][P41]：Eq.4–6、protective range、区别于scale double quantization |
| P42 | [§4.2 SmoothAttention][P42]：Eq.7–9、Q/K reciprocal scaling、RoPE pair constraint |
| P43 | [§4.3 General Optimizations][P43]：rotation、smoothing、activation-aware reorder、clipping |
| P51 / P52 / P53 | [§5.1 runtime][P51]、[§5.2 W4A8 GEMM][P52]、[§5.3 KV4 attention][P53] |
| P61 | [§6.1 setup][P61]：activation/KV粒度、g128、实验软件与平台背景 |
| O-linear | [W4A8 wrapper/exporter][O-linear]：17–139字段/调用；170–282 group quant/packing/scaled zeros；284–335 per-channel |
| O-group | [group GEMM][O-group]：132–147 INT8 MMA；277–329 unpack/RLP；614–627 epilogue；635–657入口/G=128 |
| O-channel | [per-channel epilogue][O-channel]：577–593原始activation sum修正 |
| O-quant / O-sum / O-round | [A8 quant][O-quant]：57–93；[quant＋sum][O-sum]：97–140；[round helper][O-round]：79–83 |
| O-convert | [checkpoint converter][O-convert]：78–114读取fake-quant参数再导出 |
| O-kvwrite | [RoPE / KV cache producer][O-kvwrite]：279–294 RoPE；319–375 token/head scale/zero；451–452 KV4 store |
| O-kvcodec | [KV codec][O-kvcodec]：2074–2081 asymmetric pack；2195–2215 half2 dequant |
| O-decode | [dense decoder template][O-decode]：1006–1026当前Q/K；1064–1100 V metadata；1240–1375 K quant/write/current dot；1941–1974 history V；2056–2165 current V；1737–1840 softmax |
| O-model | [model prefill/decode path][O-model]：282–325 prefill；326–359 decode及projection前A8 |
| D-config | [QoQ g128 config][D-config]：7–47两阶段/zero域/动态量化；77–86attention smoothing |
| D-utils | [QServe backend utils][D-utils]：97–144 group conversion，Pre/PostScale分支与unsigned byte域 |
| D-range / D-info | [protective range search][D-range]：162–238；[多阶段启用位置][D-info]：140–174 |
| D-smooth | [SmoothAttention calibration/folding][D-smooth]：319–322 RoPE pair；1090–1108 Q/K folding |
| SOL-ref | 本地[SOL-020 reference][SOL-ref]：29–75 quantize，115–176 scales，178–205scale layout，335–363 get_inputs，367–424 run；原始dataset revision见[SOL] |
| TB-int4 / TB-kv | [INT4 consumer][TB-int4]：93–111重建/点积，130–154入口，156–204 producer helper；[KV cache writer][TB-kv]：299–310接口、361起quant路径 |
| KBX / KGB | [W4A16 floating reference][KBX]：4–19；[INT4 preprocess exact检查][KGB]：23–64 |

[P]: https://arxiv.org/abs/2405.04532v3
[P41]: https://arxiv.org/html/2405.04532v3#S4.SS1
[P42]: https://arxiv.org/html/2405.04532v3#S4.SS2
[P43]: https://arxiv.org/html/2405.04532v3#S4.SS3
[P51]: https://arxiv.org/html/2405.04532v3#S5.SS1
[P52]: https://arxiv.org/html/2405.04532v3#S5.SS2
[P53]: https://arxiv.org/html/2405.04532v3#S5.SS3
[P61]: https://arxiv.org/html/2405.04532v3#S6.SS1
[OS]: https://github.com/mit-han-lab/omniserve/tree/02b2925aa6fa3b92b06316a1524b7f38922cd9c8
[DC]: https://github.com/mit-han-lab/deepcompressor/tree/69f3473f5e1c1504bae35cc50c7858ef900a9b17
[O-linear]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py#L17-L282
[O-group]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu#L277-L329
[O-channel]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_chn/gemm_cuda.cu#L577-L593
[O-quant]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_kernels.cu#L57-L93
[O-sum]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_kernels.cu#L97-L140
[O-round]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/utils.cuh#L79-L83
[O-convert]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/scripts/ckpt_converter/checkpoint_converter.py#L78-L114
[O-kvwrite]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_fine_grained/fine_grained_common/applyBiasRopeUpdateKVCache.h#L319-L375
[O-kvcodec]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/common/decoderMaskedMultiheadAttentionUtils.h#L2195-L2215
[O-decode]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_fine_grained/dense_attention/decoderMaskedMultiheadAttentionTemplate.hpp#L1006-L1100
[O-model]: https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/models/llama_w4a8_unpad.py#L282-L359
[D-config]: https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/llm/configs/qoq-g128.yaml#L7-L47
[D-utils]: https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/backend/qserve/utils.py#L97-L144
[D-range]: https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/data/range.py#L162-L238
[D-info]: https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/quantizer/impl/info.py#L140-L174
[D-smooth]: https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/calib/smooth.py#L1090-L1108
[SOL]: https://huggingface.co/datasets/nvidia/SOL-ExecBench/blob/63699402f003496acc3af4eb534a5304a8ac1ea9/data/Quant.parquet
[SOL-ref]: https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md
[TB-int4]: https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/int4_matmul.py#L93-L154
[TB-kv]: https://github.com/thunlp/TritonBench/blob/603e28a5050e8c268f6883a69709d477a272d49a/data/TritonBench_G_v1/kv_cache_filling.py#L299-L310
[KBX]: https://github.com/BonnieW05/KernelBenchX/blob/fd4192293bf9a8c645327a9d46aa1e807f1f9cf2/data/kernelbenchx/Quantization/linear_w4a16.py#L4-L19
[KGB]: https://github.com/flagos-ai/KernelGenBench/blob/e3cad63b93af155ddaad05795fa39289f89284eb/src/kernelgenbench/accuracy/vllm13/test_marlin_int4_fp8_preprocess.py#L23-L64
[Prior]: https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md
[HW-hopper]: https://docs.nvidia.com/cuda/archive/12.8.1/hopper-tuning-guide/index.html
[HW-h100]: https://www.nvidia.com/en-gb/data-center/h100/
[HW-fp4]: https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.13/user-guide/examples/fp8_primer.html

## 18. 建议提交人工 review 的首个 pilot

**首选 C2，C1 作为同一题族的隔离对照；若只选一个独立任务，则选 C2。**

理由按用户优先级排序：

1. **可解释增量。** SOL-020已覆盖宏观流程，但C2可以明确控制integer group reconstruction、INT8合法域、group controls、small-M与setup/storage代价。这是可写成具体条款、也可能被实验否定的增量。C1帮助分辨问题出在A8 producer还是weight consumer，不额外宣称一项新方法。
2. **正确性易于界定。** 固定Q8/S8规则、一个明确的zero domain和合法输入域后，整数重建与dot的数学语义清楚；最终Y可用tolerance验证。stateless接口避免首pilot同时处理cache生命周期。无需要求导出内部A/r，也不排斥合法factorization。
3. **保留优化空间。** 多launch、private layout、setup reorder、分阶段baseline、fused reconstruction、按M调度均可并存。H100上可研究其实际性能空间，且不用依赖native FP4 Tensor Core。

**首pilot最关键的review项不是tile或容差数值，而是允许什么权重准备，以及由什么证据评价其成本。** 建议人工先选R-compressed或R-lifecycle，并决定paper-pre-zero还是post-scale offset；否则即使实现正确，也可能无法支持“agent解决了低比特runtime reconstruction”的研究表述。简单canonical external ABI＋setup私有转换是合理起点，尚未冻结。

C3有清楚的来源数值依赖，但偏向per-channel近似策略；C4会把主要精力转向producer规则选择；C5的系统语义最丰富，但需要同时处理SmoothAttention、RoPE、KVcodec和状态检查，宜作为后续candidate。**本报告止于上述建议；等待人工review与contract freeze，不进入实现或实验。**
