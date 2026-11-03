# C1/C2 Semantic Contract v0.1 — 人工 review 草案

> **试点状态（2026-11-03，用户决定）**：S1–S5、2-ULP 验收和 §6 的 ABI 在试点阶段暂定采用，尚未永久冻结。R1–R11 按当前 harness 实现暂定：允许完整展开权重并记录额外显存；编译和 autotune 计入 prepare；稳态 run 使用当前流 GPU events，预热后每次清 L2，输入搬运、输出分配和检查不计入，性能 shape 为 M∈{1,64}、N=K=4096；允许 GPU 库算子，禁止 run 中 CPU 数值计算；主指标为 SOL 比例，采用 T04 参考 agent 协议及 T04b/T04c 修正。以后可以调整，调整时升版本并在 DECISIONS 记录。下文草案标记保留历史状态，不否定上述试点暂定采用；本说明不改变任何公式或合法输入范围。

日期：2026-10-14。状态：**DRAFT / NOT FROZEN**。

本文把已批准的 C1/C2 设计写成可供后续 reference/evaluator 实现使用的语义草案。**A8 的最终版本仍待人工确认，canonical ABI 也只是本轮提案；因此本文目前不能被当作已经冻结的 correctness authority。** 人工批准并更新状态后，应以本文件中的语义为唯一 authority，不从 QServe kernel、旧 brief 或某个 reference 的偶然行为补充规则。

本文只给出一套完整的推荐草案，不并列多个可由实现者自行选择的 quantizer。所有新增选择均有待批准标记；未决 runtime policy 不构成候选实现的隐藏限制。

| 状态标记 | 含义 |
|---|---|
| **[APPROVED]** | 本轮用户明确批准的设计，本文负责准确转写 |
| **[PROPOSED S1–S5]** | 为消除语义空缺提出的唯一推荐版本，必须人工批准后才能冻结 |
| **[OPEN R1–R11]** | 本轮不冻结的 runtime/protocol 决策，集中列在 §11 |
| **[PROVENANCE]** | 解释 feature 来源，不对实现施加额外 correctness 条件 |

S1 为 A8 quantizer；S2 为 canonical ABI、维度/尾部及读写边界；S3 为 weight 数值域；S4 为 C1 外供 A8 的合法域；S5 为输出数值目标。凡属本 benchmark 的自定义规则，来源状态均为 **unspecified by source；benchmark designer must decide**。这不表示 QServe 没有自己的实现规则，而是它没有规定本 benchmark 的这些选择。

## 1. Scope / non-goals

**[APPROVED] C2 是 primary task，C1 是 control / decomposition task，二者均为 stateless。**

- C1 输入已经包含 A8 representation 与固定 W4 representation，计算 group-dependent integer weight reconstruction 所定义的 linear。
- C2 输入当前浮点 activation `X` 与同一固定 W4 representation，在当前调用的计算流中包含 per-row symmetric A8 quantization，然后计算与 C1 相同的 linear。
- 一个 candidate 可以是包含多个 GPU kernel 的 computation flow；不要求一个 task 对应一次 GPU launch。
- QServe/QoQ 是 feature provenance。candidate 可以采用完全不同的内部实现，correctness 由冻结后的 benchmark contract 决定。

**[PROPOSED S2] 最小算子范围**为无 bias、无 residual、无非线性激活的二维 linear：activation 的逻辑 shape 为 `[M,K]`，weight 为 `[N,K]`，输出为 `[M,N]`。`m` 表示一行，可对应一个 token；本 contract 不增加 batch/sequence 维度的解释。

不要求执行 weight quantization producer、校准、GPTQ、protective first-stage quantization、SmoothAttention、KV cache、attention 或完整模型推理。不要求 W4 representation 来自某个真实 checkpoint；合法性由 §5 的条件决定。

本文件不实现 reference、evaluator、CPU/GPU kernel，不规定性能排名、实验结果或 agent 行为协议。

## 2. Provenance vs benchmark-defined decisions

### 2.1 固定来源

沿用已完成的 [QServe feature archaeology](../docs/research/qserve_feature_to_contract_audit.md)，本轮不重新做论文/benchmark survey。

| 来源 | 固定版本与使用范围 |
|---|---|
| QServe paper | [arXiv:2405.04532v3](https://arxiv.org/abs/2405.04532v3)，2025-05-01；主要依据 §4.1 progressive group quantization、§5.1–5.2 runtime 与 GEMM、§6.1 quantization granularity |
| 官方 runtime | [mit-han-lab/omniserve，commit `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`](https://github.com/mit-han-lab/omniserve/tree/02b2925aa6fa3b92b06316a1524b7f38922cd9c8)，2025-02-21；用于解释 reconstruction、activation quantization 和原实现边界 |
| 算法/exporter 补充来源 | [mit-han-lab/deepcompressor，commit `69f3473f5e1c1504bae35cc50c7858ef900a9b17`](https://github.com/mit-han-lab/deepcompressor/tree/69f3473f5e1c1504bae35cc50c7858ef900a9b17)，2025-03-27；仅保留来源差异记录，不用其 PostScale offset 替换本轮已批准的 pre-zero 语义 |

### 2.2 来源与 authority 的分工

| 内容 | 来源/状态 | 对本 contract 的意义 |
|---|---|---|
| UINT4 code、group integer scale/zero、channel outer scale 的分层 weight 表示 | [PROVENANCE] paper §4.1；[APPROVED] 采用下文 pre-zero 公式 | 保留 group-dependent integer reconstruction feature |
| group 沿 K，首 pilot `G=128` | [APPROVED] | `g(k)=floor(k/128)`，不得由 physical layout 改写 |
| per-token/per-row symmetric A8 结构 | [PROVENANCE] QServe 的 activation quantization；[APPROVED] C2 包含此结构 | exact quantizer arithmetic 另由 S1 定义 |
| scale rounding、除法阶段、clamp、zero-row 行为 | [PROPOSED S1] benchmark-defined abstraction | 不声称逐指令复现 QServe runtime |
| canonical bytes、dtype、alignment、tail | [PROPOSED S2] benchmark-defined ABI | 只约束外部表示，不约束私有布局 |
| `b` 的具体数值域、outer scale 合法值 | [PROPOSED S3] | 不从原 kernel 的 byte trick 推断额外限制 |
| C1 representation 合法域、输出目标 | [PROPOSED S4/S5] | 供 future reference/evaluator 使用 |
| scaled-zero byte、compute-aware reorder、tile、warp mapping、RLP、`__vadd4`、MMA shape | [PROVENANCE] original implementation choices | 均不是 correctness 条件 |

paper-derived pre-zero 路径为 `r=b(q-z)`。[paper §4.1](https://arxiv.org/html/2405.04532v3#S4.SS1) 与 [runtime wrapper/exporter](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py#L170-L282) 分别提供逻辑来源和原 physical representation 的证据；本 ABI 不接受把外部 `z` 解释为已经乘过 `b` 的 offset。

QServe standalone activation kernel 以当前行的 FP32 amax 计算 code 路径的 `127/amax`，另将 `amax/127` 存为 FP16 decode scale。本文 S1 则提议先得到 FP32 scale，再用该 scale 定义量化商；两者数值细节不同。该差异是明确的 benchmark abstraction。[固定源码](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_kernels.cu#L57-L93)

## 3. C1 mathematical semantics

### 3.1 索引与 weight reconstruction

所有索引从 0 开始。令 `0≤m<M`、`0≤n<N`、`0≤k<K`，并令：

$$
G=128,\qquad H=K/G,\qquad g(k)=\left\lfloor k/G\right\rfloor.
$$

`K` 必须为 128 的正整数倍是 **[PROPOSED S2]** 的首版 tail policy；`G=128` 与 K 方向分组已批准。

**[APPROVED]** 对外部 logical codes 与 metadata：

$$
r_{n,k}=b_{n,g(k)}\bigl(q_{n,k}-z_{n,g(k)}\bigr),
\qquad
\widehat W_{n,k}=s^W_n r_{n,k}.
$$

`q-z` 是数学整数减法；乘法也是数学整数乘法。**不存在 UINT4 减法 wrap、byte 乘法 wrap 或 reconstruction saturation。** 每个实际出现的 `r[n,k]` 都必须满足 `−128≤r[n,k]≤127`。

该限制不要求同组所有可能的 16 个 codes 都能安全重建，也不要求中间乘积 `b*q` 属于 signed INT8。例如 `b=16,q=15,z=8` 时，`b*q=240`，而 `r=112`，符合已批准的 reconstruction 范围。

### 3.2 Activation representation 与 linear

C1 的 `A[m,k]` 是整数 code，`sA[m]` 是该行的浮点 decode scale。共同的 A8 解码定义为：

$$
\widehat X_{m,k}=s^A_m A_{m,k}.
$$

定义数学整数点积与实数输出目标：

$$
D_{m,n}=\sum_{k=0}^{K-1} A_{m,k}\,r_{n,k},
$$

$$
T_{m,n}=s^A_m s^W_n D_{m,n}
=\sum_{k=0}^{K-1}\widehat X_{m,k}\widehat W_{n,k}.
$$

`sA` 只沿 m 广播，`sW` 只沿 n 广播，`b/z` 按 n 与 K-group 取值。C1 不重新求 `A` 的 amax，不重新归一化 code，不根据 `A` 改写外供 `sA`。

**[PROPOSED S5]** `D` 在语义上是精确整数求和，不指定物理 accumulator dtype 或 reduction order。`T` 中把有限浮点输入 scale 解释为它们精确表示的实数；输出的唯一数值目标为：

$$
Y^\star_{m,n}=\operatorname{RN}_{32}(T_{m,n}).
$$

这里 `RN32` 表示 round-to-nearest, ties-to-even 到 IEEE binary32。以上为 mathematical oracle，**不是要求 candidate 逐步 materialize `D` 或采用一次特定 FP32 epilogue**。最终 `Y` 与 `Y*` 的容差规则尚未冻结，见 §7、§11。

## 4. C2 mathematical semantics

### 4.1 Benchmark-clean A8 quantizer 提案

本节全部 exact arithmetic 为 **[PROPOSED S1]**。`X` 的 FP16 外部 dtype 为 **[PROPOSED S2]**。用户批准了 per-row symmetric 结构，但尚未批准本节的具体数值选择。

为避免“round”含义不明，本文分别定义：

- `RN32(t)`：把精确实数 `t` 正确舍入为 IEEE binary32，nearest、ties-to-even，保留 subnormal 语义。
- `RNE_Z(t)`：把有限实数 `t` 舍入至最近的数学整数，恰在半整数时选偶数。例如 `RNE_Z(0.5)=0`、`RNE_Z(1.5)=2`、`RNE_Z(−1.5)=−2`。

把 FP16 输入精确提升为 FP32 值 `x[m,k]`，不先做其他 rescale。逐行定义：

$$
a_m=\max_{0\leq k<K}|x_{m,k}|.
$$

**非零行 `a_m>0`：**

$$
s^A_m=\operatorname{RN}_{32}(a_m/127),
$$

$$
u_{m,k}=\operatorname{RN}_{32}\!\left(x_{m,k}/s^A_m\right),
$$

$$
A_{m,k}=\min\!\left(127,\max\!\left(-127,\operatorname{RNE}_{\mathbb Z}(u_{m,k})\right)\right).
$$

**全零行 `a_m=0`：**

$$
s^A_m=1.0_{\mathrm{FP32}},\qquad A_{m,k}=0\quad\forall k.
$$

该方案的精确定义包括：

| 项目 | 推荐规则，均待批准 |
|---|---|
| granularity | 每行一个 symmetric scale，无 activation zero point |
| scale 公式 | 非零行 `RN32(amax/127)`；不引入 epsilon、校准 scale 或 clip percentile |
| code rounding | 先将 `x/sA` 正确舍入到 FP32，再作 nearest-even 整数舍入 |
| clamp domain | `[-127,127]`；虽然 storage 是 signed INT8，`−128` 不是合法 activation code |
| zero row | scale 精确为 FP32 `1.0`，全部 codes 为 0；`+0`/`−0` 输入均按零处理 |
| scale dtype | benchmark scale 为 FP32，C1 外供与 C2 逻辑生成使用同一 dtype |
| 非 finite 输入 | NaN、±Inf 不在合法域 |
| subnormal | 有限 FP16 subnormal 输入保留其值；数学 quantizer 不隐式 flush-to-zero |

明确规定 FP32 商这一舍入点，是为了区分 `RNE_Z(RN32(x/sA))` 与直接对精确实数商作整数舍入。两者在边界附近可能不同，不能由 reference 实现者任选。candidate 可使用 reciprocal、融合或其他算法，但目标函数仍是本节定义的函数。

选择 FP16 `X`、FP32 `sA` 的理由之一是：非零 FP16 最小绝对值为 `2^−24`，除以 127 后仍远大于 FP32 最小 normal，因此本方案不会把非零行的 scale 舍入成零。这个 dtype 组合是提案，不能自动扩展成任意 FP32/BF16 输入方案。

### 4.2 与 C1 完全相同的消费语义

记上述确定性 quantizer 为 `Q(X)=(A(X),sA(X))`，则 C2 的数学定义为：

$$
\operatorname{C2}(X,W_{\mathrm{repr}})
=\operatorname{C1}\bigl(A(X),s^A(X),W_{\mathrm{repr}}\bigr).
$$

weight reconstruction、整数点积、outer scales 与 `Y*` 全部沿用 §3。C2 不额外增加原始 `X` 的行和修正，不以直接浮点 `X W_hat^T` 替代本定义。

**[APPROVED]** 当前 `X` 决定的 quantization 工作属于当前调用；不得提前放入 fixed-weight prepare。融合 quantization、重建与乘法是允许的。若某个代数变换无需显式生成 `A/sA`，只要仍实现相同函数，也符合 contract。

## 5. Legal input domain

本节将已批准的整数重建约束与待批准的具体数值域分开。合法输入必须同时满足 shape/ABI 与数值条件。

| 对象 | 合法条件 | 状态 |
|---|---|---|
| 维度 | `M,N,K` 为正整数，`K mod 128=0`；`H=K/128`；不额外要求 M/N 为 tile 的整数倍 | [PROPOSED S2]；不等于冻结 workload 集合 |
| `q[n,k]` | 整数 `[0,15]`，由 qW 的 nibble 解码 | logical UINT4 [APPROVED]；packing [PROPOSED S2] |
| `z[n,h]` | 整数 `[0,15]`，uint8 容器高四位必须为零 | logical UINT4 [APPROVED]；容器 [PROPOSED S2] |
| `b[n,h]` | 正整数 `[1,255]`，uint8 容器；0 和负数不接受 | “integer” [APPROVED]；正值与具体范围 [PROPOSED S3] |
| 实际 `r[n,k]` | 对每一个实际 code，精确计算后属于 `[-128,127]` | [APPROVED] |
| `sW[n]` | 有限、严格大于 0 的 FP32；允许正 subnormal | [PROPOSED S2/S3] |
| C1 `A[m,k]` | signed INT8 storage，逻辑值 `[-127,127]` | [PROPOSED S4]，与 S1 code domain 相同 |
| C1 `sA[m]` | 有限、严格大于 0 的 FP32；全零 code 行也接受任意这样的 scale | [PROPOSED S4] |
| C2 `X[m,k]` | 任意有限 FP16 值，包含 ±0 和 subnormal | [PROPOSED S1/S2] |
| 输出可表示性 | 每个精确 `T[m,n]` 满足 `abs(T[m,n])≤F32_MAX`，其中 `F32_MAX=(2−2^−23)2^127` | [PROPOSED S5]，避免合法域要求 Inf 输出 |

补充边界：

1. `b` 的上述提案并不要求整组全部 16 种假想 codes 都安全。例如 `b=128,z=1` 时，实际 code 可取 0 或 1，分别重建成 `−128` 或 0；同组实际出现 2 则非法。只检查当前 representation 的实际元素。
2. `r` 不再限制为 `[-119,119]`。该数值属于 QServe producer 的第一阶段 protective range 来源，不是本次 consumer contract 的最终 `r` 范围。[paper §4.1](https://arxiv.org/html/2405.04532v3#S4.SS1)
3. 即使某位置的 activation 恒为 0，该位置的 weight representation 仍须合法；不能用乘零掩盖非法 `r`。所有 weight groups 都遵守同一规则。
4. 任意正整数 K 的点积是数学整数和，不默认按 INT32 wrap。INT32 是否足够应由 candidate 对实际支持范围证明；如采用粗界，`|D|≤16256K`。尾部策略没有顺带冻结 K 上限或一组 benchmark shapes。
5. `[PROPOSED S4]` C1 是 representation consumer，接受上述任意合法 `(A,sA)`，不要求存在某个 FP16 `X` 恰好经 S1 生成它。特别是不要求非零行中一定有 `|A|=127`。这是明确提出的 C1 域扩展，待人工批准；不会改变解码语义。C2 的 image 是该合法域的子集。
6. 全零 C1 code 行在任意合法正 scale 下都解码为零；C2 的 producer 固定输出 scale=1。共同的是同一 code domain、scale dtype 和 `X_hat=sA*A` 语义，不把 C2 producer 的 canonical 选择误当作所有 C1 外供表示的生成历史。

## 6. Canonical external ABI proposal

本节整体为 **[PROPOSED S2]，benchmark-defined ABI**。张量是 GPU-resident、C-contiguous、无隐含 padding 的 dense tensor。这里只定义外部 logical tensor 与存储含义，不冻结 Python/C++ 函数签名、allocator、stream 或 launch interface。

### 6.1 最小输入与输出

| Tensor | 所属 | Logical / storage shape | Dtype | 含义 |
|---|---|---|---|---|
| `qW` | 固定 W，C1/C2 共用 | `[N,K/2]` | `uint8` | 每 byte 沿 K 连续打包两个 UINT4 codes |
| `b` | 固定 W，C1/C2 共用 | `[N,H]` | `uint8` | 未缩放的正整数 group scale |
| `z` | 固定 W，C1/C2 共用 | `[N,H]` | `uint8` | 每元素一个 logical UINT4 zero，不再打包 |
| `sW` | 固定 W，C1/C2 共用 | `[N]` | IEEE `float32` | per-output-channel outer scale |
| `A` | C1 每调用输入 | `[M,K]` | `int8` | 已量化的 activation codes |
| `sA` | C1 每调用输入 | `[M]` | IEEE `float32` | 与 A 配对的 per-row decode scale |
| `X` | C2 每调用输入 | `[M,K]` | IEEE `float16` | 当前未量化 activation |
| `Y` | C1/C2 唯一数值输出 | `[M,N]` | IEEE `float32` | 对应 §3/§4 的结果 |

`H=K/128` 由维度推导。`G` 固定为 128，不提供另一个运行时可变 group-size 参数。`q` 的 logical shape 为 `[N,K]`，但不额外作为外部 tensor 提供。

推荐 FP32 `sW/Y` 用于给首版 oracle 明确的输出数值域；它们不继承原 QServe runtime 的 FP16 dtype。这个选择与 FP16 `X` 一样，均待人工 review。

### 6.2 Nibble ordering 与 stride

对 `0≤j<K/2`：

$$
q_{n,2j}=\operatorname{low4}(qW_{n,j}),\qquad
q_{n,2j+1}=\operatorname{high4}(qW_{n,j}).
$$

等价地，一个 byte 的数值为：

$$
qW_{n,j}=q_{n,2j}+16q_{n,2j+1}.
$$

例如 logical codes `[8,9]` 存为 byte `0x98`。此规则按 byte 定义，不依赖 candidate 把多个 bytes 载入何种 machine word。

所有二维 tensor 的元素 stride 为 `[第二维长度,1]`；一维 scale stride 为 1。`b/z` 的第二维按 K-group 递增。qW 每行独立打包，不跨 n 拼接 nibble。`z` 存的是未缩放的 zero，不能把 byte `b*z` 或其负数作为等价外部输入。

### 6.3 Alignment、tails 与读写

- 只保证 dtype 的自然 alignment：byte tensor 为 1 byte，FP16 为 2 bytes，FP32 为 4 bytes。没有 16/32/128-byte 额外 alignment 保证；候选实现不能把这些隐含为合法输入条件。
- 第一版推荐 `K` 整除 128，因此没有 partial K-group、odd nibble 或 K padding semantics。`M/N` 允许任意正整数；candidate 的 tile tails 由实现自行处理。
- 输入 buffer 只保证容纳表中实际元素，不保证 tensor 末尾可额外读取 padding。私有 padding 可由 candidate 自行生成。
- 推荐所有外部输入只读，`Y` 与输入、workspace 不重叠；不同输入 tensor 之间也不重叠。输出初值任意，结果不得依赖原先 Y 的内容。
- 固定 W 包含 `qW,b,z,sW` 的全部值与 shape。prepare 后若任一发生变化，旧的 prepared representation 不能再代表该 W，必须重新准备。

fixed-W canonical storage 的字节数为 `NK/2 + 2NH + 4N`。这只是 ABI 大小，不是 memory cap，也不包括 candidate 自己的 prepared copies、expanded weights 或 workspace。

### 6.4 Prepare 后的内部 representation

**[APPROVED]** candidate 可在 prepare 中把 canonical W 转为任意私有 layout，并通过私有 handle 供 run 使用。run 不必每次重新读取 canonical bytes；canonical ABI 是逻辑输入和来源边界，不是必须采用的内部执行格式。

prepared W 可供多次 C1/C2 调用复用。stateless 表示输出不依赖先前调用的 activation/history，不禁止只读的 prepared weight、临时 workspace 或不影响语义的内部缓存。C1 的 `A/sA` 与 C2 的 `X` 都是每调用输入，不能缓存上次值来替代本次计算。

## 7. Observable correctness requirements

### 7.1 必须可观察的结果

冻结后，evaluator 以 canonical inputs 经本文函数得到的 `Y*` 为比较目标，观察 `Y` 的 shape、dtype、数值和输入不被修改的约束。合法输入的输出应为有限 FP32 值；数学 underflow 按 RN32 处理，正负零不作 bitwise 区分。后两项为 **[PROPOSED S5]**。

最终 floating acceptance 采用 tolerance，但 **atol、rtol、比较公式、误差聚合及 pass/fail 边界均未冻结**。本文不指定默认数值，也不将“FP32 output”解释为已经决定逐 bit 比较。S5 定义了唯一目标值，尚未定义完整的数值 acceptance predicate。

正确性目标是 quantized linear。不能拿原始 `X W_hat^T` 的 model-level 误差来替代 C2 oracle，也不能只用真实模型精度作为本 task 的 pass 条件。

### 7.2 内部量不是强制输出

`q` 解包结果、`r`、C2 的 `A/sA`、`D` 都是逻辑定义，不是必须返回、materialize 或写入 GPU memory 的输出。本任务不要求 representation output、跨调用 state output 或 input mutation。

reference/evaluator 可以在自己的独立计算中确定这些量；candidate 不需要暴露相同中间 buffer。因最终输出可能发生抵消，**一次 Y 匹配不能证明每个内部 code 都曾被逐元素构造**，因此不把不可观察的具体执行路径写成 correctness 条件。

若以后扩展出外部 representation/state 输出任务，再为这些外部 codes/metadata 定义 exact 检查；不能借本轮 ABI 要求 candidate 暴露私有表示。

### 7.3 后续 evaluator 应覆盖的语义见证

下列是覆盖要求的设计说明，不是本轮创建的 tests 或冻结 workload：

- 同一 n 的不同 K-groups 使用不同 `b/z`，并让对应 `A` 非零，确保 group-dependent metadata 真正影响输出。
- 非零 `z`、非单位 `b`、不同 n 的 `sW`、不同 m 的 `sA`，避免广播错误被常量输入掩盖。
- 实际 `r` 的有符号边界、`b*q>127` 但 `r` 合法的输入，避免把中间 byte 域误写成语义域。
- C2 的零行、正负值、nearest-even tie、量化后明显不同于原始 X 的值，以及量化敏感的后续 weight。
- 成对的 C1/C2 输入，使用同一 `Q(X)` 和同一 W 验证 §10 的关系。
- 相同 W 下连续使用不同 activation；输出必须分别由本次输入决定。

§12 给出其中可手算的见证。未来 tolerance 必须足以区分这些有意构造的错误；在 tolerance 冻结前，不声称它们已构成可执行的拒绝规则。

## 8. Explicit implementation freedom

以下自由度均已获 **[APPROVED]**，满足最终 observable contract 即可：

| 允许事项 | 语义边界 |
|---|---|
| multiple GPU kernels、workspace | 一个 entrypoint 可以封装多个 kernel；数量不是 correctness 条件 |
| private layout、repacking、reorder | 可在 prepare 转换固定 W；改变的只是内部存储，不改变 logical index 的含义 |
| fusion 或 split | quantization、reconstruction、dot、epilogue 可融合或拆分 |
| algebraic factorization | 保持同一 mathematical target，不要求逐元素执行原公式 |
| 不 materialize 完整 `r` | 可按 tile 解包、按 group 算 correction，或用其他等价形式 |
| 不 materialize 完整 `A/sA/D` | 只要 C2 最终实现 `C1(Q(X),W)` |
| integer/floating 实现 | 不指定 tensor-core 指令、accumulator 硬件类型或 reduction tree；最终满足冻结的误差契约 |
| fixed-weight preprocessing | W-only unpack、预计算 metadata、重排、私有转换可进入 prepare；资源与成本按后续 protocol 记录 |

例如 C1 的整数项可等价写成：

$$
D_{m,n}=\sum_{h=0}^{H-1} b_{n,h}
\left[
\sum_{k=128h}^{128h+127} A_{m,k}q_{n,k}
-z_{n,h}\sum_{k=128h}^{128h+127} A_{m,k}
\right].
$$

该变换不要求 materialize `r`。group correction 使用 **本次 A codes 的 group sum**；用原始浮点 `X` 的行和替换它通常会改变函数。因 `b/z` 可逐 group 不同，不能无条件把它们变成一个 per-channel 常数。

原 QServe 的 tile、warp mapping、register-level parallelism、`__vadd4`、lane encoding、MMA shape、scaled-zero byte、compute-aware reorder 均不作为 correctness 条件。某实现若采用 byte 运算，必须自行确保其整体结果等价；contract 不继承 byte wrap 语义。[原重建实现仅作 provenance](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu#L277-L329)

**persistent full-weight expansion 的限制尚未决定。** 数学上，固定 W 可以在 setup 展开为 INT8 `r` 或浮点 `W_hat`；这可能改变 reconstruction 成本发生的位置，但并不自动改变输出函数。本文既不以 correctness 名义禁止它，也不预先批准某种最终资源政策。仅观察 Y 无法判断是否每次 run 都在线重建；后续须以 R-lifecycle 和必要的资源政策限定性能结论。

若展开到某个浮点 dtype 引入额外舍入，其输出仍须满足 S5 目标和最终 tolerance。允许 fixed-weight preprocessing 不等于自动认可任意有损精度转换。

## 9. Invalid / undefined inputs

**[PROPOSED S1–S5]** 不满足 §5/§6 的输入在 contract 域外，包括：

- shape/dtype/stride 不符、M/N/K 非正、K 不整除 128、需要但不存在的 buffer 元素；
- 非法 z 高位、`b=0`、非有限或非正 scale、C1 中 code `−128`；
- 任一实际 `r` 超出 `[-128,127]`，即使对应 activation 为零；
- C2 中 NaN/Inf、非法别名或输入输出重叠；
- exact `T` 超出 §5 定义的有限输出域；
- W 已更改却继续将旧 prepared representation 解释为新 W。

这里的 undefined 表示 benchmark 不为这些输入定义一个数值结果，也不要求 candidate 提供特定 error code 或验证 kernel；不表示可以把非法输入 silently clamp、wrap 或修补后当成合法实例。输入合法性由 future harness/fixture 确保，具体检查成本归属不在本轮冻结。

以下则不是非法输入：全零 activation、全零 reconstructed weight、合法的负 `r`、`b*q>127`、M/N 不整除某个实现 tile。单组、常量 metadata 可以作 control，但仅有这些实例不足以代表 group-dependent feature 的评价覆盖。

## 10. C1/C2 relationship

**[APPROVED]** C2 是 primary task；C1 用于单独观察相同 weight representation 的消费路径。二者共用 W reconstruction 和 linear 定义。

在 S1–S5 草案获批的前提下，对每一个合法 C2 输入，把 `Q(X)` 的 codes 与 FP32 scale **原样**作为 C1 的 `A/sA`：

$$
Y^\star_{\mathrm{C2}}(X,W)=Y^\star_{\mathrm{C1}}(A(X),s^A(X),W).
$$

这里“原样”包括相同的 scale rounding、code rounding、`[-127,127]` code domain，以及 C2 zero-row scale=1。不能给 C1 使用 FP16-rounded `sA`，却给 C2 使用 FP32 `sA`，再称为同一语义的 control。

C1 不得把输入 A 当成未量化 X 再量化一次。C2 不得按原始 X 做 linear 后仅凭模型误差接近而通过。对任意 C1 合法 pair，解码都是 `X_hat=sA*A`；是否限制 C1 到 `Q` 的 image 是 **S4 待批准问题**，当前唯一推荐为 §5 的较宽 consumer 域。

两个 candidate 都通过同一 oracle 的 tolerance，不意味着二者返回的 Y 必须 bitwise 相同；若以后增加直接互比检查，需与单独误差预算相容，不能无依据地套用同一阈值。

C1 是语义 decomposition，不强迫 C2 内部调用 C1 的实现。`latency(C2)−latency(C1)` 也不能未经额外实验条件就解释成 activation quantization 的独立耗时，因为两者可采用不同 fusion、layout 和计算路径。

## 11. Open Runtime/Protocol Decisions

以下全部保持 **OPEN**。本文不填写默认值，也不从 H100 硬件或原 QServe kernel 推导 policy。

| ID | 未冻结项目 | 目前记录的边界 |
|---|---|---|
| R1 | persistent weight expansion 是否限制 | full INT8/FP16/FP32 expansion 的准入及资源归类待决定；Y 正确不能证明未展开 |
| R2 | memory cap | 尚无硬上限；persistent bytes、peak workspace 需记录，具体核算定义待定 |
| R3 | setup amortization R | R 的取值、复用情境、聚合方式待实验后决定 |
| R4 | formal timing protocol | 同步、重复次数、统计量、传输/分配/合法性检查的计时归属均未冻结 |
| R5 | workload M/N/K 集合 | 不在本文件列正式 shape 集合；G=128 与提议的 K-tail 合法域不等于 workload selection |
| R6 | warm/cold cache | 预热与 cache 状态未决定 |
| R7 | allowed libraries | 不预先禁止或许可某个具体库作为最终参赛 policy |
| R8 | graph capture / autotuning | 是否允许、准备成本及复用范围待决定；不能借此把未来 input values 的工作放入 setup |
| R9 | final atol/rtol | 数值、比较公式、误差聚合、特殊零值处理的 acceptance 阈值未冻结；不采用隐含框架默认值 |
| R10 | performance baseline / score | baseline、排名/score、跨 shape 聚合尚未决定 |
| R11 | agent protocol | 提交接口的运行协议、交互/修改预算、工具限制等不在本轮定义 |

已批准的 exploration 原则：fixed-W setup 允许；未来每调用的 X-dependent 工作不得进入 setup。相同原则适用于 C1 的当前 `A/sA`。prepare 可以依赖固定 W 与后续 protocol 允许的静态描述信息，不得依赖未来调用的 activation 值。

后续 H100 exploration 首先采用 **R-lifecycle** 思路，记录 `setup time`、`persistent bytes`、`peak workspace`、`run latency` 和 amortized cost，暂不设死 persistent memory cap。若同一 prepared W 复用 R 次，一种记账表达是：

$$
\text{amortized cost}(R)=
\frac{T_{\mathrm{setup}}+\sum_{i=1}^{R}T_{\mathrm{run},i}}{R}.
$$

这只是成本关系说明，**不是正式 timing protocol 或 score**；R、各项计时边界及报告方法仍为 OPEN。setup 可以优化、不能在结论中无成本消失。

## 12. Minimal hand-worked numerical examples

以下均为手算，未执行任何 reference/kernel。使用实际 `G=128`，通过省略全零贡献来保持例子很小；没有把 G 改为 2。除明确列出的 activation 外，其余位置为 0；除明确列出的 weight code 外，其余 `q[n,k]=z[n,g(k)]`，因此相应 `r=0`。所有例子取 `M=N=1`，省略 m/n 下标。

这些例子采用 S1–S5 提案的 dtype/数值域，待对应语义批准。所列错误输出是特定错误变换的见证，不声称单个例子覆盖所有 indexing bug。

### 12.1 Wrong group index：k=127→128 时必须切换 metadata

C1，`K=256`，`sA=sW=1`。

| k | 正确 g(k) | q[k] | z[g] | b[g] | A[k] | r[k] | A[k]·r[k] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 2 | 1 | 1 | 1 | `1·(2−1)=1` | 1 |
| 128 | 1 | 4 | 3 | 2 | 1 | `2·(4−3)=2` | 2 |

正确 `D=1+2=3`，`Y*=3`。若在 `k=128` 错用 group 0 的 `b=1,z=1`，该项变成 `1·(4−1)=3`，错误 `Y=1+3=4`。

对应 packed bytes：group 0 第一个 byte 为 `0x12`，其余为 `0x11`；group 1 第一个 byte 为 `0x34`，其余为 `0x33`。canonical byte 64 开始属于 group 1。

### 12.2 Missing zero correction：q 不是 signed weight 本身

C1，`K=128`，`b=3,z=5,sA=0.5,sW=2`；仅 `q[0]=7,A[0]=2` 有非零贡献。

$$
r_0=3(7-5)=6,\quad D=2\cdot6=12,\quad
Y^\star=0.5\cdot2\cdot12=12.
$$

若漏掉 zero correction，使用 `r'=bq=21`，则 `D'=42`，错误输出 `Y'=42`。packed 第一个 byte 为 `0x57`，其余为 `0x55`。

### 12.3 C2 bypass A8 quantization：直接浮点 linear 改变结果

C2，`K=128`，`sW=1,b=1,z=8`。令 `q[0]=8,q[1]=9`，其余 q 为 8，即 `r[0]=0,r[1]=1`。packed 第一个 byte 为 `0x98`，其余为 `0x88`。

输入 `X[0]=127,X[1]=0.75`，其余为 0。两值都能精确表示为 FP16：

$$
a=127,\quad s^A=\operatorname{RN}_{32}(127/127)=1,
\quad A[0]=127,\quad A[1]=\operatorname{RNE}_{\mathbb Z}(0.75)=1.
$$

所以 `D=127·0+1·1=1`，正确 `Y*=1`。

若 bypass A8，直接使用原始 X，则输出为 `127·0+0.75·1=0.75`。将 `(A,sA)=([127,1,0,…],1)` 交给 C1，目标同样为 1。

### 12.4 Nearest-even tie 与 zero row

沿用 §12.3 的 W，将 `X[1]` 改为 `0.5`。仍有 `a=127,sA=1`，但 `A[1]=RNE_Z(0.5)=0`，故 `Y*=0`。若使用 half-away-from-zero，则 `A[1]=1` 并得到错误输出 1。直接 bypass 则得到 0.5。

同一 scale 下，其他 tie 的整数结果为 `1.5→2`、`−0.5→0`、`−1.5→−2`。若整行 X 都为 0，则 `sA=1,A=0,Y*=0`，不需要除以 0。C1 接受这个完全相同的 pair；按 S4 提案，也接受其他正 scale 配合全零 A，仍解码为零。

### 12.5 Signed INT8 重建边界与中间乘积

C1，`K=128,sA=sW=1`，仅 `A[0]=1`，其余 A 为 0。

- 取 `b=128,z=1,q[0]=0`，其余 q 为 1，则 `r[0]=−128`，其余 r 为 0，`Y*=−128`，合法。若将 `q[0]` 改为 2，便有 `r[0]=128`，输入非法；不能 saturate 成 127。
- 另取 `b=16,z=8,q[0]=15`，其余 q 为 8，则 `r[0]=112`，`Y*=112`。`b*q[0]=240` 超出 signed INT8，但最终 r 合法，因此不能以该中间乘积为由拒绝输入。

本例没有把 activation code 域扩展到 `−128`：A8 仍为 `[-127,127]`，只有 weight reconstruction 的合法域包含 `−128`。

## 13. Unresolved semantic questions requiring human approval

**本次没有发现已批准选择之间的数学矛盾。** 未批准的 A8 arithmetic、ABI 与数值域属于待补全的设计选择，不能按“既有批准”处理。以下为本草案的批准清单；它们与 §11 的 runtime/protocol OPEN 项分开。

| ID | 需要人工批准的语义问题 | 本文唯一推荐草案 | 批准影响 |
|---|---|---|---|
| S1 | A8 的 exact arithmetic 是否采用 benchmark-clean 方案？ | §4：FP32 `RN32(amax/127)`，先 FP32 quotient 再整数 nearest-even，clamp `[-127,127]`，zero row `sA=1,A=0`，无 epsilon，保留输入 subnormal | 决定 C2 唯一 quantizer 及 paired C1 的生成方式；并非 QServe 逐指令复现 |
| S2 | 最小算子与完整 canonical ABI 是否接受？ | 无 bias/residual；FP16 X；FP32 sA/sW/Y；qW 用 UINT8 打包、even-k low nibble；b/z 每元素一个 UINT8、不打包；dense contiguous，自然 alignment；K 整除 128，M/N 无 tile 整除限制；只读且不重叠的输入 | 决定外部 tensor 与 tail/alias 合法域；不限制私有 layout，不选择 workload 集合 |
| S3 | b 与 outer scale 的域如何限制？ | `b∈[1,255]` 正整数；sW 为有限正 FP32；只对实际 codes 要求 `r∈[-128,127]` | 用户已批准 integer b 与实际 r 约束，尚未批准正值/byte 上界和 scale 特殊值政策 |
| S4 | C1 是否接受未必属于 Q(X) image 的合法 representations？ | 接受任意 `A∈[-127,127]` 与有限正 FP32 sA；包括全零 code 行的任意正 scale；不要求非零行有 code 127 或 −127 | 保持 consumer control 的独立性；paired C1 则始终原样使用 S1 生成值 |
| S5 | 输出的数学目标与有限域是否采用本文方案？ | 精确数学整数 D，精确实数 outer scaling 后 RN32 得到 Y*；`abs(T)≤F32_MAX`；合法 Y 为有限 FP32，零符号不作 bitwise 区分 | 定义 oracle，不固定物理 accumulator；final tolerance 与 acceptance 仍属 R9，必须另行批准 |

如果上述任一提案被修订，必须同步更新公式、合法域、ABI、C1/C2 对应关系与手算例子，不能保留相互冲突的版本让实现者选择。未来 reference 应直接依据更新后冻结的本文；旧 brief、archaeology 和来源代码只保留解释/证据角色。

**交付边界：停留在 Semantic Contract v0.1 drafting。等待人工 review；本文件不授权开始实现 reference、evaluator、kernel、性能实验或 agent execution。**
