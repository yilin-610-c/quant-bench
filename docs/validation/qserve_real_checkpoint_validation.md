# 真实检查点、打包与运行时缓冲

**VERIFIED｜第 0 层的三个投影。** 官方 Llama‑3‑8B QServe G128 检查点中，20 个输入张量共 51,933,184 字节。固定版本加载器把它们写入 H100 上 12 个注册缓冲。逐项比对全部相同。逐标量解码覆盖 100,663,296 个权重和 786,432 个组。由实际码和元数据重建一个合法转换器输入，再交给官方打包器，12 个缓冲全部逐字节重现。

## 来源与加载

模型为 `mit-han-lab/Llama-3-8B-QServe-g128`，版本 `ade8a3884742fb31bcb76fd98cd4ed589aa58a70`。以该版本 `config.json` 和 `pytorch_model.bin` 为准。后者大小 5,703,679,772 字节，仓库声明的 LFS SHA‑256 为 `b996044c275ce54615f0ad01530ec867cea036cda4ddf6a01829352d85a05899`。本次按 HTTP Range 读取 ZIP 目录、PyTorch 对象索引和所需 storage，逐段核对 Content-Range、ZIP 本地头、文件名、大小和 CRC32，并计算下表 SHA‑256。整文件哈希采用发布方元数据，未在本地重算。[官方检查点](https://huggingface.co/mit-han-lab/Llama-3-8B-QServe-g128/tree/ade8a3884742fb31bcb76fd98cd4ed589aa58a70) · [提取程序](../../validation/qserve/fetch_layers.py)

QServe 源码固定为 `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`。H100 上使用固定版权重迭代器、`LlamaForCausalLM.load_weights` 原方法体、`QServeQuantConfig(4)` 和原始线性层。把 20 项按原键名保存为本地切片，只实例化这三个投影所需的模块树，TP=1。先核对 CPU 副本，再与 H100 上实际注册并被 `forward_per_group` 使用的缓冲比较。融合顺序 Q、K、V，对应逻辑输出通道 [0,4096)、[4096,5120)、[5120,6144)。qweight 与 s1 沿第 0 轴拼接，s2 两项沿第 1 轴拼接。[H100 加载与调用](../../validation/qserve/runtime_gpu.py) · [上游加载器](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/models/llama_w4a8_unpad.py#L581)

|运行时层，N×K|qweight 外形，stride|s2_zeros 和 s2_scales 外形，stride|s1_scales 外形，stride|合法组数|组尺度范围 / 最大 q·s|
|---|---|---|---|---:|---|
|o_proj，4096×4096|[4096,2048]，(2048,1)|[32,4096]，(4096,1)|[4096]，(1)|131,072|3…16 / 225|
|qkv_proj，6144×4096|[6144,2048]，(2048,1)|[32,6144]，(6144,1)|[6144]，(1)|196,608|6…16 / 225|
|down_proj，4096×14336|[4096,7168]，(7168,1)|[112,4096]，(4096,1)|[4096]，(1)|458,752|2…16 / 225|

所有上表权重及组参数 storage 均为 INT8，通道尺度为 FP16，标准连续，全部 H100 指针模 16 为 0。每层均出现 U4 两端 0 和 15，逻辑 W8 范围均为 −121…121，通道尺度全部有限且为正。真实 N/K 来自检查点。A 和 ascales 均为合成激活，Y 为生成的 FP16 输出。实际生成器、种子及各路径见下表。没有采集服务请求或模型的浮点激活。

|样本来源|A，ascales，Y 的完整构造|
|---|---|
|分层 CPU 复核|每层重新以 CPU PyTorch seed 5531 采样 INT8 [7,K] 的 −127…127，token scale 为 (1…7)/256 的 FP16。Y 由 reference 与 INT64 oracle 分别生成。|
|H100 的 21 例及其 CPU 对照|每层重置 seed=90210+K+N，先生成 INT8 [129,K]，范围 −127…127，再从同一生成器取 129 个均匀数，token scale 为 FP16(0.001+0.02×U)。各 M 取前缀。默认流的 Y 分别预填 NaN、+Inf。|
|H100 实际模块加载与事件对照|同一 20 个源 storage；seed=1623+N+K，INT8 分布同上，token scale 为 FP16(0.001+0.007×U)。观察异步消费端复制的 Y。|
|数值与变异组|由逻辑 q、z、s、浮点通道尺度和激活构造，逐组校验后由原始 from_linear 打包；各张量共用该 fixture 的生成序列。全部样本索引、种子、定向构造及独立真值见[数值程序](../../validation/qserve/numerical.py)。|

## 逐标量解码与转换证据

C++ 双循环从平坦字节地址逐项取 U4，再按逻辑 (n,k) 独立取对应组尺度及偏移，以模 256 后的有符号值恢复 W8。对每个真实组枚举 z=0…15，要求 offset≡−zs (mod 256)、全部 (q−z)s 可表示为 INT8、q·s≤255、s>0。每组恰有一个合法 z。用重建的 W8×s1 作为 FP16 伪量化权重，以真实尺度和该 z 调用上游 from_linear。所有 weight、offset、group scale 和 channel scale 的重打包差异均为 0。另用 7 行 A 的 INT64 点积比较三个投影，共 100,352 个 FP16 输出逐项相同；H100 数据的全部 129 行另有 1,849,344 个 reference / oracle 输出一致。[标量解码](../../validation/qserve/scalar.cpp) · [逐组验证与回打包](../../validation/qserve/layers.py) · [上游转换器](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/scripts/ckpt_converter/checkpoint_converter.py#L78)

**OPEN｜历史转换输入。** 官方固定模型仓库只发布了打包后的模型；模型清单及公开名称检索未找到能与这个发布版本绑定的 DeepCompressor `model.pt`、`scale.pt`。本次证明了发布字节存在合法原像并可由固定版打包器重现；历史浮点张量、校准过程和转换前 zero 的原始编码仍待原件核验。范围为第 0 层和单卡加载。

## 20 个原始 storage

键名前缀统一为 `model.layers.0.`，ZIP 项前缀为 `quant_model/data/`。偏移和长度以字节计；以下原始张量均标准连续，二维 stride=(末维,1)，一维 stride=(1)。s1 为 FP16，其余为 INT8。

|键后缀|ZIP 项|偏移|长度|shape|原始字节 SHA‑256|
|---|---:|---:|---:|---|---|
|self_attn.o_proj.qweight|13|1171843008|8388608|[4096, 2048]|`e34ca97636904ba219c8946720df0130924a925ed46fd513a856142be24c97fe`|
|self_attn.o_proj.s1_scales|14|1218807104|8192|[4096]|`655820811a768472f46432e6acc492e7b2534ae68f5591f2c3f55587ad97cfab`|
|self_attn.o_proj.s2_zeros|16|1292937280|131072|[32, 4096]|`34c0bd09d324cff62ba01a9da2228b9bdcc01356185c71b7e260ee679570568c`|
|self_attn.o_proj.s2_scales|15|1279875776|131072|[32, 4096]|`a58f4674f13a6d122395d04d279786b9a0ffac9551d512e99d26beaad4d43722`|
|self_attn.q_proj.qweight|1|1050820288|8388608|[4096, 2048]|`ae58558db1832a6db2746a408fbb205aaccd109797483b26a1400804c020e55d`|
|self_attn.q_proj.s1_scales|2|1474057792|8192|[4096]|`a837c5df5251923e148f63ac96817a47409d80db8c11dceeb24851d7d0823e74`|
|self_attn.q_proj.s2_zeros|4|2297574720|131072|[32, 4096]|`5e77d49f4876a7b0eafb353ca6034578a70c3f070d33cb085703539ef27811ef`|
|self_attn.q_proj.s2_scales|3|1933884864|131072|[32, 4096]|`f5f68cfafba97099ad0bb88b6e4250685287228d78cc60a3aae37b6d654016d2`|
|self_attn.k_proj.qweight|5|2712554688|2097152|[1024, 2048]|`a09e84ca0439c74eb324df3abee2ef32196a737734dd3bef94b3cb2fbd6eb768`|
|self_attn.k_proj.s1_scales|6|3174470720|2048|[1024]|`e413696cee14e1bfe6d035b8c4e68d3ecc9c35b4def6c3bf06d8cb5fb32b177f`|
|self_attn.k_proj.s2_zeros|8|3952913216|32768|[32, 1024]|`d6879b76466e7f68ecf1f005f6f8de4d6cdc5ab69254c4c836d5d7a9af1e439e`|
|self_attn.k_proj.s2_scales|7|3538031552|32768|[32, 1024]|`38d8284e38016bdae07689117293774d72662c4ec646b7558ce8c0b6db8ec3ac`|
|self_attn.v_proj.qweight|9|4412764864|2097152|[1024, 2048]|`83186ed5e22d41c4162f4c80b21fecdddb5027c9dea0c3c0b3affb303f7ab6d0`|
|self_attn.v_proj.s1_scales|10|1059209024|2048|[1024]|`b1e64ca6a37b6d7fa43924c13434539d7f754b76a1a8a3998508c11b342afd94`|
|self_attn.v_proj.s2_zeros|12|1158879808|32768|[32, 1024]|`6ce7c59ae97ee9dd42402d8d5c8964c8ec13f7091bc785483cb6af5d97e09eb9`|
|self_attn.v_proj.s2_scales|11|1097786560|32768|[32, 1024]|`9a6383e8f88dee4b483c06dfac584bd1338afa0c3778fa5d9767439970cdb32f`|
|mlp.down_proj.qweight|25|1691388480|29360128|[4096, 7168]|`636fe42598986f382a38015c59b083541511eeb81d39ebf504c5f25896d66f9f`|
|mlp.down_proj.s1_scales|26|1759324096|8192|[4096]|`7ae757de7fb027367ba638f125cfa2f4563439d01c86de74dac5eaa3422b57f1`|
|mlp.down_proj.s2_zeros|28|1833781952|458752|[112, 4096]|`1e1ab80fb87ceff53ecf48ae29e14081b259ab12ede19f2e591ba486937cad2b`|
|mlp.down_proj.s2_scales|27|1820392768|458752|[112, 4096]|`b2aca87578195f530a2984b6c98cb351cb698e4fb1c747a03ab2da88b9839bb6`|

本地可以在独立 worktree 根目录复算。下例的 QSERVE_SRC 指向该固定提交，Python 环境需包含 requests、NumPy、PyTorch（本次 CPU 使用 2.13.0+cu130，支持 FakeTensor checkpoint_offset）。原始数据保存在 git 忽略的 artifacts/qserve 中。

```bash
export CUDA_VISIBLE_DEVICES=''
mkdir -p artifacts/qserve
python validation/qserve/fetch_layers.py artifacts/qserve
g++ -O2 -std=c++17 -shared -fPIC validation/qserve/scalar.cpp -o artifacts/qserve/scalar.so
python validation/qserve/layers.py "$QSERVE_SRC" artifacts/qserve validation/qserve/draft_reference.py
python validation/qserve/real_numerical.py artifacts/qserve
```
