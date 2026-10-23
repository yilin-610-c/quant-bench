> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# Codex 第一阶段任务书：论文启发的量化特征 → 可执行题目原型

状态：提案 / draft，供研究者审核。本文不是已冻结的 benchmark，不包含任何已运行的 GPU 或 agent 实验结果。

## 0. 研究意图与边界

我们利用低比特量化论文作为特征来源，抽取会影响 kernel 正确性和优化空间的数值、表示与执行约束，构建 feature-oriented kernel-agent tasks。论文不是唯一实现答案，任务也不要求复现论文的完整算法、kernel 或 serving 系统。

第一阶段只构建一个 CPU 可运行的任务原型，用来检验：规格是否清楚；目标特征是否保留下来；合法变换是否被允许；有见证输入的错误是否会被拒绝。

本阶段不是寻找排行榜漏洞，不以证明现有 checker 有错为成功条件，也不以 agent 失败或题目更难为目标。

## 1. 权限、工作方式与禁止事项

- 可以阅读官方论文、公开官方资料和相关公开源码，并运行本地 CPU 测试。
- 在独立新目录工作；先检查已有内容，不覆盖用户现有项目。固定论文版本和实际访问的代码 commit。
- 不连接 HPC，不申请或占用 GPU，不调用付费模型，不跑 agent 搜索，不启动后台任务，不安装大型 serving 环境，不下载模型权重。
- 不建设排行榜、Web UI、多后端 benchmark 框架或完整 QServe/KIVI 系统。
- 不自行扩展到 KV cache、校准、完整权重量化、动态 activation 量化或多个论文方法。
- 来源不能确认的字段写为未确认；本任务书自行规定的字段明确标为 benchmark design choice。不得把设计选择说成 QServe 原文要求。
- 下文种子题规格是待审核的设计草案。发现内部矛盾，应提交最小修订建议，不得静默改语义、放宽容差或换题。

## 2. 需要阅读的最小来源范围

1. QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving，arXiv:2405.04532v3，重点 §4.1 与 §5.2。
   输入定位：`https://arxiv.org/html/2405.04532v3`
2. QServe 官方实现：只在核对来源或实现自由度时阅读相关文件，不要求安装完整系统。
   输入定位：`https://github.com/mit-han-lab/omniserve`
3. SOL-ExecBench：作为已有任务组织与最邻近题目的比较对象，优先检查 Quant/020 的 definition、输入与 reference 边界。
   输入定位：`https://huggingface.co/datasets/nvidia/SOL-ExecBench`
   论文：arXiv:2603.19173v1。
4. QFactory，USENIX ATC 2025：只用于确认“量化表示到高效 kernel”的已有编译系统背景，不扩展成文献综述。
   输入定位：`https://www.usenix.org/conference/atc25/presentation/zhang-qihao`

最多补充一个直接相关的已有任务，用于判断当前 feature 是否已有覆盖。不能把未找到证据写成不存在。

## 3. 种子特征与来源关系

临时任务名：`progressive_w4a8_linear_seed_v0`。

保留的核心特征：4-bit code + 分组整数 metadata → 可在 INT8 值域内表示的逻辑权重 → 带外层浮点 scale 的线性计算。研究不同解码、分组缩放、内部重排与计算组合的实现空间。

来源关系：受 QServe 的 progressive group quantization / W4A8 计算思路启发。它不是完整 QoQ 复现。

明确删去：原始浮点 W 的校准与量化搜索、原论文的 protective-range 构造过程、SmoothAttention、KV4、模型质量评估、serving 调度。

明确自行规定：以下轴、值域、FP32 scale 与输出、外部 packing、输入已量化的边界、CPU oracle、容差草案。原论文实现的 tiling、weight reorder、指令选择不是强制合同。

特别注意：输入已有量化表示不与研究动机矛盾。该种子题测试的是“分组整数重建与消费”特征，不测试表示生成；将来是否增加 producer，是独立决策。

## 4. 暂定数值与接口合同

### 4.1 公共输入

- `A`: int8，shape `[M,K]`，值域 `[-127,127]`。
- `scale_a`: float32，shape `[M]`，有限正数，范围 `[2^-8,1]`。
- `W_packed`: uint8，shape `[N,K/2]`。每 byte 的低 nibble 对应偶数 k，高 nibble 对应奇数 k；解码值 `q[n,k]` 为 unsigned 4-bit，值域 `[0,15]`。
- `group_scale`: uint8，shape `[N,K/G]`，值域 `[1,8]`。
- `group_zero`: uint8，shape `[N,K/G]`，值域 `[0,15]`；其逻辑值只占 4 bit，但本原型不要求压缩 metadata。
- `scale_w`: float32，shape `[N]`，有限正数，范围 `[2^-8,1]`。
- 第一版 `G=128`，`K` 为 128 的正整数倍；`M,N>=1`，不要求 N 为特定 tile 的倍数。K 上限 8192。
- 第一版输入为连续行优先数组。不声称支持任意 stride；无 KV 状态、无跨调用状态。

### 4.2 语义

令 `g=floor(k/G)`：

```
r[n,k] = group_scale[n,g] * (q[n,k] - group_zero[n,g])
D[m,n] = sum_k int64(A[m,k]) * int64(r[n,k])
Y[m,n] ≈ scale_a[m] * scale_w[n] * D[m,n]
```

因为以上值域，r 在 `[-120,120]` 内，能由 INT8 表示。这里的 r 是逻辑值，不要求 candidate 生成完整 INT8 weight tensor，更不要求使用指定 Tensor Core 指令。

CPU oracle 用显式独立 nibble 解码与 int64 累加；浮点缩放在 float64 中完成，最后转换到 float32。

输出 `Y`: float32，shape `[M,N]`。

输出比较的初始草案为逐元素 `abs(Y-Y_ref) <= 1e-4 + 1e-5 * abs(Y_ref)`，要求全部元素符合且输出有限；此容差仅用于原型，尚未通过 GPU 正对照验证，不是正式 benchmark 阈值。不要把 int64/float64 oracle 的指令路径当成 candidate 必须复刻的路径。

输入越出上述合法域，应由数据校验明确报错，不能把无效输入失败计为 kernel 失败。

### 4.3 两个受控变体

- `F0/simple`: `group_scale` 恒为 1，`group_zero` 恒为 8。公开告诉 solver 此限制。仍采用同一输入接口。
- `F1/grouped`: 两者可在合法值域内逐组变化。公开说明新增数值依赖。

两者使用同一 M/N/K、packing、输出类型、测试结构和未来执行政策。F0 是该任务族的简化合同，不是另一个完全不相关的 benchmark。

F0/F1 原始延迟差不能直接解释为 agent 能力差：目标特征本身也带来工作量变化。未来应使用各自同合同的合法性能 baseline，再考察 agent 的相对效率与失败类型。

## 5. 必须开放的实现空间

允许融合或拆分、不同 kernel 数量、不同 tile/warp/指令、内部布局转换、按公开 shape 分派、在数值容差内的代数改写。

一个应通过的正对照是分组因式分解：

```
D[m,n] = sum_g b[n,g] * (
    sum_{k in g} A[m,k] * q[n,k]
    - z[n,g] * sum_{k in g} A[m,k]
)
```

这与逐元素重建 r 后求和在整数算术中等价；它不要求完整 r 的物化。不得把所有 group 的 b 错当成同一个全局 scale。

另一正对照使用私有内部重排，并在读取时正确映射回公共语义。只检查公开 I/O 和已声明资源政策，不要求私有中间 byte 与 reference 相同。

本阶段不测 GPU 性能或持久内存合规。可以起草未来 `prepare/run` API、setup 计时与 buffer 清单，但资源限制必须标记 pending，不得声称仅凭 CPU 测试或源码扫描证明无隐藏全精度副本。

## 6. 要构建的最小目录与内容

```
quant_feature_seed/
  README.md
  research_scope.md
  provenance.md
  feature_card.md
  contract.yaml
  candidate_interface.py
  reference_cpu.py
  oracle_scalar.py
  input_cases.py
  legal_variants.py
  faulty_variants.py
  tests/
  reports/cpu_audit.json
  reports/decision_note.md
```

依赖保持最小，优先 NumPy + pytest；不自行引入完整 serving 栈。

### 文档交付

`provenance.md`：逐项记录 retained / simplified / added / left-open；每个来自论文或实现的主张有章节或固定 commit 行定位。新增选择单独标记。包含与 SOL-020 及最多一个最近邻任务的 feature 对照，承认已有覆盖。

`feature_card.md`：该特征是什么；它可能改变哪类实现策略；删除特征后 F0 如何定义；哪些合法优化必须保留；哪些输入能观察错误；它是否只是现有任务的重命名。不能仅用 bit-width 或 paper provenance 宣称创新。

`research_scope.md`：不测原论文模型质量、不测新方法泛化、不测完整部署；CPU 自检不能支持 GPU 正确性、性能或 agent 能力结论。

### CPU 正确性与测试交付

- vectorized reference 与独立逐元素 oracle 不得共用核心 pack/unpack/group-index 解码实现，以减少同源错误。
- 手算小样例、全部 16 个 code 的 packing/unpacking、跨组边界、不同 N、非整齐 M、零 A、负 A、scale 不均匀、q/zero 极值；随机样例有固定 seed。
- 两个正对照至少包括逐元素重建与分组因式分解；另加入正确的内部重排路径。
- 至少四种负对照：低/高 nibble 解码交换、读取相邻 group 的 scale、漏 zero correction、漏外层 scale。另可加入错误的跨组 scale folding。
- 每个负对照必须有具体见证输入、违反哪个公开条款、错误幅度和实际判定；不能预设所有错误对所有输入均可观察。
- F0 上等价或不可区分的变异标记 `not_applicable` 或 `equivalent_on_domain`，不把它当 checker 漏检。
- 检查输出 shape/dtype/finite/domain；拒绝错误前排除 test harness 或 fixture 自身错误。
- 保留完整本地运行命令与通过/失败日志。未运行的测试明确标 `not_run`。

## 7. 验收标准与结论边界

研究者应能够运行 README 中的一条命令（目标是 `pytest -q`）复现 CPU 测试结果。

验收条件：

1. 所有合同字段可追溯为来源或设计选择；没有暗中要求复现 QServe。
2. 独立 CPU oracle、reference、合法变换在合法域内一致。
3. 有见证的错误变体被按公开合同拒绝，错误分类可解释。
4. F0 与 F1 的差别明确，不能把性能代价自动归因于 agent。
5. 报告写明哪些内容已经由现有任务覆盖、哪些仍待验证，不能输出预设“gap 已证明”。
6. 没有 GPU/agent 运行，没有性能数字，没有“生产可用”结论。

`decision_note.md` 最多两页，回答：目标特征是否保留下来；合同是否会误杀合法优化；最近邻已有任务能否直接复用；下一阶段最小 GPU baseline 应是什么；尚有哪些阻塞问题。

本阶段结束立即停下，等待人工审核。不要自动进入 GPU 移植、benchmark 大扩展或 agent 对比。

## 8. 未来阶段（只设计，不执行）

审核通过后，先为 F0/F1 建立同机可运行的正确 GPU baseline，记录整段调用时间、所有变换和 workspace。性能参照不足时只能称 correctness baseline，不得把它当性能上限。

再冻结任务、测试、环境和协议，运行少量独立 agent 轨迹。构建本题的 Codex 会话不得直接充当盲测 agent；生成评测集的隐藏样例不得同时作为 agent 可见调试反馈。参考实现是否可见是单独实验变量，不是研究 idea 必须隐藏的内容。

真正的 held-out feature/method 泛化需要后续独立设计；公开 QServe-inspired 种子题不能证明 agent 实现了未见方法。
