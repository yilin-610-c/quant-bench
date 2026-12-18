# 三道 QServe 题的输入与评测

> 复算前设置环境变量 `QBENCH_ROOT` 指向仓库根目录，`QBENCH_ASSETS` 指向本地研究归档。原始记录单独保存。

这份说明对应新增的 `--suite corpus-2`。不选这项时仍可回放[早期配对样本](workloads.md)。运行目录 `research-assets/workload-lab/corpus-2` 与早期数据目录 `benchmark-inputs-1213/corpus-2` 不同，前者有独立的 `suite.json`。

## 1. 怎样复用输入

同一篇文章可以进入不同模型。各模型用自己的分词器和参数。在同一个模型里，只有来源、层号、位置和含义都对得上的张量才可直接复用。

| 题目 | 从哪里取 | 在计时前做什么 | 计时的部分 |
|---|---|---|---|
| GEMM 的 QKV 投影 | Llama-3-8B 第 0 层，三个投影共用的归一化输入 | 确认三份输入相等，转 FP16 后按行量化，配 G128 权重 | 解包、权重重建、矩阵乘和输出缩放 |
| GEMM 的 O 投影 | 同一层注意力计算之后、O 投影之前 | 保留真实的注意力输出，再做同样的 A8 变换 | 该投影的全部 GEMM 计算 |
| GEMM 的 Down 投影 | 同一层同一次前向的 Gate、Up | 用可信 SwiGLU 计算生成码和尺度，再配 Down 权重 | 下投影 GEMM |
| SwiGLU + A8 | 三种模型的 Gate 和 Up | 对照模型下投影的原始输入，再拼成 FP16 | 两次规定的中间舍入、行尺度和量化码 |
| KV4 解码 | QServe 第 0 层旋转前的 QKV | 旋转每个历史位置的 K，保留 V，打包分页缓存，留出当前和下一位置 | 一步注意力和本步 K、V 写回 |

G128 表示每 128 个权重一组。GEMM 三个投影采用浮点模型激活和独立核验的量化权重，标为混合输入。KV4 的原生 QKV 来自逐通道量化模型，历史缓存由评测器重建。两种权重的来源不一致，不拼成一次完整的模型推理。任务独立判定，某道题的 Agent 输出不会成为另一道题的输入。

## 2. 怎样选场景

给每个场景分别标注来源、测试用途和可见性。公开题包只包含合成样例、规格和场景描述。开发集只返回检查与计时摘要。先按文章拆分开发、校准、验证、私测各 8 篇，再采集激活。排除此前用过的 8 篇。前两题分别取开发和私测中的 2 篇，一篇作主输入，一篇作同形状替换。KV4 每组使用 8 篇，最长 129 个历史位置，再留当前与下一位置。验证组与私测组互不重叠。

| 题目 | 计时场景 | 额外正确性场景 |
|---|---|---|
| GEMM | QKV、O、Down 各取 M 为 1、32、256，共 9 个 | 7 个小尺寸或打包边界用例 |
| SwiGLU | 宽度 8192、11008、14336 各取 M 为 1、32、256，共 9 个 | 3 个合成用例 |
| KV4 | 历史长度依次为 [32]、[63,64,65]、[128]×4、[1,32,64,128]、[64]×8，共 5 个 | 4 个合成用例和 1 个模型跨页用例 |

M 为一次调用的行数。M=1 取 32 个位置之后的一次单步解码，使用原文后续 token。M=32 和 M=256 是两次实际预填充。SwiGLU 的三个行数分别取早、中、晚层。SmolLM2-1.7B 取 0、12、23 层，Qwen2.5-3B-Instruct 取 0、18、35 层，Llama-3-8B 取 0、16、31 层。这种选择限制了矩阵大小，不能用三点差异单独推断层号或行数的因果作用。不同场景在题内等权，权重不代表线上调用频率。

### 导出两组共用的场景清单

从实际选取场景的代码导出，不手工维护第二套定义。下列命令使用既有的 `$W/data`。目录为空即可。结果不含文章、输入值、种子或私测标识。

```bash
PYTHONPATH=src python -m qkbench.bench list-workloads --workloads "$W/data" --out "$NEW/inventory"
```

`scenarios.csv` 逐行说明来源、层号、规模、历史长度、用途和替换方式。`coverage.json` 给出来源与数量。开发和私测的场景设计须一致，文章必须分开。主输入与替换输入可以共享文档池，KV4 采用循环错位与页号置换。8 请求场景使用同一组文章的不同排列。

`shared_with` 要求两组输入的源张量和位置均对应。已有 38 个场景中只有 T1-13 和 T2-09 符合。二者都是 Llama 第 0 层的单行解码。在两套数据的主输入和替换输入上均核对过 T1 的激活码和尺度与 T2 的可信结果。32 和 256 行时 T2 使用其他层，不能声称直接复用。见[本次复核](../reports/kv4-joint.md)。

另有一项[第 0 层复用验证](../reports/qserve-reuse.md)。从 T1 的原始采集独立构造 32 和 256 行的 T2 验证输入，连同单行共 12 组都满足当前规则。官方 CUDA 的 8 个码与评测器固定输入不同，因此候选间仍固定 T1 输入。新增配对仅用于核验，未加入计时套件。[文献对照](quant-workload-comparison.md)解释这些设计与已有工作的关系。

## 3. 复现与扩展

采集额外依赖可用 `python -m pip install -e '.[bench,capture]'` 安装。`PREVIOUS_ARTICLES` 指向已有文章的 JSONL 清单，至少含八个不同的 `document_id`，用于排除已访问的文章。清单和数据集缓存由实验者提供。WikiText 缓存不在默认位置时，给 `articles.py` 传入 `--cache-dir`，指向包含固定版本子目录的目录。详见[采集脚本](../validation/qserve/articles.py)中的 `REVISION`。

在仓库根目录设置 `PYTHONPATH=src`。采集使用离线模型目录。SmolLM2 在本地 CPU 运行。共享机器上 Llama、Qwen 用 qkbench 环境 CPU，原生投影用 QServe 环境和一张预检空闲的 H100。脚本不下载权重。先生成请求，再按下列命令分机采集，最后合并到一个外部目录。每个目标目录必须为空或尚未创建。

```bash
python validation/qserve/articles.py "$PREVIOUS_ARTICLES" "$W/requests"
for n in 32 256; do
  python -m qkbench.bench.collect --kind ffn --model "$SMOL" --layers 0 12 23 --threads 3 \
    --prefill "$n" --decode 1 --requests "$W/requests/ffn.jsonl" --out "$W/smol$n"
  python -m qkbench.bench.collect --kind ffn --model "$QWEN" --layers 0 18 35 \
    --prefill "$n" --decode 1 --requests "$W/requests/ffn.jsonl" --out "$W/Qwen2.5-3B-Instruct$n"
  python -m qkbench.bench.collect --kind ffn --model "$LLAMA" --layers 0 16 31 --projections \
    --prefill "$n" --decode 1 --requests "$W/requests/ffn.jsonl" --out "$W/llama-3-8B$n"
done
for kind in llama-qkv qserve-cpu; do
  model="$LLAMA"
  if [ "$kind" = qserve-cpu ]; then model="$QS"; fi
  python -m qkbench.bench.collect --kind "$kind" --threads 2 --model "$model" \
    --tokens 131 --requests "$W/requests/all.jsonl" --out "$W/$kind"
done
"$NATIVE_PY" -m qkbench.bench.collect --kind qserve-native --model "$QS" \
  --tokens 131 --requests "$W/requests/all.jsonl" --out "$W/native"
sources=()
for name in {smol,Qwen2.5-3B-Instruct,llama-3-8B}{32,256} native llama-qkv qserve-cpu; do
  sources+=(--source "$W/$name")
done
python -m qkbench.bench build-workloads "${sources[@]}" --out "$W/data" --freeze-suite
```

重新生成时会分配新的随机种子。复核已有结果需沿用原 `data/`，包括输入文件、清单、摘要和 `suite.json`。同一题的候选和基线必须用同一套文件。尺寸或来源不足时明确报错。新增模型应先核实层与张量含义，更新场景清单并换版本。缺少实测来源时，可用合成输入做覆盖，单独标明来源与用途，避免静默替换冻结场景。

```bash
for split in dev holdout; do
  for t in gemm swiglu kv4; do
    python -m qkbench.bench evaluate --task "benchmark/qserve_$t" --workloads "$W/data" \
      --suite corpus-2 --split "$split" --check-reference --out "$NEW/ref-$t-$split.jsonl"
  done
done
python -m qkbench.bench evaluate --task "benchmark/qserve_$TASK" --workloads "$W/data" \
  --suite corpus-2 --split dev --solution "$SOLUTION" --weights "$WEIGHTS" \
  --device cuda --out "$NEW/dev.jsonl"
```

新采集的 FFN 可通过 `--model-id meta-llama/Meta-Llama-3-8B` 指定基础模型，允许本地目录另取名称。已识别的基础模型名称统一记录为 `local/llama-3-8B`，同时检查架构配置并保留文件内容摘要。指令微调版与 QServe 量化版各有独立来源，不应标为基础模型。已有冻结输入继续按原清单读取。

新实验按[操作目录](../src/qkbench/agent/qserve/README.md)分别为开发集和留出集生成基线。KV4 默认使用中期复测的 `gpu-v1`。原始实验的归档与新实验目录分开。

## 4. 如何解释成绩

先核对输出和输入完整性。GEMM 沿用原容差和通过比例，SwiGLU 保留量化码与尺度各自的允许范围。KV4 用[单步联合验收](kv4-joint.md)同时检查当前答案、完整写回和独立读回。待复核和失败均无选版资格。每题只按已通过全部场景的候选进行速度比较。

在 H100 默认流，用 CUDA 事件包住完整调用，每种缓存条件预热 10 次、采样 100 次，记录 P10、中位数、P90。每次 KV4 调用前还原缓存并重填输出，随后可选择驱逐 L2，事件结束后核对输出、缓存和只读输入。辅助条件不主动驱逐，复位本身会影响缓存。以冷 L2 的逐场景中位数做等权几何平均。相对速度为官方基线时间除以候选时间。官方 KV4 包含适配器成本，速度不代表模型吞吐。

历史 DeepSeek 试验使用四次提交上限，GPT 补测使用两次，详见[原始记录](../reports/checker-audit.md)。两者都按开发结果选版，平局取较早者，锁定后私测一次。新版本的 KV4 不再使用旧诊断基线。正式 Agent 实验的模型、预算和重复次数待另行确定。

证据按 `任务-run编号/s提交编号/` 保存。先看 `summary.json` 和 `feedback.json`，再查 `records.jsonl`、源码与调用记录。若回复为空、打包被拦、编译失败或执行出错，须分别标明。实现途径结合实际调用和源码核对，不能直接按语言字段分类。

## 5. 复核早期诊断实验

本地档案在 `$QBENCH_ASSETS/workload-lab/corpus-2`。在已有 CPU 环境下用以下命令从原始记录重建结果。只读归档，不需要访问 API 或 GPU。

```bash
W=$QBENCH_ASSETS/workload-lab/corpus-2
NEW=$(mktemp -d)
PYTHONPATH=src python validation/qserve/study_report.py "$W" "$NEW"
```

- `data/` 保存冻结输入。每题的基线和候选必须匹配题目、版本、输入、计时器与硬件软件环境。基线记录位于归档根目录的 `anchors/`。候选源码和逐次采样放在各会话子目录。
- `exp/corpus2-frozen` 是 H100 执行的代码快照。操作端另存于 `protocol-v1/`。运行后更新了打包检查，放行固定的 H100 编译目标。第一组 SwiGLU 的第一次提交只在开发集另行重放。归档中的原始私测记录当时标为合格，汇总标为 `screening_affected`，不和其他会话混算。
- `eligible` 指当时的选版资格。此处早期 KV4 记录只表示可做工程诊断，新规则另见[当前验收说明](kv4-joint.md)。汇总里的 `confirmed_error` 只在原程序和独立重放证据匹配时才标记。任何 KV4 行都不计正式速度。检查 `private.formal` 和 `clean` 后再汇报前两题的对比。
- 原代码复核见 `validation/qserve/inspect_offset.py`、`inspect_normalization.py` 以及 `state_difference.py`。前两项检验本轮提交，第三项解释旧代码的旋转舍入。诊断公式不参与评分。
- 另开新实验应使用新的运行目录与新的留出文章。先用 `python -m qkbench.agent.qserve --help` 查看接口。默认路径只回放已有 S2，仍需连接配置好的 H100。付费调用需要显式启用。
