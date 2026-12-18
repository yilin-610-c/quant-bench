# 三题 Agent 工作流

在仓库根目录用 `python -m qkbench.agent.qserve --help` 查看会话参数。省略 `--help` 会使用远程 GPU，额外指定 `--allow-api` 会请求付费模型。

| 阶段 | 代码 | 实际行为 |
|---|---|---|
| 出题和提交 | [study.py](study.py) | `public_bundle` 渲染题面，`package` 检查提交并打包 |
| 会话控制 | [experiment.py](experiment.py) | `run` 校验基线，`request` 调用[模型](../model.py)，`feedback` 仅返回开发集诊断 |
| GPU 执行 | [measure_submission.sh](measure_submission.sh) | 从远程工作目录调用[评测器](../../bench/evaluate.py)，取得每个场景的记录 |
| 选版 | [study.py](study.py) | `summarize` 核对场景和基线，`choose` 在合格提交中选择冷缓存几何平均延迟最低者，同分取更早的提交。锁定后单独测留出集 |

## 仓库外的运行目录

`archive` 是操作端参数。每次新实验用独立目录，不要覆盖归档。`--remote` 是 GPU 主机上已有的运行目录。操作端和 GPU 端可用不同路径，但必须使用同一套数据和代码版本。

```text
archive/
  anchors/              <task>-official-dev.jsonl 与 <task>-official-holdout.jsonl
  solutions/            <task>-s2.json，仅无 API 的远程回放需要
  <task>-run1/          会话创建，含 bundle、s1 等尝试、selection.json、private
  <task>-replay/        无 API 的远程回放创建

remote/
  measure_submission.sh 从本目录复制到远端
  frozen/               干净的评测仓库
  data/                 冻结的 corpus-2 输入和 suite.json
  sessions/             每次尝试的独立输出
```

`<task>` 取 `gemm`、`swiglu` 或 `kv4`。脚本按 GPU 主机的用户主目录解析 `--weights`。启动前核对脚本中的 CUDA 和 Python 路径、[共享 GPU 规则](../../../../docs/hpc.md)与[输入准备](../../../../docs/corpus-2.md)。

## 怎样检查一次提交

- 每次成功打包的提交在 `sN/solution.json` 中保存文件名和源码，查看 `sources` 即可。`records.jsonl` 保存每个场景的输出检查与计时，`summary.json` 给出汇总，`selection.json` 位于会话根目录。无法生成或打包的尝试可能没有源码包。
- `load_anchors` 在启动前核对开发集和留出集的代码、题目、判据、计时、语料及场景协议。两组使用不同输入。`summarize` 按[场景规格](../../bench/suite.py)逐项检查，并核对记录中的输出证据。新增任务时不需要编辑中期报告的复算脚本。
- 历史主实验的 DeepSeek 归档使用 `corpus-2/<task>-runN/sN/`，GPT 补测使用 `checker-audit/gpt/<task>-<model>/sN/`。Git 中可查看[48 份已打包的源码](../../../../experiments/agents/submissions/README.md)和[汇总表与复核说明](../../../../reports/milestone/README.md)。对话、输入及完整日志留在外部归档。`python experiments/agents/replay.py` 可重算历史选版，不能据此重跑 GPU 实现。

## 生成 KV4 对照记录

在 GPU 端的 `frozen/` 中执行。`OMNISERVE` 指向包含 `02b2925` 的上游仓库，`OUT` 指向新的仓库外输出目录。生成的两份记录供操作端 `archive/anchors/` 使用。新测量应在同一 GPU 环境、提交版本与输入清单下完成。

```bash
mkdir -p "$OUT/anchors"
python -m qkbench.bench package-baseline --task kv4 "$OMNISERVE" "$OUT/kv4.json"
for split in dev holdout; do
  python -m qkbench.bench evaluate --task benchmark/qserve_kv4 --device cuda \
    --workloads ../data --suite corpus-2 --split "$split" --solution "$OUT/kv4.json" \
    --out "$OUT/anchors/kv4-official-$split.jsonl"
done
```

默认 `gpu-v1` 与中期复测一致。`--adapter original` 仅用于打包历史版本。旧记录走 `summarize_archive` 复算，不能当成新会话的基线。旧版 GPT 补测脚本及不同预算的说明见[实验索引](../../../../experiments/agents/README.md)。
