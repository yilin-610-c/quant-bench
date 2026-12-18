# KV4 单步解码的离线验收研究

> 复算前设置环境变量 `QBENCH_ROOT` 指向仓库根目录，`QBENCH_ASSETS` 指向本地研究归档。原始记录单独保存。

[研究结果与 Checker 比较](../reports/kv4-acceptance.md) · [原始三题实验](corpus-2.md)

## 从哪里查

WSL 工作目录为 `$QBENCH_ROOT`。下文以 `A` 表示这轮私有归档，`W` 表示上一轮冻结的 corpus-2。不要将采集张量、原始提交或私测数据放入公开题包。

| 要查的问题 | 入口 |
|---|---|
| 官方两处差异如何产生 | `A/results/traces.json` 与 `A/raw/trace/*.trace.json`，查看旋转前后、系数、最小值、最大值和写入字段 |
| 旧程序单个码的差异 | `W/confirmed.json` 和 `A/raw/prior2/holdout-08-0.npz` |
| 每条记录如何判断 | `A/results/cases.csv`，完整分析为 `observations.json`，按实现和数据组聚合为 `counts.csv` |
| 哪一版可以参与选版 | `A/results/reselection.csv`，原始记录见 `W/kv4-run*/s*/feedback.json` |
| 两次重放、程序与输入身份 | `A/study.json`、`A/programs/`、`A/raw/<程序>/complete.json`、`A/raw/<程序>/<输入编号>.npz` |
| 旋转路径独立复算 | `A/raw/rotation/` 的标准、快速两个版本。两个版本均由输入产生，未向复算程序提供候选输出 |

`official` 为 QServe 官方实现，`prior1` 和 `prior2` 为早期程序，`r1s2` 是这轮第一个会话的第二次提交。它与 `prior2` 是不同源码。第三次会话 S2 编译失败，没有可供数值比较的结果。

## 如何阅读记录

- **样本。** 26 个校准批次、26 个验证批次、20 个开发输入、20 个历史私测输入、12 个新增随机输入。校准和验证分别由八个合成输入、六个原生投影、六个 CPU 重建、六个浮点模型投影组成。只对实际拥有原始记录的程序重放相应分组。上轮新提交只有原先锁定的三个版本重放私测，不用私测重新选版。
- **重复。** 516 条归档结果与上轮状态、差异计数和误差摘要逐项核对。再加 168 条新随机结果。每次从同一初态执行两遍，并核对输出和完整缓存。只保留一份。正常样本只保存当前输出及可写槽字节，出现其他区域改动时另存整页。只读输入和非目标字节由评测端检查。
- **统计。** `all` 保留 684 条。验证集的 `validation-09-0` 和 `validation-15-0` 分别来自原生 QServe 和 CPU 重建，在长度 32 的该批次中，候选输入及独立读回用的下一位置张量一致。按程序、实际输入、读回数据去重，`deduplicated` 为 681 条。不能把调用数当作错误种类或独立性证据。
- **新样本。** 四种已有合成场景各抽三组新种子，所有 14 个程序使用同一组输入。新增数据没有新模型或新请求长度。校准、验证、既有私测均已被分析过，不能充当未来新规则的盲测。
- **判定。** 先沿用原结构检查，校验输出、未授权写入、漏写、元数据有效性和重复一致性。每个当前输出元素都需满足 `abs(Y - Y_ref) <= atol + 0.001 * abs(Y_ref)`，参考值为舍入前的高精度结果。`out_` 各列是超限元素数，`y_reject_` 各列是至少一个元素超限的程序与输入组合数。
- **缓存。** `exact` 要求完整字节一致。`loose` 要求每个 INT4 码相差至多 1，尺度、零点及独立读回用 0.002 绝对和 0.001 相对容差。仅作对照。`joint_fp32` 加入旋转结束时经过 FP32 再转成 FP16 的路径。`joint` 再加入独立验证的 H100 快速位置旋转。每个 K 或 V 头的 128 个码和两个 FP16 元数据须共同匹配同一路径。V 不旋转，所有路径使用相同的 V。不同头可取不同合法路径，这一选择仍需在正式题面中明确。
- **读回。** 由同一独立读取器分别读取候选缓存和按匹配路径重建的完整缓存。联合规则要求两者下一步结果一致。原始读回误差始终相对直接舍入路径保留。该检查不能替代缓存字节核验或当前输出检查。没有让 Agent 连续生成多个 token。
- **资格。** 明确违反结构或输出误差界为 `fail`。未由某种缓存策略确认则记为 `review`。两者均不能参与模拟选版。使用开发集五个场景的原始冷 L2 延迟中位数等权几何平均，平局取较早提交。只读已有延迟，没有发布正式 KV4 速度或重新调用模型。
- **独立证据。** 仅空历史的当前输出按单值公式统计错误接受和错误拒绝。完整 681 条记录没有逐条独立的真值标签。缓存没有已知错误实现，无法估计漏检率。单元测试的构造样本不计入研究结果。

## 复算已有记录

从 WSL 项目根目录运行。无需模型服务、SSH 或 GPU。分析命令会拒绝覆盖既有结果。

```bash
cd "$QBENCH_ROOT"
F=$QBENCH_ASSETS
PY="$F/qserve-closeout/cpu-env/bin/python"
W="$F/workload-lab/corpus-2"
A="$F/workload-lab/kv4-acceptance"
OUT=$(mktemp -d)
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
"$PY" validation/qserve/kv4_acceptance.py "$W" "$A" "$OUT"
diff -qr "$A/results" "$OUT"
"$PY" -m pytest -q tests/test_kv4_acceptance.py
```

## 重新采样时的顺序

H100 使用 `exp/corpus2-frozen` 干净快照以及原有 `data/`。独立研究脚本放在相邻的新目录。以下示例以个人 HPC 目录下的 `workload-lab/corpus-2` 为已有输入目录。远端运行范围为评测与独立数值复核，使用按空闲检查选择的 H100。脚本不接收模型密钥。主程序在受超时限制的独立临时子进程执行。

1. 在本地新目录中复用已保存的 `study.json` 和 `programs/` 可复现相同随机输入。如要重新抽样，用 `"$PY" validation/qserve/kv4_replay.py "$W" "$NEW" --prepare` 创建新的计划。不要覆盖原始目录。
2. 将这两项及 `validation/qserve/kv4_{replay,trace,rope_probe}.py`、`kv4_replay.sh` 分别放入远端新目录及其 `scripts/`。在该目录运行下面的命令。CUDA 旋转复算只改变编译选项 `--use_fast_math`，不借用官方输出。诊断版只在指定头记录中间值。原程序和诊断版的输出、缓存或输入不一致时终止归因。
3. 把远端 `raw/` 同步到本地新目录，按上面的分析命令用新目录替换 `A`。模型程序、输入、提交锁、原环境或冻结版本核对失败时应先查明记录来源。

```bash
bash scripts/kv4_replay.sh official prior2 prior1 r1s2 r1s3 r1s4 r1s1 r2s1 r2s2 r2s3 r2s4 r3s1 r3s3 r3s4
bash scripts/kv4_replay.sh trace
(
  set --
  source scripts/kv4_replay.sh
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
  timeout 150s python scripts/kv4_rope_probe.py ../corpus-2 "$PWD"
)
```

H100 执行快照为 `f0e298a`，旧校准与验证摘要来自 `57310af`。本次复核用 H100 80GB HBM3、PyTorch 2.8.0+cu128、CUDA 12.8、Triton 3.4.0。重选引用原始事件延迟，驱动 595.58.03，每场景预热 10 次、采样 100 次。
