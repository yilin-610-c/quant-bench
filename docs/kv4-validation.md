# 如何检查 KV4 的数值差异和状态复位

新一轮三题实验请看 [corpus-2 的输入、场景与复现方法](corpus-2.md)。 下文保留早期回放协议。

[题目边界](../benchmark/qserve_kv4/problem_body.md) · [共享输入](workloads.md) · [验证脚本](../validation/qserve/kv4_trial.py)

这是一项独立诊断。现有 `evaluate` 的三类结果、合成输入和正式计时流程不变。工程试测不计成绩。

## 复用哪些材料

先按[运行说明](../benchmark/qserve_kv4/README.md)生成题包。以同一份公开材料完成交互，按约定选择最终提交。锁定提交后才生成新的随机种子。公开结果可以反馈给 Agent，模型输入和新种子的结果只供评测使用。

1. 复用题包的四组历史长度，每组取两个不同的公开样本。另给每组分配一个新起始种子，再各测两份。每份先恢复同一初态、独立执行两次。重复执行只检查稳定性。
2. 用同一检查点和同一组文章采集 `qserve-native` 与 `qserve-cpu-v2`，各保留开发和留出两组。两种来源按同一顺序排列。每组四个请求，历史长度 1、32、63、64。原生指使用原生算子生成第 0 层的 Q、K、V。页表和缓存历史仍由评测端构造。
3. 将两个采集目录传给 `build-workloads`。所有候选使用同一个目录和同一份种子文件。文章组和模型版本一并记录。相同文章上的两种投影有配对关系，不能当作独立文章。

## 如何运行

在仓库根目录设置 `PYTHONPATH=src`。按[H100 使用说明](hpc.md)确认空闲卡并设好 `CUDA_VISIBLE_DEVICES`。使用已经审核、打包的 KV4 Solution，结果写到仓库以外。以下 `OUT` 是一个新实验目录，`CPU_QKV` 和 `NATIVE_QKV` 是上一步的采集目录。

```bash
python -m qkbench.bench build-workloads --source "$CPU_QKV" --source "$NATIVE_QKV" \
  --out "$OUT/paired"
# 只在确定提交后执行一次，替换候选时复用同一个 seeds.json
python - <<'PY' > "$OUT/seeds.json"
from qkbench.bench.catalog import CATALOG, read_task
import json, secrets
_, cases = read_task(CATALOG / 'qserve_kv4')
print(json.dumps([100000 + secrets.randbelow(2**30) for _ in cases]))
PY
python validation/qserve/kv4_trial.py "$SOLUTION" "$OUT/paired" \
  "$OUT/seeds.json" "$OUT/diagnostic.jsonl"
```

## 如何读结果

先看 `state_equal`。每个请求只允许写入指定的 K、V 槽。评测端比较码、尺度、零点、其余字节，读取写回后的实际缓存，再独立计算下一步。两次复位若无法复现同样的输出和缓存，脚本会中止。

再看当前输出。报告的 `different` 是与高精度结果直接舍入至 FP16 后不同的元素数。`outside` 则与舍入前的高精度结果比较，统计超出 `atol + 0.001 × |参考值|` 的元素数和受影响请求数。这里试看 0.001、0.002、0.003 三档绝对容差。它们用于研究同一提交会怎样被判定，没有一档自动成为通过标准。只凭已知实现落在范围内，还不能断定真实错误会被检出。

## 怎样试验状态复位

仅对独立的工程试测，在命令末尾添加 `--probe-reset`。一次实验只使用一个原生开发批次时，脚本在该批次上验证以下顺序。不要在约定只反馈正确性的 Agent 会话中开启。运行前确保该程序已经审阅，结果有数值分歧的提交仍然保留复核标记。

```text
恢复缓存初态，输出填入 NaN
  → 按条件清理 L2 或不主动清理
  → 同步，开始 CUDA Event
  → 调用候选，包括接口转换和缓存写回
  → 结束 CUDA Event 并同步
  → 比对全部只读输入、输出和完整缓存
```

计时前先执行正常的两次检查，只有两次完全一致且缓存和读回均吻合的样本才进入复位试测。每次与该实现未计时的输出和写回状态逐字节核对。每种条件预热 10 次、采样 100 次。恢复、清理和验证不进计时区间。不主动清理时，恢复缓存本身会影响缓存驻留情况。工程试测只回答复位后是否可重复，不支持纯内核速度、服务吞吐或排名结论。
