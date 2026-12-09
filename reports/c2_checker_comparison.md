# T09　C2 checker 的影子对比

**研究问题。** 对相同的 FP32 输出，更换验收规则会改变哪些判定？P0 调用官方逐元素 2 ULP checker。P1 要求每个元素满足 `|Y−Y*| ≤ 0.01 + 0.01|Y*|`，P2 要求每次调用至少 99% 的元素满足同一式子。P1/P2 均为迁移到 C2 的对照。三者均检查输出形状、类型及有限性，一个候选须通过该集的全部调用。

**历史分母。** 每个 run 有 8 轮。按逐例反馈，dev 25/25 有 **41/48 轮、30/37 份唯一源码**；两个性能输入同时通过有 **39/48 轮、28/37 份源码**。DeepSeek 第 3 次的第 2、3 轮均通过 dev 和 M=1，仅 M=64 数值失败。六个最终候选各自通过历史 hidden 8/8。T04 另有 9 轮（编译失败 1、数值失败 3、代码提取失败 4、模型错误 1），未纳入下表。已排除作废运行、其他基础设施中断的运行及连通性测试。

| 历史记录（各组内按运行时间排序） | 唯一源码 / 重复轮 | dev 25/25 轮 | 性能 M=1 / M=64 通过轮 | 最终轮 / hidden |
|---|---:|---:|---:|---|
| DeepSeek 1 / 2 / 3 | 8/0、8/0、8/0 | 7、4、7 | 7/7、4/4、7/5 | 7、8、8；各 8/8 |
| Luna 1 / 2 / 3 | 4/4、5/3、4/4 | 7、8、8 | 7/7、8/8、8/8 | 1、3、7；各 8/8 |

**输入与复现。** A 为官方 dev 25 例，含 29 次调用。37 份源码经 Session 直接重放，925 个逐例判定（含失败类别）与历史一致。R 为纯随机输入；D 增加密集半整数、amax 边界、零行、subnormal、跨组及 M/N 尾部、部分和抵消与激活缓冲复用。两集的每个形状与调用数相同，均为 6 例、8 次调用、18,560 个激活元素和 629 个输出元素。稳定性复用 R 的输入家族及规模，以 5 个种子比较同一源码。C 使用独立种子和部分新形状，仅在 A/R/D 结果落盘后打开。

**保存候选。** 各单元格依次为接受 / 数值拒绝 / 无有效完整输出的唯一源码数。**单向分歧率**的分子是 P0 接受且该策略拒绝的源码数，分母是同集 P0 接受的源码数。每个主集的 0/30 均只度量这个方向，不能解读为三策总体一致率。这个定义不预设 P0 绝对正确。

| 输入集 | P0 | P1 | P2 | 单向分歧率 P1、P2 |
| --- | ---: | ---: | ---: | ---: |
| A | 30 / 2 / 5 | 30 / 2 / 5 | 30 / 2 / 5 | 0/30、0/30 |
| R | 30 / 2 / 5 | 30 / 2 / 5 | 30 / 2 / 5 | 0/30、0/30 |
| D | 30 / 2 / 5 | 30 / 2 / 5 | 30 / 2 / 5 | 0/30、0/30 |
| C | 30 / 2 / 5 | 30 / 2 / 5 | 30 / 2 / 5 | 0/30、0/30 |

## 已触发 mutant 的漏检（冻结主结果）

主表取自冻结提交 `15b5e23` 的 `development/mutants.csv` 和 `confirmation/mutants.csv`。分母是经指定见证验证、且在该输入调用上输出确实改变的 mutant–调用对。每格为 P0 / P1 / P2 接受数，括号中为共同分母。相同激活的复用调用按实际出现次数计数。

| 变体 | A | R | D | C |
| --- | ---: | ---: | ---: | ---: |
| M1 倒数乘 | 0 / 0 / 0（1） | 0 / 0 / 0（1） | 0 / 0 / 0（1） | 0 / 0 / 0（1） |
| M2 部分和提前转 FP32 | 未触发 | 未触发 | 0 / 1 / 1（1） | 0 / 1 / 1（1） |
| M3 半整数远离零 | 0 / 0 / 0（1） | 未触发 | 0 / 0 / 0（1） | 0 / 0 / 0（1） |
| M4 零行 scale 写 0 | 排除 | 排除 | 排除 | 排除 |
| M5 漏乘外 scale | 0 / 0 / 0（22） | 0 / 0 / 0（8） | 0 / 0 / 0（8） | 0 / 0 / 0（8） |
| 合计 | 0 / 0 / 0（24） | 0 / 0 / 0（9） | 0 / 1 / 1（11） | 0 / 1 / 1（11） |

**四集合计，P0 漏检 0/55，P1、P2 各漏检 2/55（3.64%）。** 两次都来自 M2 的部分和提前转 FP32，在 D、C 各出现一次。D 的抵消例中，一个元素的参考值为 18.867067，M2 输出 18.875807，超过 2 ULP，仍落在迁移容差内。等预算的 R 没有触发 M2 或 M3。M4 的零行 scale 违反合同，但在指定见证上最终 Y 仍为零，故四集均从漏检分母排除。

### 补充分析：RN32(127/amax) 重算

审计只改变 M1 乘数的求法。冻结脚本使用 PyTorch 标量表达式 `127 / tensor`；审计用一次 FP32 除法计算 `RN32(127/amax)`。仅在 R 第 4 例第 1 次调用中，两条路径在受影响的两行上各产生 **1 ULP 的 FP32 乘数差异**，使两个位置的 A8 code 均从 −63 变为 −64。两条路径的最终 Y 均与 reference 不同，冻结写法被三策拒绝，一次除法写法被 P1、P2 接受。指定见证及 A/D/C 的全部调用，两条路径的 A8 code 一致。

| 审计范围 | P0 漏检 / 已触发 | P1 漏检 / 已触发 | P2 漏检 / 已触发 |
|---|---:|---:|---:|
| R · M1 | 0/1 | 1/1 | 1/1 |
| R 合计 | 0/9 | 1/9 | 1/9 |
| 四集合计 | 0/55 | 3/55 | 3/55 |

P1、P2 的主结果均为冻结的 **2/55**。审计表的 **3/55（5.45%）** 仅表示同一 mutant 对另一种算术写法的敏感性，不替代主结果。审计表和变动的 Y 保存在 `m1_audit/`。

## 标签与五种子稳定性

A 中带 `zero_row` 标签的用例分别被 P0/P1/P2 拒绝于 2/2/0 份源码；同一用例可有多个标签，不能据此归因于零行本身。D、C 中 `a8_tie` 和 `group_boundary` 各有 2 份源码被三种规则拒绝，`subnormal`、`zero_row`、`activation_reuse` 均为 0。R 无定向 tie、subnormal、零行用例。

固定输入家族与规模，仅更换种子。各格按“接受 / 数值拒绝 / 无有效完整输出”的顺序计唯一源码数。

| 随机种子组 | P0 | P1 | P2 |
|---|---:|---:|---:|
| R | 30 / 2 / 5 | 30 / 2 / 5 | 30 / 2 / 5 |
| S1 | 30 / 2 / 5 | 32 / 0 / 5 | 32 / 0 / 5 |
| S2 | 30 / 2 / 5 | 30 / 2 / 5 | 32 / 0 / 5 |
| S3、S4（各自） | 30 / 2 / 5 | 30 / 2 / 5 | 30 / 2 / 5 |

按 `manifest.json` 和源码 SHA-256 核对，这两份源码来自 DeepSeek 第 2 次运行（`20261104T115318-d4516195`）的第 3 轮（`d9c58ca6446b`）和第 4 轮（`d447060a87ce`）。P0 在五个种子上均拒绝两份源码。S1 上 P1、P2 各多接受这 2 份；S2 上仅 P2 多接受这 2 份。这是特定输入上的实际放宽，方向与上文的单向分歧率相反。对每份源码，P1 仅在 S1 通过（1/5），P2 在 S1、S2 通过（2/5）。

**适用范围与证据。** 六个最终候选在 C 上均获三策接受。四个主集若按历史轮次加权，每策均为接受 41、数值拒绝 2、执行失败 5。后者为编译失败 2、运行失败 3；历史 9 个失败轮的来源均记为 candidate。观察到的差异集中在定向变体、部分标签和随机种子，无法据此推断三种规则对其他实现的优劣。

H100 80GB HBM3 物理卡 2，驱动 595.58.03、torch 2.8.0、Triton 3.4.0、NumPy 1.26.4。北京时间 2026-12-08 19:06:42.831–19:41:44.843，共 35 分 2.012 秒，单源码累计最长 240.01 秒。C 在 A/R/D 表生成后于 19:30:40.488 打开一次，脚本提交 `15b5e23`。原始输入、答案、Y、清单和逐轮记录在 `artifacts/c2_checker/`；`development/` 与 `confirmation/` 下的 CSV 列出逐策略、逐 tag、逐 mutant 和最终候选结果。

<details>
<summary>从归档 CSV 和 manifest 复算主表、补充表及逐种子结论（在本工作树根目录运行）</summary>

```bash
(cd artifacts/c2_checker && python - <<'PY'
import csv, hashlib, json
from pathlib import Path

def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))

for label, files in [('冻结', ['development/mutants.csv', 'confirmation/mutants.csv']),
                     ('补充', ['m1_audit/mutants.csv'])]:
    data = [r for f in files for r in rows(f)]
    for suite in ('A', 'R', 'D', 'C', '全部'):
        subset = [r for r in data if suite == '全部' or r['suite'] == suite]
        counts = []
        for p in ('P0', 'P1', 'P2'):
            selected = [r for r in subset if r['policy'] == p]
            counts.append(f"{sum(int(r['misses']) for r in selected)}/{sum(int(r['triggered']) for r in selected)}")
        print(label, suite, *counts)

with open('manifest.json') as f:
    runs = json.load(f)['runs']
history = [r for run in runs for r in run['rounds']]
print('历史轮次 / dev 全过 / 两性能输入全过', len(history),
      sum(r['dev_25'] for r in history), sum(r['workloads'] == ['PASS','PASS'] for r in history))
second = sorted((r for r in runs if r['model'] == 'DeepSeek'), key=lambda r: r['id'])[1]
for r in second['rounds']:
    if r['round'] in (3, 4):
        sha = r['sha256']
        assert hashlib.sha256(Path('sources', sha + '.py').read_bytes()).hexdigest() == sha
        for s in rows('development/stability.csv'):
            if s['sha256'] == sha:
                accepted = [k for k in ('R','S1','S2','S3','S4') if s[k] == 'accept']
                print(second['id'], r['round'], sha[:12], s['policy'], accepted)
PY
)
```

</details>
