# T07 FP8 新题 CPU 阶段

**预计**：2–3 天　**分支**：`feat/fp8-quant-task`（从包含合同的分支开出）　**依赖**：FP8 题卡 v3、合同 v0.1　**状态**：待用户批准后启动

## 背景

FP8 激活量化题的方向与规则已由用户批准（2026-12-05）。权威规格：

- [合同 `contracts/fp8_quant_semantic_contract_v0.1.md`](../../contracts/fp8_quant_semantic_contract_v0.1.md)（语义 authority）
- [题卡 v3](../design/fp8_quant_task_card_draft.md)（§5 精度附录、§7 见证表）
- [数值核验报告](../../reports/fp8_rule_validation.md)（CPU 证据）

本任务只做 **CPU 阶段**：reference、独立 oracle、fixtures、checker 测试与 CLI 接通。不测 GPU、不测性能、不写 baseline kernel。

## 第 0 步：ABI 核对（只读，先停下报告）

现有 harness 的候选接口是 `run(ctx, values, out)`，每次调用一个输出数组（见 `src/qkbench/harness/worker.py`）。FP8 题需要**两个输出**：`codes`(uint8) 与 `scales`(float32)。

请先只读检查 `worker.py`、`evaluate.py`、`tasks/base.py`，然后给出**一个**最小改动方案，二选一并说明理由：

- **A. 扩展多输出**：让 `run` 接收/返回两个输出缓冲（或一个 `outputs` dict），改动集中在 worker 与 check 的调用点。
- **B. 两次调用**：把 codes 与 scales 作为两次独立调用（复用现有单输出 ABI，不改 harness）。

**做完第 0 步就停下**，把方案、改动文件和影响面报告给用户；确认后再进入第 1 步。

## 第 1 步：实现（仅 CPU，不调用真实 API、不连接 H100）

### 允许修改

- 新增 `src/qkbench/tasks/fp8_quant/`：`spec.py`（常量与输入校验）、`reference.py`、`oracle.py`、`fixtures.py`、`task.py`、`__init__.py`。
- 新增 `tests/test_fp8_quant.py`。
- `src/qkbench/harness/evaluate.py` 的 `--task` 选项与分派；若第 0 步选择 A，另改 `worker.py` 的最小调用点。
- 新增一个 NumPy 参考 solution（仅用于 CLI 冒烟），放在 `src/qkbench/baselines/fp8_quant/`。
- 文档：本任务书的状态更新、`docs/PLAN.md` 第 7 节任务表。

### 禁止修改

- `contracts/fp8_quant_semantic_contract_v0.1.md` 的任何语义（发现矛盾先报告）。
- C1/C2 的合同、reference、oracle、checker、fixtures、hidden 集与历史结果。
- 现有 agent/评测协议、计时口径、反馈档位。

### 实现要求

1. **reference**：按合同 §5–§6 实现；`ml_dtypes.float8_e4m3fn` 转换；转换前断言 `|q| ≤ 448`（ml_dtypes 默认不饱和，不得依赖饱和）。
2. **oracle**：按 E4M3FN 的符号/指数/尾数公式生成解码表，用整数方法定 RNE；**不得**调用 reference 或 ml_dtypes 生成期望值。
3. **fixtures**：
   - 见证：amax=400/448（A≠B）、450（对照）；`1.0625/1.1875/±` 的 RNE 见证；`±2^-10` 的零 tie；amax=2^-20 的极小组；全零行与 ±0。
   - 形状：M∈{1,16,64,256}、K∈{128,256,512,1024,4096,8192}；尾部 K=100/200。
   - dev 与 hidden 使用不同 seed；hidden 至少包含未见过的 shape 组合。
4. **checker**：codes 与 scales 逐位比较；错误报告给出首个不一致的位置与期望/实际编码。
5. **mutation 对照**（测试里实现错误的规则变体，checker 必须拒绝）：规则 A 代替 B、平局一律向上、一律向下、零组 scale=1、极小组清零、抹去负零。

## 交付物

1. 一个不超过 600 行的 PR（删除不计），描述含第 0 步的 ABI 结论。
2. `pytest tests/test_fp8_quant.py -v` 通过；reference 与 oracle 在全部 dev/hidden 用例上逐位一致。
3. CLI 冒烟：`python -m qkbench.harness.evaluate --task fp8_quant --solution <reference solution> --split dev --device cpu --no-timing` 通过。
4. 完整 CPU 回归 `pytest -q` 与 `tools/check_repository.py` 通过。
5. 在 `docs/LOG.md` 记一条；合同/题卡只在发现矛盾时提出，不自行修改。

## 验收标准

- reference 与独立 oracle 逐位一致；六个 mutation 全部被拒绝。
- 见证的期望编码与合同 §10 一致（`0x38/0x3a/0xb8/0xba`、`0x00/0x80`、`0x48`）。
- 未改动 C1/C2 的任何文件；完整 CPU 测试通过。
- 全程 CPU；无 GPU、无付费 API。

## 资源边界与后续

- 本任务不产生性能数字；GPU 语义验证、baseline kernel、SOL 口径与 agent 实验都需要用户另行授权。
- 若第 0 步发现双输出会波及 agent 评测协议，先停下报告，不在本任务里顺带改协议。
