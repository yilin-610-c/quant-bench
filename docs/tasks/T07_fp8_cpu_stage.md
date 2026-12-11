# T07 FP8 新题 CPU 阶段

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：2–3 天　**分支**：`feat/fp8-quant-task`（从 `docs/research-notes` 开出）　**依赖**：FP8 题卡 v3、合同 v0.1　**状态**：第 1 步已完成（2026-12-06），待用户审阅；验收记录见 [LOG](../LOG.md)

## 0. 第 0 步结论（用户已批准）

1. 采用**可选多输出**：`static_spec` 增加可选的 `outputs` 与 `input_dtypes`；没有这些字段时，旧单输出 ABI 与文件格式逐行为不变。
2. BF16 用 **FP32 载荷**传输（承载精确 BF16 值），worker 在计时前还原为 BF16；uint16 原始位仅作备选，不在本任务。
3. **复用现有 failure_category**（`wrong_shape_dtype` / `nonfinite` / `numerical_mismatch`），输出级详情放进 `error_locations.outputs`；**不新增类别**。
4. **包含 batch 的 CPU 适配**（容器、捕获、时序），但本轮**不开放** FP8 的 GPU 测量、性能/SOL、agent 实验。
5. `ml_dtypes` 固定 **0.5.4**，写入 `pyproject.toml` 与 CPU CI，并在结果环境中记录其版本。
6. 旧 C1/C2 的 ABI、checker、计时、反馈、缓存与历史结果必须保持；完整 CPU 回归通过。

## 1. 背景与权威文档

- [合同 `contracts/fp8_quant_semantic_contract_v0.1.md`](../../contracts/fp8_quant_semantic_contract_v0.1.md)（语义 authority，**不得修改**）
- [题卡 v3](../design/fp8_quant_task_card_draft.md)（§5 精度附录、§7 见证）
- [数值核验报告](../../reports/fp8_rule_validation.md)

## 2. ABI 设计（必须按此实现）

### 2.1 `static_spec` 扩展（只对声明了字段的任务生效）

```json
{
  "task_id": "fp8_quant",
  "M": 64, "K": 4096,
  "input_dtypes": {"X": "bfloat16"},
  "outputs": [
    {"name": "codes",  "shape": [64, 4096], "dtype": "uint8"},
    {"name": "scales", "shape": [64, 32],   "dtype": "float32"}
  ]
}
```

- 无 `outputs`：候选第三个参数仍是单个 Tensor；序列化仍是 `output.npy` / `outputs.npz` 的旧 key（`str(i)`）。
- 有 `outputs`：候选第三个参数是 `dict[str, Tensor]`，按名字取缓冲；序列化为 `outputs.npz`，单次 key 为输出名，batch key 为 `i/name`；父进程返回 dict（单次）或 `list[dict]`（batch）。
- 输出缓冲归 harness 所有，候选原地写入；返回的 dict 被忽略。若候选替换/删除字段，属于候选 ABI 违约，报 `wrong_shape_dtype`，不得变成 sklearn 式 infrastructure 错误。

### 2.2 BF16 输入

- 父进程（fixtures）生成 BF16 值后**精确扩宽**为 float32 放入 `Case.inputs`；不得发送未量化的任意 FP32。
- worker 首次按 `input_dtypes` 分配 BF16 缓冲；每次加载 float32 后在**计时外**转换/`copy_` 到同一缓冲；`input_identities` 记录 BF16 缓冲的 `data_ptr`（不是 staging）。
- `snapshot()` 对 BF16 tensor 用 **uint16 原始位**哈希（`.view(torch.uint16)`），并包含逻辑 dtype/shape；旧 dtype 分支保持不变。
- batch 使用同一解码规则；父端负责合法域检查（有限、BF16 可表示）。

### 2.3 输出初始化与哨兵

- `codes`（uint8）用 **255（0xFF）** 初始化：E4M3FN 的 NaN 编码只有 `0x7F` 与 `0xFF`，合法输出不可能是它们；不能用 0x00/0x80（两种零都合法）。
- `scales`（float32）继续用 NaN 初始化。
- 不得用 `torch.full(..., nan, dtype=uint8)`（会抛 RuntimeError）。

### 2.4 捕获与 stream_escape

- `Timer.batch` 对 dict 输出逐字段 `empty_like`/`copy_`；事件数量、first_run、warmup、sample、flush/sync 顺序不变；捕获仍在 stop 之后、同步之前。
- `worker.batch` 的 stream_escape 逐字段判断：codes 的 early 中出现 255，或 early/final 字节不同；scales 的 early 出现 NaN，或 early/final 位模式不同。任一成立即标记。注意 `np.isnan(uint8)` 恒为 False，不能用于 codes。
- 旧路径的判据原样保留。

### 2.5 检查与错误类别

- `Task.check(output, expected, case)` 接收同构结构；FP8 的 expected 为 `{"codes": uint8, "scales": float32}`。
- 比较：codes 比 uint8 位；scales 比 float32 的 uint32 位模式。**不得**走 2/4-ULP 或 `perf_reference_only` 旁路；FP8 在 `case.performance` 为真时应明确报错或拒绝，不能静默走宽松比较。
- 先查结构（dict/字段/shape/dtype），再查非有限（codes 为 0x7F/0xFF、scales 为 NaN/Inf），最后比位；优先级：结构 → 非有限 → 位不一致。
- 报告字段：顶层 `passed/failure_category`；`max_ulps`/`max_absolute_error` 为 null；`error_locations.outputs.<name>` 记录 `count`、`first.index`、`expected/actual`（codes 用整数与 `0x..`；scales 用 `0x........` 位串）。JSON 不得含原生 NaN/Inf（`allow_nan=False`）。
- `error_locations` 的旧函数与 C1/C2 输出结构保持不变。

## 3. 允许修改的文件

| 文件 | 允许的改动 |
|---|---|
| `src/qkbench/harness/worker.py` | `snapshot` 的 BF16 分支；`run/batch` 的输入 dtype、输出分配、哨兵、序列化、逐字段捕获与 escape |
| `src/qkbench/harness/sandbox.py` | `Session.prepare/call/batch` 保存/重置输出模式，按 `static_spec` 读取（不靠文件存在性猜测），dict 输出还原 |
| `src/qkbench/harness/timing.py` | `Timer.batch` 对 dict 逐字段分配/复制；时序不变 |
| `src/qkbench/harness/evaluate.py` | `run_case` 的输出元数据与 dict 分派；batch 旁路护栏；`--task fp8_quant` 注册 |
| `src/qkbench/tasks/base.py` | `Case.expected/exact_expected` 允许 ndarray 或命名 ndarray dict；`Task.check` 注释 |
| `src/qkbench/tasks/fp8_quant/*`（新增） | spec/reference/oracle/fixtures/task |
| `src/qkbench/baselines/fp8_quant/*`（新增） | 仅 CPU 冒烟用的 NumPy solution（不得 import reference/oracle/expectations） |
| `tests/test_fp8_quant.py`（新增）与必要的 harness 回归测试 | 语义、ABI、batch、回归 |
| `pyproject.toml`、`.github/workflows/cpu.yml` | 声明/安装 `ml_dtypes==0.5.4` |
| `src/qkbench/harness/environment.py` | 结果环境记录 ml_dtypes 版本（仅新增字段） |
| `docs/PLAN.md` 第 7 节、`docs/LOG.md` | 状态更新与一条记录 |

若新增 worker 公共辅助模块，必须在 `sandbox.Session.__enter__` 的 runtime 复制白名单登记；为控制改动，优先把逻辑留在现有文件内。

## 4. 禁止修改

- `contracts/fp8_quant_semantic_contract_v0.1.md` 的语义（发现矛盾先停下报告）。
- C1/C2 的合同、reference、oracle、checker、fixtures、performance 缓存、hidden 集与历史结果；`tasks/c1c2/*` 除必要时不动。
- `harness/check.py`、`harness/feedback.py`、`harness/failures.py` 的函数体（复用现有类别即可；不动白名单）。
- agent 协议、prompt、轮数/时限、反馈档位、hidden 使用规则；`agent/*` 不改。
- 计时口径、GPU 调度、audit 规则。

## 5. 交付物

1. 一个 PR（从 `docs/research-notes` 开出，base 为 main 前先确认依赖；新增/修改代码尽量 ≤600 行，超出需说明）。
2. `src/qkbench/tasks/fp8_quant/` 与 `tests/test_fp8_quant.py`：reference、独立 oracle、fixtures、checker、task 注册。
3. ABI 扩展与 batch CPU 适配，旧路径逐行为不变。
4. `ml_dtypes==0.5.4` 的依赖声明与 CI 安装；环境记录新增字段。
5. `docs/LOG.md` 一条；`docs/PLAN.md` 第 7 节状态更新。
6. 第 1 步结束时报告：改动文件清单、测试计数、C1/C2 未变的证据、遗留问题。

## 6. 验收标准

- **语义**：reference 与独立 oracle 在全部 dev/hidden 用例上逐位一致；六类 mutation 全部被拒（规则 A、平局全上、平局全下、零组 scale=1、极小组清零、抹去负零）；见证编码与合同一致（`0x38/0x3a/0xb8/0xba`、`0x00/0x80`、`0x48`）。
- **ABI**：单次与 batch 的两字段往返完整；仅 codes 错、仅 scales 错、两者都错、漏写（255/NaN）、缺 key、错 dtype/shape 各自得到正确类别；BF16 输入在单次与 batch 中 dtype 一致；`X0→X1→X0` 的同地址行为保持；snapshot 能看见 BF16 的 ±0 与最低位变化。
- **回归**：完整 `pytest -q` 通过；C1/C2 的结果结构、判定与缓存行为不变（相关测试不改断言）；`tools/check_repository.py` 通过；`--task fp8_quant --split dev --device cpu --no-timing` 冒烟通过。
- **边界**：全程 CPU；无 GPU 调用、无付费 API；未进入第 2 步。

## 7. 依赖与版本

- 固定 `ml_dtypes==0.5.4`（与核验报告一致）。CPU CI 目前固定 numpy 1.26.4、torch 2.11.0、pytest 9.0.2，需同步安装 ml_dtypes 0.5.4。
- 记录环境：Python、torch、numpy、ml_dtypes（新增）、pytest；结果 JSON 中新增字段不得破坏既有消费者。

## 8. 范围外

- FP8 的 GPU kernel、性能测量、SOL、baseline 性能对比、agent 题面与实验、hidden 使用规则。
- 合同语义的修订、失败类别的新增、反馈档位的改动。

## 9. 停止与上报条件

- 发现合同语义矛盾、或必须扩大修改范围（含改 `check.py`/`feedback.py`/`failures.py`/`agent/*`）、或 C1/C2 回归无法保持时，**停下报告**，不要自行扩权。
- 若 PR 明显超过 600 行，先报告拆分方案。
