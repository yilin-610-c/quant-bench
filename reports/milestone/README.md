# Milestone evidence

Run `python experiments/reproduce.py` from the project root. It recomputes the reported comparisons from small, de-identified tables. GPU timings and individual checker decisions are observations from the original runs. The script uses no model calls or private tensors.

## What was evaluated?

| QServe task | Checks per split | Timed subset | Selected kernels in timing table | Cold L2 | Warm |
|---|---:|---:|---:|---:|---:|
| T1 · W4A8 GEMM | 16 | 9 | 3 | 0.27–0.37× | 0.28–0.33× |
| T2 · SwiGLU + A8 | 12 | 9 | 2 | 1.42–1.50× | 1.25–1.27× |
| T3 · KV4 decode | 10 | 5 | 3 | 0.84–1.29× | 0.97–1.34× |

Each range spans selected DeepSeek Flash implementations. A ratio of one matches the adapted upstream implementation under this task's interface. One T2 session is excluded because a packaging failure affected selection. T3 uses the follow-up adapter, now the `gpu-v1` default. The [paired measurements](kv4-measurements.csv) support independent checks of [case medians](kv4-cases.csv) and [round summaries](kv4-rounds.csv). These kernel measurements say nothing about end-to-end model speedup.

## What changed the verdict?

- **Workload size.** Across T1's three projections at 1 and 32 tokens, A led B by geometric mean speedup (0.468× vs 0.368×). Adding 256 tokens reversed the order (0.305× vs 0.370×). [Projection table](T1-by-projection.csv).
- **Numerical rules.** On the same T2 development cases, none of the 14 comparable submissions matched the reference exactly. All 14 met the per-position rounding rule. The [38 differences](code-differences.csv) span [36 rows](rounding.csv). Independent recomputation supported the changes. [T1 fault study](../quantbench/checkers.md).
- **State and output.** A T3 submission wrote the right bytes but produced incorrect attention on ten cases. Each was checked on two inputs. [Cache and output observations](kv4-checks.csv).
- **Cache conditions.** T2's baseline benefited more from warm data than either submission. [Per-case comparison](T2-cache.csv).

## Evidence map

| Source | Included records | Scope |
|---|---|---|
| Agent audit | [48 source files](../../experiments/agents/submissions/README.md) · [Attempts](attempts.csv) · [Selections](selection.csv) | 18 sessions, 54 attempts, 42 comparable outputs, 17 selections. Seven earlier records are excluded from these counts. Each T2 row or code in the linked tables is from the main development audit. |
| Input generation | [Scenarios](scenarios.csv) · [Reference counts](reference-counts.json) · [SmolLM2](smol-inputs.csv) · [Paired validation](pairs.csv) | 38 configurations per split, including 15 correctness-only cases. Ten of 12 reuse pairs exactly matched upstream. All 12 met the rounding criteria. |
| T1/T2 H100 | [Case medians](gpu-cases.csv) · [T1 labels](T1-aggregation.csv) | A = R2-S4, B = R3-S1, C = R1-S3. R denotes an independent start and S the attempt. `ideal_us` is an exploratory hardware estimate. |
| T3 retiming | [Rounds](kv4-rounds.csv) · [Cases](kv4-cases.csv) | Fixed candidates against the updated adapter. Per-case summaries are descriptive. Aggregate paired ratios within each round before taking the median across rounds. |

The timing records use NVIDIA H100 80GB HBM3, CUDA 12.8, PyTorch 2.8.0+cu128 and Triton 3.4.0. The two original local evaluator snapshots were `f0e298a` (T1/T2) and `5edcbe8` (T3 replay). The upstream OmniServe revision was `02b2925`. The [measurement protocol](../../experiments/performance/README.md) describes the 10 warm-ups, 100 event-timed measurements and aggregation. [Agent selection](../../experiments/agents/README.md) explains why the pilot does not support a model leaderboard.
