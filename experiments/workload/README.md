# Workload construction and reuse

[Scenario inventory](../../reports/milestone/scenarios.csv) · [Input generation](../../docs/corpus-2.md) · [Capture protocol](../../docs/captured-workloads.md)

| Task | Timed configurations | Additional checks |
|---|---|---|
| T1 | QKV, output and down projections at 1, 32 and 256 rows | 7 |
| T2 | 3 hidden widths at 1, 32 and 256 rows | 3 |
| T3 | 5 request batches with uniform and mixed histories | 5 |

The evaluator prepares each task's inputs before comparing submissions. A T2 submission never supplies T1's data. A trusted transformation can reuse paired activations for compatible tasks. Only the single-row T1-13 and T2-09 directly share this source in the scored suite. The wider reuse study generated additional pairs outside that suite.

- **Source distribution.** [48 SmolLM2 records](../../reports/milestone/smol-inputs.csv) include development and held-out prefill and decode cases. The figure uses the medians of four held-out prefill records per layer. Distribution and pairing change together.
- **Reuse.** [Twelve pairs](../../reports/milestone/pairs.csv) combine four source documents with three sizes. [Generator](../../validation/qserve/reuse_layer0.py) · [Results](../../reports/qserve-reuse.md) · [CPU archive check](verify.py). The last script expects a disposable copy of the `reuse-layer0` directory with `final-cpu.json`, `h100.json` and `effect.json`.
- **Broader coverage.** The [cross-format prototype](../exploratory/shared_source/) derives INT8 and FP8 inputs. The [SOL inventory](../../docs/quant-workload-comparison.md) records a pinned comparison of external input-generation policies.

[Generation code](../../src/qkbench/bench/workloads.py) · [Source capture](../../src/qkbench/bench/collect.py) · [Scenario selection](../../src/qkbench/bench/suite.py)

## Layer 0 weight audit

The [statistics script](weight_stats/compute_qserve_stats.py) reads the external layer and its manifests. The [saved summary](weight_stats/qserve_real_weight_stats.json) contains the derived statistics. See the [integration notes](../../docs/research/workload/integration.md) for which findings informed the suite.
