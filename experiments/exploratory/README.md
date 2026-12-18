# Explorations and earlier studies

These studies informed task design and evaluation. Some never entered the milestone report. The [current results](../../reports/milestone/README.md) use a separate set of records. This page preserves the reasoning behind earlier alternatives.

| Study | What it investigated | Code and records |
|---|---|---|
| C1/C2 | W4 reconstruction, error policies and early model feedback | [GPU validation](../c2_gpu_validation/) · [Checker](../c2_checker/) · [Calibration](../c2_policy_calibration/) · [Precision](../c2_precision_review/) · [Pilot](../../reports/c2_pilot_v2.md) |
| FP8 | Activation rounding and candidate rules | [GPU](../fp8_gpu/) · [Rule validation](../fp8_rule_validation/) · [Findings](../../reports/fp8_rule_validation.md) |
| QServe R1–R2 | Layout, grouping, arithmetic and official baseline | [Upstream validation](../../docs/validation/) · [R2 report](../../reports/quantbench/r2.md) |
| QServe R3–R4 | Visibility of references, agent instructions and earlier selection | [R3](../../reports/quantbench/r3/results.md) · [R4 trajectory](../../reports/quantbench/r4/trajectory.md) |
| Early CPU experiments | Paired transformations and a simplified attention model | [Source and tables](cpu/) · [Check results](cpu/verify.py) |
| Workload research | SOL input sources, QServe weight statistics, preliminary generator designs | [Survey and evidence](../../docs/research/workload/integration.md) · [Current comparison](../../docs/quant-workload-comparison.md) |
| Shared activations | Capture, INT8/FP8 transformations and historical candidate replay | [Prototype](shared_source/) · [Llama analysis](llama/) · [Upstream validation](../../reports/qserve-reuse.md) |
| KV4 design | Packing, rotation, readback and a first CPU model | [Prototype](kv4/) · [Upstream validation](../../docs/kv4-validation.md) |
| KV4 acceptance | Cache equivalence, bounded code differences and reconstruction alternatives | [Acceptance](../../reports/kv4-acceptance.md) · [Reconstruction](../../reports/kv4-reconstruction.md) · [Joint check](../../reports/kv4-joint.md) |
| KIVI | CPU checks for two upstream PyTorch helpers | [Probe](kivi/kivi_cpu.py). No scored task. |
| Baselines | How adapter cost, memory traffic and parallelism affect comparisons | [Performance notes](../performance/README.md) |

## Working with old runs

- `python -m pytest -q experiments/exploratory/kv4/test_reference.py` checks the CPU prototype. The current one-step KV4 task has its own [tests](../../tests/test_kv4.py).
- `R4="$PWD" python experiments/exploratory/cpu/verify.py` checks the included CPU tables and earlier R4 ratios. The original model-dependent experiments use `WEIGHTS`.
- The shared-source tests use `R4` for the benchmark root, `WEIGHTS` for the prepared weight directory, `QBENCH_C2_ARCHIVE` for the earlier `pilot_v2` archive and `QBENCH_R4_OBSERVATIONS` for its separate R4 observations CSV. The small capture tests use the optional `capture` extra. `QBENCH_MODEL_ROOT` and `QBENCH_LLAMA_MODEL` point to authorized local model snapshots.
- Historical records may refer to private inputs, raw logs, local commit IDs or archived runtimes. Use the original data revision for those studies. Current templates and independent numerical tests live in [validation/qserve](../../validation/qserve/). The [development log](../../docs/LOG.md) records what changed.

## Frozen KV4 prototype

[reference.py](kv4/reference.py) is a historical snapshot for replay. Maintain the [active decoder oracle](../../src/qkbench/bench/kv4_oracle.py) in one place. The [research archive](https://github.com/yilin-610-c/quant-bench/tree/06088ae39b287656828eac1ce1b3f16e9d2df141/docs/research/workload/scratch) preserves early design drafts, audit scripts and inventory snapshots.
