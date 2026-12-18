# Performance studies

[Milestone results](../../reports/milestone/README.md) · [Per-case T1/T2 times](../../reports/milestone/gpu-cases.csv) · [KV4 replay rounds](../../reports/milestone/kv4-rounds.csv)

One call begins with task-format inputs ready on the GPU. Timing includes conversions and allocations performed inside that call. For stateful attention, restore the starting cache before each call and verify the output and cache outside the timing interval. A CUDA event pair records elapsed time on the default stream. Cold L2 explicitly evicts data before each measurement. Warm omits that step. Each condition uses 10 warm-ups and 100 measurements per case.

**Recompute published comparisons.** Run `python experiments/reproduce.py` from the root. Speedup is the adapted upstream median latency divided by the candidate median on the same input. We use the geometric mean of ratios within each task. Summed medians in the T1 study estimate a sequence with one call per case. The two statistics answer different questions.

## Where the programs live

| Program | Role | Required inputs |
|---|---|---|
| [Recompute](recompute.py) | Recover the initial pilot and check original selections | External run archive with `corpus-2/` and `performance-p0/` |
| [Baseline audit](baseline_audit/) · [profiling](profiling/) | Source, dispatch and trace analysis | Historical checkout, original measurements and profiling records |
| [Adapter builder](adapter/build.py) | Replace the original KV4 binding in an existing OmniServe solution | Original baseline package for revision `02b2925` |
| [Replay comparison](followup/comparison.py) · [equivalence checks](followup/proof.py) | Compare three fixed submissions with the updated adapter | Follow-up archive with paired GPU records |
| [Hardware estimate](followup/hardware.py) · [model tests](followup/test_models.py) | Bound T1/T2 latency using H100 bandwidth and throughput assumptions | Device profile, workload sizes and archived times |

The first round of T3 timings used a different adapter. Use `updated_div_this` from the follow-up for the report. For each session, compute one ratio per round across five cases and report the median of three paired rounds. New KV4 baselines default to [gpu-v1](../../benchmark/solutions/kv4_gpu_v1/). The [operator guide](../../src/qkbench/agent/qserve/README.md) covers both splits. Use `--adapter original` only for the initial pilot. The [120 paired measurements](../../reports/milestone/kv4-measurements.csv) retain the time for each program, scenario, cache condition and round used in the report. The model-based T1/T2 estimates are diagnostic. Small inputs are sensitive to the assumed parallelism.

## Operator reproduction

Use a private working copy of the archive. Never overwrite original results. The following offline commands assume `W` points to that copy and `OUT` is an unused output path. Run them from the repository root after an editable installation.

```bash
PYTHONPATH=. python experiments/performance/recompute.py "$W" "$OUT"
python experiments/performance/adapter/build.py "$W/performance-p0/inputs/0.json" "$OUT/adapter.json"
cmp "$OUT/adapter.json" "$W/performance-followup/inputs/4.json"
```

For the later measurements, put the scripts from `followup/` beside the records in the working copy's `performance-followup/`. Keep the sibling directories `performance-analysis/`, `performance-p0/` and `baseline-audit/`. Run `hardware.py`, `comparison.py`, `proof.py` and `python -m pytest -q test_models.py` there. The figures and tables produced by the first pilot and follow-up use separate baselines. Run profiling code only with the archived trace layout.
