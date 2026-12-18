# Correctness studies

[Agent submissions and review decisions](../agents/submissions/README.md) · [T2 rounding](../agents/submissions/swiglu/README.md) · [T3 incorrect and corrected attention](../agents/submissions/kv4/README.md)

| Task | Current acceptance rule | Evidence to review |
|---|---|---|
| [T1 policy](../../benchmark/qserve_gemm/policy.json) | FP16 comparison with an absolute term, relative tolerance, match ratio and error cap | [Five checks](../../reports/quantbench/checkers.md) · [Controlled variants](../../validation/qserve/compare_policies.py) |
| [T2 policy](../../benchmark/qserve_swiglu/policy.json) | Check per-row scales and the allowed integer interval at each position | [Rounding code](../../src/qkbench/bench/swiglu.py) · [36 affected development rows](../../reports/milestone/rounding.csv) |
| [T3 policy](../../benchmark/qserve_kv4/policy.json) | Require the attention output and a valid one-step cache transition | [Joint checker](../../src/qkbench/bench/kv4_joint.py) · [Decision history](../../reports/kv4-joint.md) |

T1 uses deliberately faulty variants. All five methods identified each faulty implementation on at least one input. The observed call-level differences expose trade-offs. The prototype still uses its versioned SOL-style policy.

T2 and T3 use actual submissions. Strict equality rejected all 14 comparable T2 submissions. The observed code changes were consistent with the allowed rounding intervals. A T3 submission wrote the correct cache yet counted denominator terms 32 times. The joint check rejected it. These cases do not estimate the false-acceptance rate on new error types.

[Archived audit operators](audit/) inspect submissions and recompute rows. [KV4 replay scripts](kv4/) revisit alternative write paths. Run historical operators only with the matching external `checker-audit` or `kv4-joint-v1` layout. The [original audit](../../reports/checker-audit.md), [reconstruction study](../../reports/kv4-reconstruction.md) and [current decision](../../docs/kv4-joint.md) have different scopes.
