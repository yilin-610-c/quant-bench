# How an agent submission reaches the benchmark

[Browse the 48 evaluated source files](submissions/README.md) by task, model and round. The [index](submissions/index.csv) separates historical selection, numerical review and failures before comparison.

For a new run, start in [the QServe operator guide](../../src/qkbench/agent/qserve/README.md). Candidate code is stored in each external session's `sN/solution.json` under `sources`. The `solution.py` files in [examples](../../examples/quantbench/README.md) are submission templates.

For an optional check of the historical tables run `python experiments/agents/replay.py` from the repository root. The script uses the development table to recover each historical selection. It compares the result with the saved choice. No API, credentials, GPU or model weights are required.

```mermaid
flowchart LR
    P[Public task package] --> A[Coding agent]
    A --> C[Candidate execution]
    D[Development inputs] --> C
    D --> O[Independent oracle]
    C --> K[Task checker]
    O --> K
    K -->|eligible| T[Cold L2 timing]
    K -->|diagnostics| F[Public feedback]
    T --> F
    F -->|budget remains| A
    T -->|select by development latency| L[Lock one candidate]
    L --> H[Held-out evaluation]
    I[Private inputs] --> H
```

The agent receives public material and a summary of its development attempts. The evaluator keeps test tensors, expected results and held-out records private. A session with no eligible submission ends without a selection. A failed private test does not trigger a replacement.

## Code for the three QServe tasks

The [operator guide](../../src/qkbench/agent/qserve/README.md) shows the local and GPU directories. New KV4 sessions require `gpu-v1` baseline records for both splits.

| Stage | Entry point | What to inspect |
|---|---|---|
| Public package | [study.py](../../src/qkbench/agent/qserve/study.py) | `public_bundle` and `package`. [Prompt](../../configs/pilots/qserve_corpus2.txt) |
| Session loop | [experiment.py](../../src/qkbench/agent/qserve/experiment.py) | `run`, budget checks, `request`, `safe_error`, `feedback` and the selection file |
| Model access | [model.py](../../src/qkbench/agent/model.py) | Request and cost controls used by the DeepSeek pilot |
| GPU execution | [measure_submission.sh](../../src/qkbench/agent/qserve/measure_submission.sh) · [evaluator](../../src/qkbench/bench/evaluate.py) | Preflight, independent worker and per-case verification |
| Ranking | [study.py](../../src/qkbench/agent/qserve/study.py) | `eligible`, `summarize` and `choose`. Lowest geometric mean cold latency, earliest attempt on ties |
| Audit | [study_report.py](../../validation/qserve/study_report.py) · [replay.py](replay.py) | Full archived records or a compact replay of the public-stage choices |

## Which experiment used which workflow?

- **Current three-task protocol.** The operator entry point is `python -m qkbench.agent.qserve --help` from an editable checkout. It needs a prepared archive, matching baselines, and an authorized GPU host. The default replay still uses a remote GPU. Adding `--allow-api` enables paid requests. Only the offline script at the top is needed for review.
- **DeepSeek Flash pilot.** Three starts per task, up to four submissions each. The [initial archive](../../reports/qserve-corpus-2.md) predates joint KV4 validation. The current procedure requires both attention and cache validation. Historical eligibility flags preserve the decisions made at the time.
- **GPT supplement.** [Generation](gpt_pilot/generate.py), [measurement](gpt_pilot/measure.py) and [audit job selection](gpt_pilot/jobs.py) come from the two-attempt study. Each of three models ran once per task. These are historical operator scripts for the external `checker-audit/` directory alongside `corpus-2/`. The host alias is supplied via `QBENCH_SSH_ALIAS`. API rates and model identifiers describe that run. Do not use these scripts as a live service configuration.
- **Earlier protocols.** [R4](../../reports/quantbench/r4/protocol.md) covers two tasks. [The earlier agent runner](../../src/qkbench/agent/runner.py) and [agent guide](../../docs/agent.md) cover the preceding benchmark. The QServe operator has a different entry point.

The [attempt table](../../reports/milestone/attempts.csv) includes seven earlier diagnostics for context. The [18 selection records](../../reports/milestone/selection.csv) exclude these. Only `original_eligible` and development latency enter historical selection. The other columns support retrospective comparisons. The two model families had different budgets, so session outcomes do not establish a model ranking.
