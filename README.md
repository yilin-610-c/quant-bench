# QuantBench

**Can a coding agent implement a quantization algorithm correctly and efficiently on a GPU?** This research prototype turns computations from papers and software into executable tasks. We study how task boundaries, test inputs and numerical checks affect the evaluation.

[Directory guide · 目录导航](ARCHITECTURE.md) · [Milestone results](reports/milestone/README.md) · [Experiments](experiments/README.md) · [Agent workflow](experiments/agents/README.md) · [Earlier explorations](experiments/exploratory/README.md)

```mermaid
flowchart LR
  P[Paper and code] --> T[Task package] --> A[Coding agent]
  A --> C[Candidate]
  W[Fixed inputs] --> C
  W --> O[Independent oracle]
  C --> K[Task checker]
  O --> K
  K -->|eligible| G[GPU timing]
```

## Current tasks

| QServe computation | What the evaluator observes |
|---|---|
| [T1 · W4A8 GEMM](benchmark/qserve_gemm/problem_body.md) | Projection output from packed weights, activation codes and scales |
| [T2 · SwiGLU and dynamic INT8 quantization](benchmark/qserve_swiglu/problem_body.md) | Quantized activation codes and per-row scales |
| [T3 · KV4 attention](benchmark/qserve_kv4/README.md) | One decode output and the in-place update to the paged cache |

The [workload suite](experiments/workload/README.md) has 38 configurations per split. Each task is evaluated independently. The [checker study](experiments/correctness/README.md) and [H100 pilot](experiments/performance/README.md) show how numerical rules and input sizes affect which implementations pass or lead.

## Reproduce the tables

From the repository root with Python 3.11, run `python experiments/reproduce.py`. This reads the included tables locally without installing packages, calling a model, or using a GPU.

For an executable CPU example, use a fresh Python 3.11 environment on Linux.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[bench,test,bench-native]'
python -m pytest -q tests/test_quantbench.py tests/test_kv4.py
```

[Public CPU examples](examples/quantbench/README.md) · [Run a candidate](benchmark/README.md) · [Add a task](benchmark/adding-a-task.md) · [CPU environment](.github/workflows/cpu.yml)

Next we plan to extend coverage beyond QServe and check whether the workload and correctness methods transfer to new algorithms. Raw model data, hidden inputs and full submission archives are kept separately.
