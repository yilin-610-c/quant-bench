# Experiments

The links below separate the evidence behind the milestone from alternative designs and earlier prototypes.

| Question | Start here | Evidence |
|---|---|---|
| Which operations and representations does a task require? | [Task packages](../benchmark/README.md) · [Construction guide](../benchmark/adding-a-task.md) | [Upstream checks](../docs/validation/qserve_real_checkpoint_validation.md) |
| Which inputs should we use and when can we reuse them? | [Workloads](workload/README.md) | [38 scenarios](../reports/milestone/scenarios.csv) · [12 paired comparisons](../reports/milestone/pairs.csv) |
| Which differences are legitimate? | [Correctness](correctness/README.md) | [T1 controlled study](../reports/quantbench/checkers.md) · [T2/T3 replay](../reports/kv4-joint.md) |
| What did the agent see and how was its final candidate selected? | [Agent workflow](agents/README.md) | [48 submissions](agents/submissions/README.md) · [Attempts](../reports/milestone/attempts.csv) · [Choices](../reports/milestone/selection.csv) |
| Which performance comparisons survive a change in workload or baseline? | [Performance](performance/README.md) | [Held-out comparisons](../reports/milestone/README.md) |
| Which approaches were tried outside the report? | [Exploratory work](exploratory/README.md) | [Development log](../docs/LOG.md) · [Design decisions](../docs/DECISIONS.md) |

## Three ways to use the repository

1. **Review the findings.** `python experiments/reproduce.py` checks the reported counts, eligibility records and timing tables with the Python standard library. [Report guide](../reports/milestone/README.md).
2. **Run the benchmark.** Install the package in editable mode. Use [synthetic samples](../benchmark/README.md) or [prepare new data](../docs/corpus-2.md). Only task packages and public feedback go to the agent.
3. **Revisit a research run.** The historical operators reference external archives. Use a working copy of the corresponding directory layout. Some scripts create outputs beside their inputs. Full historical results require the original data and versions. The scripts for model calls and GPU scheduling are outside the offline review path.

The older C2 and FP8 directories at this level are retained for their original experiments. They are not additional tasks counted in the three-task pilot.
