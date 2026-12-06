"""Task data stays in the parent; only weights/static_spec/inputs cross IPC."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
import numpy as np

Output = np.ndarray | dict[str, np.ndarray]

@dataclass
class Case:
    name: str
    tags: list[str]
    weights: dict[str, np.ndarray]
    inputs: list[dict[str, np.ndarray]]
    expected: list[Output]
    static_spec: dict
    exact_expected: dict[int, Output] = field(default_factory=dict)
    performance: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Workload:
    m: int
    n: int
    k: int


class Task(Protocol):
    task_id: str
    task_path: Path
    contract_path: Path

    def cases(self, split: str, seed: int) -> list[Case]: ...
    # Output and expected have matching array or named-array structures.
    def check(self, output: Output, expected: Output, case: Case) -> dict: ...
    def workloads(self) -> list[Workload]: ...
    def workload_case(self, workload: Workload, seed: int, calls: int, *, cache_dir: Path) -> Case: ...
    def sol(self, workload: Workload, device: dict | None) -> dict: ...
