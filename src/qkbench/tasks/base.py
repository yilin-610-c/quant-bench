"""Task data stays in the parent; only weights/static_spec/inputs cross IPC."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import numpy as np


@dataclass
class Case:
    name: str
    tags: list[str]
    weights: dict[str, np.ndarray]
    inputs: list[dict[str, np.ndarray]]
    expected: list[np.ndarray]
    static_spec: dict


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
    def check(self, output: np.ndarray, expected: np.ndarray, case: Case) -> dict: ...
    def workloads(self) -> list[Workload]: ...
    def workload_case(self, workload: Workload, seed: int, calls: int) -> Case: ...
    def sol(self, workload: Workload, device: dict | None) -> dict: ...
