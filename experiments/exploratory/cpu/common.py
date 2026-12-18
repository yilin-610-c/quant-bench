"""CPU only. Use the read-only R4 checkout and its external runtime weights."""
import csv
import os
import runpy
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = Path(os.environ["R4"]).resolve()
sys.path.insert(0, str(ROOT / "src"))
from qkbench.bench.catalog import CATALOG, read_task
from qkbench.bench.checker import Policy, check
from qkbench.bench.inputs import Fixtures
from qkbench.bench.swiglu import output_bounds

assert CATALOG.resolve() == ROOT / "benchmark"
fixtures = Fixtures(Path(os.environ.get("WEIGHTS", ROOT / "artifacts/weights")))
gemm, gemm_cases = read_task(CATALOG / "qserve_gemm")
swiglu, swiglu_cases = read_task(CATALOG / "qserve_swiglu")


def reference(task):
    return runpy.run_path(str(ROOT / "examples/quantbench" / task / "reference.py"))["run"]


def policy(task):
    return Policy.model_validate_json((CATALOG / ("qserve_" + task) / "policy.json").read_text())


def save(name, rows):
    with Path(__file__).with_name(name + ".csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
