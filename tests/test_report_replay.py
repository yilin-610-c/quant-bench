"""Guard table reconstruction and the historical selection rule without GPU access."""
import csv
from pathlib import Path
import subprocess
import sys

import pytest

from validation.qserve.study import choose

ROOT = Path(__file__).resolve().parents[1]


def test_reconstruct_report():
    result = subprocess.run(
        [sys.executable, str(ROOT / "experiments/reproduce.py")], text=True,
        capture_output=True, check=True, timeout=30, cwd=ROOT / "tests"
    )
    assert "42 comparable outputs" in result.stdout
    assert "0.84-1.29x" in result.stdout


def test_selection_from_public_records():
    base = ROOT / "reports" / "milestone"
    with (base / "attempts.csv").open() as file:
        rows = list(csv.DictReader(file))
    with (base / "selection.csv").open() as file:
        for session in csv.DictReader(file):
            attempts = sorted(
                (r for r in rows if r["session"] == session["session"]),
                key=lambda r: int(r["stage"][1:]),
            )
            options = [
                dict(eligible=row["original_eligible"] == "True", cold_us=float(row["us"] or "inf"))
                for row in attempts
            ]
            index = choose(options)
            assert (attempts[index - 1]["stage"] if index else "") == session["original_eligible"]


@pytest.mark.parametrize("times,expected", [([3, 3], 1), ([1, 4, 2], 1), ([], None)])
def test_selection_ignores_ineligible(times, expected):
    options = [dict(eligible=True, cold_us=value) for value in times]
    assert choose(options + [dict(eligible=False, cold_us=0.01)]) == expected
