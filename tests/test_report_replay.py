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


def test_incomplete_swiglu_and_mismatched_selection(monkeypatch):
    from experiments.agents import replay as agent
    from experiments import reproduce

    attempts = agent.read("attempts.csv")
    locks = agent.read("selection.csv")
    by_name = {"attempts.csv": attempts, "selection.csv": locks}
    monkeypatch.setattr(agent, "read", by_name.__getitem__)
    row = next(r for r in attempts if r["task"] == "swiglu" and r["category"] == "evaluated"
               and r["group"] == "DeepSeek")
    row["scenario_records"] = "9"
    with pytest.raises(ValueError, match="scenario records"):
        agent.replay()
    row["scenario_records"] = "12"
    # Manipulate development latency and the saved choice together.
    alternative = next(r for r in attempts if r["session"] == "gemm-run1" and
                       r["original_eligible"] == "True" and r["stage"] != "s3")
    alternative["us"] = "0.01"
    next(r for r in locks if r["session"] == "gemm-run1")["original_eligible"] = alternative["stage"]
    agent.replay()
    read = reproduce.read
    monkeypatch.setattr(reproduce, "read", lambda name: locks if name == "selection.csv" else read(name))
    with pytest.raises(ValueError, match="timing rows disagree"):
        reproduce.performance()


@pytest.mark.parametrize("table,field", [("kv4-cases.csv", "median_us"), ("kv4-rounds.csv", "geo_us")])
def test_kv4_aggregates_match_measurements(table, field):
    from experiments import reproduce

    tables = {name: reproduce.read(name) for name in ("kv4-cases.csv", "kv4-rounds.csv")}
    tables[table][0][field] = "1.2"
    with pytest.raises(ValueError, match="T3"):
        reproduce.check_kv4_measurements(tables["kv4-cases.csv"], tables["kv4-rounds.csv"])


@pytest.mark.parametrize("file,reason", [("T2-cache.csv", "duplicated"), ("attempts.csv", "exclusion")])
def test_report_requires_unique_cache_cases_and_exclusion_evidence(monkeypatch, file, reason):
    from experiments import reproduce

    read = reproduce.read
    rows = read(file)
    if file == "attempts.csv":
        next(r for r in rows if r["category"] == "packager")["category"] = "no_answer"
    else:
        rows[-1] = rows[0]
    monkeypatch.setattr(reproduce, "read", lambda name: rows if name == file else read(name))
    with pytest.raises(ValueError, match=reason):
        reproduce.performance()
