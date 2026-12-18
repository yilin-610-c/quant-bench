"""Reconstruct historical pilot selections from development records only."""
import argparse
import csv
import math
import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "reports" / "milestone"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def choose(trials):
    """Independent replay of the original eligibility and cold-latency rule."""
    eligible = []
    for row in trials:
        check(row["stage"].startswith("s") and row["stage"][1:].isdigit(),
              "Only development attempts can enter selection")
        if row["original_eligible"] != "True":
            continue
        value = float(row["us"])
        check(value > 0 and math.isfinite(value), "Invalid development latency")
        eligible.append((value, int(row["stage"][1:])))
    return f"s{min(eligible)[1]}" if eligible else ""


def replay(verbose=False):
    sessions = defaultdict(list)
    counts = json.loads((DATA / "reference-counts.json").read_text())
    for row in read("attempts.csv"):
        if row["group"] != "earlier":
            has_records = row["category"] in {"evaluated", "execution", "build"}
            expected = counts[row["task"] + "-dev"] if has_records else 0
            check(int(row["scenario_records"]) == expected,
                  f"Incomplete scenario records in {row['session']}/{row['stage']}")
            sessions[row["session"]].append(row)
    locks = read("selection.csv")
    check(len(locks) == len(sessions) == 18 and {r["session"] for r in locks} == set(sessions),
          "Session records are incomplete or duplicated")
    selected = 0
    for lock in locks:
        key = lock["session"]
        rows = sessions[key]
        n = int(lock["after"])
        check(len(rows) == n and {r["stage"] for r in rows} == {f"s{i+1}" for i in range(n)},
              f"Missing or duplicate attempts in {key}")
        check(all(r[k] == lock[k] for r in rows for k in ("group", "task", "model")),
              f"Mixed records in {key}")
        winner = choose(rows)
        check(winner == lock["original_eligible"], f"Different selection in {key}")
        selected += bool(winner)
        if verbose:
            print(f"{key:28s} {n} attempts  {winner or 'no eligible submission'}")
    attempts = [r for rows in sessions.values() for r in rows]
    evaluated = [r for r in attempts if r["category"] == "evaluated"]
    check((len(attempts), len(evaluated), selected) == (54, 42, 17), "Pilot totals changed")
    print(f"Agents    {len(sessions)} sessions, {len(attempts)} attempts, "
          f"{len(evaluated)} comparable outputs, {selected} selections")
    return evaluated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    replay(verbose=not parser.parse_args().summary)
