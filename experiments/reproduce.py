"""Optional audit of a fixed report snapshot. Never used to evaluate new submissions."""
import json
import math
from collections import Counter
from statistics import geometric_mean, median

if __package__:
    from .agents.replay import DATA, check, read, replay
else:
    from agents.replay import DATA, check, read, replay


def close(actual, expected, label):
    check(math.isclose(actual, float(expected), abs_tol=5.1e-9, rel_tol=1e-8),
          f"{label}: {actual} vs {expected}")


def workloads():
    scenarios = read("scenarios.csv")
    check(len({r["scenario"] for r in scenarios}) == len(scenarios) == 38, "Scenario inventory")
    counts = Counter(r["purpose"] for r in scenarios)
    check(counts == {"performance": 23, "correctness": 15}, "Coverage")
    refs = json.loads((DATA / "reference-counts.json").read_text())
    for n, task in enumerate(["gemm", "swiglu", "kv4"], start=1):
        size = sum(r["scenario"].startswith(f"T{n}-") for r in scenarios)
        check(refs[f"{task}-dev"] == refs[f"{task}-holdout"] == size, task)
    pairs = read("pairs.csv")
    exact = sum(p["gpu_exact"] == "True" for p in pairs)
    check(len(pairs) == 12 and exact == 10 and all(p["gpu_passed"] == "True" for p in pairs),
          "Activation reuse checks")
    print(f"Inputs    38 configurations, 23 timed. All 12 reuse pairs accepted, {exact} exact.")
    rows = read("smol-inputs.csv")
    check(len(rows) == 48, "SmolLM2 captures")
    for layer in ("0", "12", "23"):
        samples = [r for r in rows if r["split"] == "holdout" and r["phase"] == "prefill"
                   and r["layer"] == layer and (r["rows"], r["width"]) == ("32", "8192")]
        check(len(samples) == 4, f"Layer {layer}")
        model = median(float(r["model_zero_pct"]) for r in samples)
        gaussian = median(float(r["gaussian_zero_pct"]) for r in samples)
        print(f"          Layer {layer:>2} zero codes: paired {model:.1f}%, Gaussian {gaussian:.1f}%")


def correctness(evaluated):
    policies = json.loads((DATA.parent / "quantbench/policy_summary.json").read_text())["splits"]["hold"]
    check(len(policies) == 5, "Missing controlled checker comparisons")
    for name, r in policies.items():
        accepted = r["correct_trials"] - r["false_rejections"]
        rejected = sum(r["detected"].values())
        check(r["correct_trials"] == 52 and r["changed_trials"] == 72 and
              0 <= accepted <= 52 and 0 <= rejected <= 72 and
              len(r["detected"]) == 7 and min(r["detected"].values()) > 0, name)
        print(f"T1        {name:<14} accepted {accepted}/52 valid, caught {rejected}/72 changed calls")
    t2 = [r for r in evaluated if r["task"] == "swiglu"]
    exact = sum(r["exact"] == "True" for r in t2)
    passed = sum(r["observed_policy"] == "True" for r in t2)
    diffs, rows = read("code-differences.csv"), read("rounding.csv")
    check((len(t2), exact, passed, len(diffs), len(rows)) == (14, 0, 14, 38, 36), "T2 development audit")
    check(sum(int(r["changed"]) for r in rows) == len(diffs) and
          all(r["interval_ok"] == r["scale_identical"] == "True" for r in rows), "Rounding bounds")
    check(all(abs(int(r["cpu_numpy"]) - int(r["gpu_candidate"])) == 1 for r in diffs), "Code distance")
    print(f"T2        {exact}/14 exact, {passed}/14 within the rounding rule. {len(diffs)} codes differ.")
    faults = [r for r in read("kv4-checks.csv") if r["y_all"] == "False"]
    check({(r["session"], r["stage"]) for r in faults} == {("kv4-run1", "s2")} and
          all(r["byte_exact"] == "True" for r in faults) and
          len(faults) == len({r["case"] for r in faults}) == 20 and
          len({r["case"].rsplit("-", 1)[0] for r in faults}) == 10, "KV4 replay")
    print("T3        One submission failed the output check on 10 cases x 2 inputs despite exact writes.")


def projections(measured):
    table = read("T1-aggregation.csv")
    check(len(table) == 18, "T1 input coverage")
    labels = {"A": "R2-S4", "B": "R3-S1", "C": "R1-S3"}
    for r in table:
        key, mode = r["workload"], r["condition"]
        base = float(measured[key, "baseline"][mode + "_us"])
        close(base, r["baseline_us"], key)
        for letter, program in labels.items():
            us = float(measured[key, program][mode + "_us"])
            close(us, r[f"{letter}_{program}_us"], key)
            close(base / us, r[letter + "_speedup"], key)
    comparisons = read("T1-by-projection.csv")
    check(len(comparisons) == 24, "Projection rows")
    for row in comparisons:
        sample = [r for r in table if r["condition"] == row["condition"]
                  and row["projection"] in ("pooled", r["projection"])
                  and r["tokens"] in row["tokens_per_call"].split("/")]
        check(len(sample) == int(row["n_cases"]), "Subset size")
        scores = {}
        for name, program in labels.items():
            if row["estimator"] == "geometric_mean":
                score = geometric_mean(float(r[name + "_speedup"]) for r in sample)
            else:
                check(row["estimator"] == "ratio_of_summed_medians", "Estimator")
                score = sum(float(r["baseline_us"]) for r in sample) / sum(
                    float(r[f"{name}_{program}_us"]) for r in sample)
            close(score, row[name + "_speedup"], "Projection score")
            scores[name] = score
        rank = " > ".join(sorted(scores, key=scores.get, reverse=True))
        check(rank == row["rank_high_to_low"], f"Ranking: {rank}")
        if row["projection"] == "pooled" and row["condition"] == "cold":
            print(f"T1 cold   {len(sample)} cases, {row['estimator']}: {rank}")


def check_programs(gpu_rows, kv4_cases):
    """Join development locks to measured programs, including the documented exclusion."""
    names = {"gemm": "T1", "swiglu": "T2", "kv4": "T3"}
    expected = {task: set() for task in names.values()}
    excluded = {r["session"] for r in read("attempts.csv")
                if r["group"] == "DeepSeek" and r["task"] == "swiglu" and r["category"] == "packager"}
    check(excluded == {"swiglu-run1"}, "T2 packaging exclusion lacks matching evidence")
    for r in read("selection.csv"):
        if r["group"] != "DeepSeek" or r["session"] in excluded:
            continue
        prefix, sep, run = r["session"].partition("-run")
        check(sep and prefix == r["task"] and run.isdigit(), "Unexpected session identifier")
        expected[names[prefix]].add(f"R{run}-{r['original_eligible'].upper()}")
    history = {r["scenario"]: r["history"] for r in read("scenarios.csv") if r["purpose"] == "performance"}
    for task, chosen in expected.items():
        cases = {key for key in history if key.startswith(task + "-")}
        if task == "T3":
            rows, baseline = kv4_cases, "updated"
            modes = {"cold_l2", "no_eviction"}
            check(all(r["histories"] == history.get(r["scenario"]) for r in rows), "T3 history")
        else:
            rows = [r for r in gpu_rows if r["task"] == task]
            baseline, modes = "baseline", {""}
        keys = {(r.get("mode", ""), r["scenario"], r["program"]) for r in rows}
        required = {(m, c, p) for m in modes for c in cases for p in chosen | {baseline}}
        check(keys == required and len(rows) == len(keys), f"{task} selections and timing rows disagree")


def check_kv4_measurements(cases, rounds):
    """Derive both tables from the same paired H100 observations."""
    runs = ("1", "2", "3")
    raw = read("kv4-measurements.csv")
    latency = {(r["mode"], r["round"], r["program"], r["scenario"]): float(r["us"]) for r in raw}
    required = {(r["mode"], j, r["program"], r["scenario"]) for r in cases for j in runs}
    check(set(latency) == required and len(raw) == len(latency) == 120
          and all(x > 0 and math.isfinite(x) for x in latency.values()), "T3 paired measurements")
    by_round = {(m, j, p) for m, j, p, _ in latency}
    check({(r["mode"], r["round"], r["program"]) for r in rounds} == by_round
          and len(rounds) == len(by_round), "T3 round keys")
    for r in rounds:
        key = r["mode"], r["round"], r["program"]
        close(geometric_mean(t for k, t in latency.items() if k[:3] == key), r["geo_us"], "T3 round")
    for r in cases:
        m, p, c = r["mode"], r["program"], r["scenario"]
        close(median(latency[m, j, p, c] for j in runs), r["median_us"], "T3 case")
        ratios = [latency[m, j, "updated", c] / latency[m, j, p, c] for j in runs]
        close(median(ratios), r["ratio_to_updated_median"], "T3 paired ratio")


def performance():
    rows = read("gpu-cases.csv")
    measured = {(r["scenario"], r["program"]): r for r in rows}
    check(len(measured) == len(rows) == 63, "T1/T2 timing rows")
    cases = read("kv4-cases.csv")
    check_programs(rows, cases)
    projections(measured)
    cache = read("T2-cache.csv")
    required = {(r["scenario"], r["program"]) for r in rows if r["task"] == "T2"}
    check(len(cache) == len(required) and {(r["scenario"], r["program"]) for r in cache} == required,
          "T2 cache table has missing or duplicated cases")
    for r in cache:
        for col in ("cold_us", "warm_us", "cold_speedup", "warm_speedup"):
            close(float(measured[r["scenario"], r["program"]][col]), r[col], col)
    rounds = read("kv4-rounds.csv")
    check_kv4_measurements(cases, rounds)
    for mode, setting in [("cold", "cold_l2"), ("warm", "no_eviction")]:
        for task in ["T1", "T2"]:
            group = [r for r in rows if r["task"] == task and r["program"] != "baseline"]
            programs = sorted({r["program"] for r in group})
            scores = []
            for program in programs:
                ratios = []
                for r in group:
                    if r["program"] == program:
                        us = float(r[mode + "_us"])
                        ratio = float(measured[r["scenario"], "baseline"][mode + "_us"]) / us
                        close(ratio, r[mode + "_speedup"], program)
                        ratios.append(ratio)
                check(len(ratios) == 9, program)
                scores.append(geometric_mean(ratios))
            print(f"{task} {mode:<5}  {min(scores):.2f}-{max(scores):.2f}x, {len(programs)} submissions")
        base = {r["round"]: float(r["geo_us"]) for r in rounds
                if r["mode"] == setting and r["program"] == "updated"}
        check(len(base) == 3, "Incomplete T3 baseline")
        scores = []
        for program in ("R1-S4", "R2-S4", "R3-S4"):
            trials = [r for r in rounds if r["mode"] == setting and r["program"] == program]
            check(len(trials) == 3 and {r["round"] for r in trials} == set(base), program)
            for trial in trials:
                close(base[trial["round"]] / float(trial["geo_us"]), trial["updated_div_this"], program)
            scores.append(median(float(r["updated_div_this"]) for r in trials))
        print(f"T3 {mode:<5}  {min(scores):.2f}-{max(scores):.2f}x, median of 3 paired rounds")


if __name__ == "__main__":
    comparable = replay()
    workloads()
    correctness(comparable)
    performance()
