"""Offline KV4 policies. Reads recorded outputs only; never called by the benchmark."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

import numpy as np
import torch

from qkbench.bench.kv4 import _batch, compare
from qkbench.bench.kv4_oracle import rotate
from qkbench.bench.kv4_joint import midround, outside, pack, rebuild, slots

if __package__:
    from .kv4_replay import FROZEN, get, inputs, put, source
else:
    from kv4_replay import FROZEN, get, inputs, put, source

POLICIES = ("exact", "loose", "joint_fp32", "joint")
LABELS = ("codes", "scales", "zeros", "other_bytes", "missing_heads", "invalid_metadata")


def unpack(rows):
    a = rows[:, :64]
    return np.stack((a & 15, a >> 4), axis=-1).reshape(len(rows), 128), rows[:, 64:].copy().view("<f2")


def classify(actual, variants, plan):
    """A group must match a complete legal tuple. No channel-wise or metadata mixing."""
    ref = variants[0]
    if actual.shape != ref.shape or actual.shape[1] != 68:
        raise ValueError("cache size changed")
    eq = np.stack([(actual == s).all(1) for s in variants])
    code, meta = unpack(actual)
    c0, m0 = unpack(ref)
    loose = (np.max(np.abs(code.astype(int) - c0), axis=1) <= 1).all() and outside(
        meta, m0.astype(np.float64), plan["metadata_atol"], plan["metadata_rtol"]
    ) == 0
    selected = np.where(eq.any(0), eq.argmax(0), -1)
    return dict(
        exact=bool(eq[0].all()),
        loose=bool(loose),
        joint_fp32=bool(eq[:2].any(0).all()),
        joint=bool((selected >= 0).all()),
    ), selected


def actual_result(path, gold):
    with np.load(path, allow_pickle=False) as payload:
        y = payload["y"]
        stored = payload["slots"]
        if y.dtype != np.float16 or y.shape != gold.y.shape or stored.dtype != np.uint8:
            raise ValueError("wrong result layout")
        cache = payload["full"] if "full" in payload else gold.pages.copy()
        if "full" not in payload:
            cache[gold.writable] = stored
        if not np.array_equal(cache[gold.writable], stored):
            raise ValueError("inconsistent raw capture")
    return y, cache


def same_report(a, b):
    if not all(a[k] == b[k] for k in (*LABELS, "status")):
        return False
    for k in ("output", "readback"):
        if a[k] is None or b[k] is None:
            if a[k] != b[k]:
                return False
        elif not all(np.isclose(v, b[k][field], rtol=1e-9, atol=1e-14) for field, v in a[k].items()):
            return False
    return True


def judge(args, gold, y, cache, variants, plan):
    report = compare(args, gold, torch.from_numpy(y), torch.from_numpy(cache.view(np.int8)))
    structure = report["status"] != "failed"
    misses = {str(t): outside(y, gold.y, t, plan["rtol"]) for t in plan["bounds"]}
    ok = misses[str(plan["primary"])] == 0
    checks, ids = classify(slots(cache, args), variants, plan)
    # Read the actual state with the independent next-token reader. Never ask the candidate for step two.
    if structure:
        tables, ns = args[1].numpy(), args[2].numpy()
        observed, _ = _batch(gold.next_qkv, cache, tables, ns + 1)
        checks["loose"] &= outside(observed, gold.next_y, plan["primary"], plan["rtol"]) == 0
        checks["exact"] &= report["readback"]["max_abs"] == 0
        if checks["joint"]:
            expected = np.stack(variants)[ids, np.arange(len(ids))]
            legal = rebuild(expected, args)
            reference, _ = _batch(gold.next_qkv, legal, tables, ns + 1)
            same = np.array_equal(observed, reference) and np.array_equal(cache, legal)
            checks["joint_fp32"] &= same
            checks["joint"] &= same
    verdict = {
        k: "fail" if not structure or not ok else "pass" if checks[k] else "review" for k in POLICIES
    }
    return dict(
        misses=misses,
        structure=structure,
        cache_checks={k: structure and v for k, v in checks.items()},
        verdict=verdict,
        fp32_heads=int((ids == 1).sum()),
        fast_heads=int((ids == 2).sum()),
        unknown_heads=int((ids < 0).sum()),
        report=report,
    )


def archive_rows(root, name, group, entry):
    if group == "fresh":
        return {}
    if group in ("calibration", "validation"):
        title = {"official": "official", "prior1": "s1", "prior2": "s2"}[name]
        path = root / "analysis" / f"{group}-{title}.jsonl"
    elif name == "official":
        path = root / "anchors" / f"kv4-official-{group}.jsonl"
    else:
        folder = "kv4-replay" if name == "prior2" else f"kv4-run{name[1]}"
        step = "private" if group == "holdout" else "s1" if name == "prior2" else name[2:]
        path = root / folder / step / "records.jsonl"
    items = {}
    for i, line in enumerate(path.read_text().splitlines()):
        r = json.loads(line)
        if r["solution_digest"] != entry["key"]:
            raise ValueError(f"wrong archived program {name}")
        if "checks" in r:
            if len(r["checks"]) != 4:
                raise ValueError("missing cases")
            for j in (0, 1):
                items[f"{group}-{i:02}-{j}"] = r["checks"][2 * j]
        else:
            items[f"{group}-{i:02}-0"] = r["report"]
    return items


def load_records(archive, study, plan):
    all_rows = {}
    for name, entry in plan["programs"].items():
        raw = get(study / "raw" / name / "complete.json")
        if not (
            raw["name"] == name
            and raw["harness"] == FROZEN
            and raw["protocol"] == plan["protocol"]
            and raw["key"]
            == raw["build"]
            == entry["key"]
            == source(study / "programs" / (name + ".json"))[1]
        ):
            raise ValueError("provenance mismatch")
        previous = {}
        for split in entry["groups"]:
            previous.update(archive_rows(archive, name, split, entry))
        checked = set()
        for m in raw["records"]:
            idx = (name, m["id"])
            if idx in all_rows:
                raise ValueError("duplicate observation")
            if m["split"] != "fresh":
                if not same_report(m["report"], previous[m["id"]]):
                    raise ValueError(f"archived result mismatch {idx}")
                checked.add(m["id"])
            all_rows[idx] = m
        if set(previous) != checked:
            raise ValueError("subset replay")
    return all_rows


def chosen_attempt(prefix, policy):
    eligible = [row for row in prefix if row[policy + "_ok"]]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (r["cold_us"], r["attempt"]))["attempt"]


def selection(archive, plan, rows):
    """Counterfactual on public submissions only. Reuse the measured development medians."""
    results = []
    for run in (1, 2, 3):
        base = archive / f"kv4-run{run}"
        for stage in range(1, 5):
            folder = base / f"s{stage}"
            name = f"r{run}s{stage}"
            a = get(folder / "summary.json")
            prior = get(folder / "feedback.json")["best_eligible_attempt"]
            dev = [r for r in rows if r["name"] == name and r["split"] == "dev"]
            if name in plan["skipped"]:
                if a["eligible"] or dev:
                    raise ValueError("unexpected build outcome")
            else:
                records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
                elapsed = geometric_mean(
                    r["diagnostic_timing"]["latency"]["cold_l2"]["median_us"]
                    for r in records
                    if r["role"] == "performance"
                )
                if len(dev) != 20 or not np.isclose(elapsed, a["cold_us"], rtol=1e-9):
                    raise ValueError("missing development evidence")
            row = dict(run=run, attempt=stage, original=prior, cold_us=a["cold_us"])
            for policy in POLICIES:
                passing = bool(dev) and all(r["verdict"][policy] == "pass" for r in dev)
                row[policy + "_ok"] = passing
                row[policy] = chosen_attempt([r for r in results + [row] if r["run"] == run], policy)
            results.append(row)
    return results


def trace_result(raw, meta, args, gold, fast, standard):
    """Refuse to explain a candidate with a trace unless its full writes and outputs reproduce."""
    case = meta["id"]
    head = {"calibration-23-0": 6, "validation-22-0": 7}[case]
    official = actual_result(raw / "official" / (case + ".npz"), gold)
    traced = actual_result(raw / "trace" / (case + ".npz"), gold)
    index = get(raw / "trace/complete.json")
    record = next(row for row in index["records"] if row["id"] == case)
    if not (
        record["inputs"] == meta["inputs"]
        and index["key"] == get(raw / "official/complete.json")["key"]
        and not record["report"]["other_bytes"]
        and all(x.tobytes() == y.tobytes() for x, y in zip(official, traced))
    ):
        raise ValueError("instrumentation changed output")
    data = get(raw / "trace" / (case + ".trace.json"))
    n = meta["histories"][0]
    if not all(r["count"] == 2 and r["values"][0] == n for r in data):
        raise ValueError("inconsistent trace")

    def obs(tag):
        return sorted(t["values"][1:] for t in data if t["field"] == tag)

    def vector(tag):
        iv = obs(tag)
        if [j for j, _ in iv] != list(range(128)):
            raise ValueError("missing channel")
        return np.array([v for _, v in iv], np.uint16).view(np.float16)

    k = args[0][0, 4096:5120].numpy().reshape(8, 128)[head]
    direct = rotate(k, n)
    via = midround(k, n)
    seen = vector("rot")
    coef = np.asarray([v[1:] for v in obs("coef")], np.uint32).view(np.float32)
    mi, ma, sc, z, inv = obs("stats")[0]
    mini, maxi, recip = np.array([mi, ma, inv], np.uint32).view(np.float32)
    scale, zero = np.array([sc, z], np.uint16).view(np.float16)
    q0, m0 = unpack(slots(gold.pages, args))
    q1, m1 = unpack(slots(official[1], args))
    predictions = {}
    for label, probe in (("standard", standard), ("fast", fast)):
        generated = pack(gold.pages, probe[case], args)
        predictions[label] = dict(
            bytes_vs_reference=int(np.sum(generated != gold.pages)),
            bytes_vs_official=int(np.sum(generated != official[1])),
            coefficient_differences=int(np.sum(coef != probe["angle-" + case][0])),
        )
    if not (
        np.array_equal(k, vector("pre"))
        and np.array_equal(seen, fast[case][0, head])
        and [mini, maxi] == [seen.min(), seen.max()]
        and np.array_equal([scale, zero], m1[head])
        and predictions["fast"]["bytes_vs_official"] == predictions["fast"]["coefficient_differences"] == 0
    ):
        raise ValueError("trace and independent device path disagree")
    delta = np.where(direct != seen)[0]
    return dict(
        case=case,
        history=n,
        request=0,
        head=head,
        replicas=2,
        trace_matches=True,
        intermediate_fp32_differences=int(np.sum(direct != via)),
        predictions=predictions,
        changed_channels=[
            dict(
                channel=int(j),
                reference=float(direct[j]),
                device=float(seen[j]),
                reference_angle=float(n * 500000 ** (-int(j % 64) / 64)),
                fast_angle=float(coef[j % 64, 0]),
                standard_angle=float(standard["angle-" + case][0, j % 64, 0]),
            )
            for j in delta
        ],
        min=[float(direct.min()), float(mini)],
        max=[float(direct.max()), float(maxi)],
        scale=[float(m0[head, 0]), float(scale)],
        zero=[float(m0[head, 1]), float(zero)],
        reciprocal=float(recip),
        codes=[
            dict(channel=int(j), reference=int(q0[head, j]), device=int(q1[head, j]))
            for j in np.where(q1[head] != q0[head])[0]
        ],
        max_readback_vs_reference=record["report"]["readback"]["max_abs"],
    )


def empty_history(args, y):
    # A scalar identity independent of the softmax implementation and the state encoder.
    v = args[0].numpy()[:, 5120:].reshape(-1, 8, 128).astype(np.float64).repeat(4, axis=1)
    return {str(j): int(np.count_nonzero(y != (v / (j + 1e-6)).astype(np.float16))) for j in (1, 32)}


def empty_counts(rows, plan):
    # Label only the present output with an independent analytic identity.
    totals = Counter(dict(correct_accept=0, correct_reject=0, false_accept=0, false_reject=0, unlabelled=0))
    for r in rows:
        if "identity" not in r:
            continue
        passed = r["misses"][str(plan["primary"])] == 0
        if not r["identity"]["1"]:
            totals["correct_accept" if passed else "false_reject"] += 1
        elif not r["identity"]["32"]:
            totals["false_accept" if passed else "correct_reject"] += 1
        else:
            totals["unlabelled"] += 1
    return dict(totals)


def tables(rows, locks, out, plan, env):
    # Keep raw archive files private and export compact numerical evidence.
    def csv_file(filename, data):
        with (out / filename).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    csv_file(
        "cases.csv",
        [
            dict(
                name=r["name"],
                split=r["split"],
                case=r["id"],
                origin=r["origin"],
                histories=str(r["histories"]),
                input_key=r["inputs"][:16],
                readback_key=r["next_inputs"][:16],
                via_fp32_heads=r["fp32_heads"],
                fast_rope_heads=r["fast_heads"],
                unexplained_heads=r["unknown_heads"],
                codes=r["report"]["codes"],
                scale=r["report"]["scales"],
                zero=r["report"]["zeros"],
                max_abs=r["report"]["output"]["max_abs"] if r["report"]["output"] else None,
                relative_l2=r["report"]["output"]["relative_l2"] if r["report"]["output"] else None,
                max_readback=r["report"]["readback"]["max_abs"] if r["report"]["readback"] else None,
                **{"out_" + t: v for t, v in r["misses"].items()},
                **r["verdict"],
            )
            for r in rows
        ],
    )
    method = "corpus-2 dev, default-stream CUDA events, cold L2, geometric mean of five 100-sample medians, 10 warmups"
    csv_file("reselection.csv", [dict(**r, commit=FROZEN, **env, method=method) for r in locks])
    counts = []
    unique = {}
    for r in rows:
        key = r["name"], r["inputs"], r["next_inputs"]
        if key in unique and (
            r["verdict"] != unique[key]["verdict"] or r["misses"] != unique[key]["misses"]
        ):
            raise ValueError("duplicate inputs disagree")
        unique[key] = r
    for split in ("all", "deduplicated", "calibration", "validation", "dev", "holdout", "fresh"):
        pool = (
            list(unique.values())
            if split == "deduplicated"
            else [r for r in rows if split == "all" or r["split"] == split]
        )
        for name in ["all", *plan["programs"]]:
            subset = [r for r in pool if name == "all" or r["name"] == name]
            if not subset:
                continue
            count = dict(split=split, name=name, total=len(subset))
            for t in plan["bounds"]:
                count["y_reject_" + str(t)] = sum(r["misses"][str(t)] > 0 for r in subset)
            for k in POLICIES:
                count["state_pass_" + k] = sum(r["cache_checks"][k] for r in subset)
                for status in ("pass", "review", "fail"):
                    count[k + "_" + status] = sum(r["verdict"][k] == status for r in subset)
            counts.append(count)
    csv_file("counts.csv", counts)
    put(
        out / "summary.json",
        dict(
            protocol=plan["protocol"],
            harness=FROZEN,
            environment=env,
            programs=len(plan["programs"]),
            skipped=plan["skipped"],
            new_seeds=plan["fresh"],
            bounds=plan["bounds"],
            rtol=plan["rtol"],
            primary=plan["primary"],
            metadata=[plan["metadata_atol"], plan["metadata_rtol"]],
            totals=[c for c in counts if c["name"] == "all"],
            inputs=len({r["inputs"] for r in rows}),
            measurements=len(rows),
            unique_pairs=len(unique),
            input_entries=len({r["id"] for r in rows}),
            duplicate_inputs=[
                sorted({r["id"] for r in rows if r["inputs"] == h})
                for h in sorted({r["inputs"] for r in rows})
                if len({r["id"] for r in rows if r["inputs"] == h}) > 1
            ],
            known_zero_history=empty_counts(rows, plan),
            alternate_evidence=[
                dict(
                    case=r["id"],
                    name=r["name"],
                    head_count=r["fp32_heads"] + r["fast_heads"],
                    verdict=r["verdict"],
                )
                for r in rows
                if r["fast_heads"] or r["fp32_heads"]
            ],
            timing=method,
            independent_identity=[
                dict(
                    name=r["name"],
                    case=r["id"],
                    mismatch_vs_true=r["identity"]["1"],
                    mismatch_vs_repeat=r["identity"]["32"],
                    verdict=r["verdict"]["joint"],
                )
                for r in rows
                if r["name"] in ("r1s2", "r1s3") and "identity" in r
            ],
        ),
    )


def analyze(archive, study, out):
    plan = get(study / "study.json")
    raw = study / "raw"
    original = load_records(archive, study, plan)
    probe = get(raw / "rotation/complete.json")
    rows = []
    traces = []
    with np.load(raw / "rotation/fast.npz") as fast, np.load(raw / "rotation/standard.npz") as standard:
        for meta, args, gold in inputs(
            archive, plan, ["calibration", "validation", "dev", "holdout", "fresh"]
        ):
            item = meta["id"]
            if meta["inputs"] != probe["inputs"][item] or probe["protocol"] != plan["protocol"]:
                raise ValueError("rotation input mismatch")
            if item in ("calibration-23-0", "validation-22-0"):
                traces.append(trace_result(raw, meta, args, gold, fast, standard))
            k = args[0].numpy()[:, 4096:5120].reshape(-1, 8, 128)
            mid = np.stack([midround(x, n) for x, n in zip(k, meta["histories"], strict=True)])
            variants = [slots(gold.pages, args)] + [
                slots(pack(gold.pages, rot, args), args) for rot in (mid, fast[item])
            ]
            for name, entry in plan["programs"].items():
                if meta["split"] not in entry["groups"]:
                    continue
                observed = original.pop((name, item))
                if not all(meta[f] == observed[f] for f in meta):
                    raise ValueError("input or replay order changed")
                y, cache = actual_result(raw / name / (item + ".npz"), gold)
                result = judge(args, gold, y, cache, variants, plan)
                if not same_report(result["report"], observed["report"]):
                    raise ValueError("reconstructed output differs")
                if meta["histories"] == [0]:
                    result["identity"] = empty_history(args, y)
                rows.append(
                    dict(
                        name=name,
                        next_inputs=hashlib.sha256(gold.next_qkv.tobytes()).hexdigest(),
                        **meta,
                        **result,
                    )
                )
    old_digests = {r["inputs"] for r in rows if r["split"] != "fresh"}
    new_digests = {r["inputs"] for r in rows if r["split"] == "fresh"}
    if old_digests & new_digests or len(new_digests) != len(plan["fresh"]):
        raise ValueError("fresh draws are duplicates")
    if original:
        raise ValueError("unscored rows")
    locks = selection(archive, plan, rows)
    out.mkdir(exist_ok=True, parents=True)
    if len(traces) != 2:
        raise ValueError("missing traces")
    put(out / "traces.json", traces)
    environment = get(raw / "official/complete.json")["env"]
    original_env = json.loads((archive / "anchors/kv4-official-dev.jsonl").read_text().splitlines()[0])[
        "environment"
    ]
    if not all(environment[k] == original_env[k] for k in ("gpu", "cuda", "torch", "triton")):
        raise ValueError("different software / target")
    tables(rows, locks, out, plan, dict(**environment, timing_driver=original_env["driver"]))
    put(out / "observations.json", rows)
    put(out / "reselection.json", locks)
    return rows, locks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    options = p.parse_args()
    results, locks = analyze(options.archive, options.study, options.out)
    print(len(results), "replay inputs verified")
    for k in POLICIES:
        print(k, Counter(r["verdict"][k] for r in results))
    print("selected", [(r["original"], r["joint"]) for r in locks])
