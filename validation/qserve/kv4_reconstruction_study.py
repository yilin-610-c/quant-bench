"""Offline steps. Run freeze before the CUDA study, then run analyze on its recorded writes."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from qkbench.bench.kv4 import compare, fixture
from qkbench.bench.catalog import digest
from .kv4_replay import T, get, inputs, put
from .kv4_acceptance import actual_result, slots, same_report
from .kv4_reconstruction import (
    ATOL,
    RTOL,
    VISIBLE,
    evaluate,
    fit,
    inspect_heads,
    public_reference,
    readback,
    references,
    table,
)

SPLITS = ["calibration", "validation", "dev", "holdout", "fresh"]
SEED = 4591121400


def sha(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def archive_records(corpus, study):
    plan = get(study / "study.json")
    old = get(study / "results/observations.json")
    index = {(r["name"], r["inputs"], r["next_inputs"]): r for r in old}
    calls = {(r["name"], r["id"]): r for r in index.values()}
    if (len(old), len(index), len(calls)) != (684, 681, 681):
        raise ValueError("wrong archive")
    probe = get(study / "raw/rotation/complete.json")
    ref = public_reference()
    training = []
    records = []
    with np.load(study / "raw/rotation/fast.npz") as fast:
        for meta, args, gold in inputs(corpus, plan, SPLITS):
            case = meta["id"]
            if probe["inputs"][case] != meta["inputs"] or probe["protocol"] != plan["protocol"]:
                raise ValueError("unexpected inputs")
            x, known = references(args, gold, fast[case], ref)
            for name in plan["programs"]:
                r = calls.pop((name, case), None)
                if r is None:
                    continue
                if any(meta[k] != r[k] for k in meta) or sha(gold.next_qkv) != r["next_inputs"]:
                    raise ValueError("input or next token mismatch")
                y, pages = actual_result(study / "raw" / name / (case + ".npz"), gold)
                obs = compare(args, gold, torch.from_numpy(y), torch.from_numpy(pages.view(np.int8)))
                if not r["structure"] or not same_report(r["report"], obs):
                    raise ValueError("archive no longer agrees")
                data = inspect_heads(x, known, slots(pages, args))
                path, scores, meta_ok, range_ok, _ = data
                read_ok, max_read = readback(args, gold, pages)
                if not (
                    bool(path.all()) == r["cache_checks"]["joint"]
                    and bool((path & 1).all()) == r["cache_checks"]["exact"]
                ):
                    raise ValueError("joint or exact result changed")
                if (
                    meta["split"] == "calibration"
                    and read_ok
                    and meta_ok.all()
                    and range_ok.all()
                    and r["verdict"]["joint"] == "pass"
                ):
                    training.append((path, scores))
                key = dict(
                    program=name,
                    case=case,
                    source=meta["origin"],
                    split=meta["split"],
                    y_pass=r["misses"]["0.002"] == 0,
                    exact=r["cache_checks"]["exact"],
                    loose=r["cache_checks"]["loose"],
                    joint=r["cache_checks"]["joint"],
                )
                records.append((key, data, read_ok, max_read))
    if calls:
        raise ValueError("missing observations")
    return records, {tag: fit(training, mask) for tag, mask in VISIBLE.items()}


def write_results(folder, records, limits):
    folder.mkdir()
    calls, heads = [], []
    for record in records:
        row, detail = evaluate(*record, limits)
        calls.append(row)
        heads.extend(detail)
    table(folder / "calls.csv", calls)
    if heads:
        table(folder / "differences.csv", heads)
    result = dict(
        calls=len(calls),
        heads=sum(r["heads"] for r in calls),
        changed_heads=len(heads),
        calls_with_changes=sum(bool(r["mismatch"]) for r in calls),
        false_acceptance=None,
        decisions={},
    )
    for tag in ("single", *VISIBLE):
        result["decisions"][tag] = {m: dict(Counter(r[tag + "_" + m] for r in calls)) for m in "ABC"}
    put(folder / "summary.json", result)
    print(result, flush=True)
    return calls


def boundaries(n):
    """Rank unmodified random K rows by closeness to FP16 and INT4 boundaries.
    Selection uses only input, position and the canonical rotation, before candidate execution.
    """
    rng = np.random.default_rng(SEED + n)
    phase = n * 500000.0 ** (-np.arange(64) / 64)
    c, s = np.cos(phase), np.sin(phase)
    pool = []
    for _ in range(32):
        raw = rng.standard_normal((256, 8, 128)).astype(np.float16)
        a, b = np.split(raw.astype(float), 2, -1)
        r = np.concatenate((a * c - b * s, b * c + a * s), -1)
        x = r.astype(np.float16)
        adj = np.nextafter(x, np.where(r > x, np.float16(np.inf), np.float16(-np.inf)))
        dx = np.abs(adj.astype(float) - x)
        near = np.abs(r - (adj.astype(float) + x) / 2) / dx
        v = x.astype(np.float32)
        lo, hi = v.min(-1, keepdims=True), v.max(-1, keepdims=True)
        scale = ((hi - lo) / 15).astype(np.float16).astype(np.float32)
        zero = (-15 * lo / (hi - lo)).astype(np.float16).astype(np.float32)
        u = v * (1 / scale) + zero
        tie = np.abs(u - np.floor(u) - 0.5) * scale / dx
        edge = (v == lo) | (v == hi)
        # Two strata: extrema set shared metadata, interior near a rounding decision.
        for raw_i, a_i, b_i in zip(
            raw,
            np.where(edge, near, np.inf).min((1, 2)),
            np.where((~edge) & (tie <= 1), near, np.inf).min((1, 2)),
            strict=True,
        ):
            pool.append((a_i, b_i, raw_i.copy()))
    used = set()
    for j, name in enumerate(["extreme", "rounding"]):
        order = sorted(
            (i for i, item in enumerate(pool) if i not in used and np.isfinite(item[j])),
            key=lambda i: pool[i][j],
        )
        if len(order) < 4:
            raise ValueError("too few boundary cases")
        for idx in order[:4]:
            used.add(idx)
            yield name, idx, pool[idx][2]


def panel(corpus, study):
    plan = get(study / "study.json")
    for j in range(12):
        args, gold = fixture(T[j % 4], SEED + j)
        yield f"random-{j:02}", "random", args, gold
    for meta, args, gold in inputs(corpus, plan, ["validation"]):
        if meta["origin"] in ("llama-qkv", "qserve-native"):
            yield meta["id"], meta["origin"], args, gold
    for n in (63, 128):
        case = T[0].model_copy(update=dict(axes={"M": 1, "P": (n + 1) // 64 + 1}, histories=[n]))
        for j, (kind, idx, k) in enumerate(boundaries(n)):
            seed = SEED + 100 * n + j
            seq = np.random.default_rng(seed).standard_normal((n + 2, 6144)).astype(np.float16)
            seq[n, 4096:5120] = k.ravel()
            args, gold = fixture(case, seed, [seq])
            yield f"{kind}-{n}-{idx}", kind, args, gold


def identity(args):
    return hashlib.sha256(b"".join(x.numpy().tobytes() for x in args)).hexdigest()


def freeze(corpus, study, root):
    root.mkdir(exist_ok=True)
    cases = root / "cases"
    cases.mkdir()
    records, limits = archive_records(corpus, study)
    write_results(root / "archive", records, limits)
    seen = {r["inputs"] for r in get(study / "results/observations.json")}
    manifest = {}
    for name, family, args, _ in panel(corpus, study):
        key = identity(args)
        if key in seen and family not in ("llama-qkv", "qserve-native"):
            raise ValueError("unexpected repeated test")
        manifest[name] = dict(family=family, key=key, history=args[2].tolist())
        seen.add(key)
        np.savez_compressed(
            cases / (name + ".npz"),
            x=args[0].numpy(),
            ids=args[1].numpy(),
            n=args[2].numpy(),
            cache=args[3].numpy(),
        )
    if len(manifest) != 40 or len({r["key"] for r in manifest.values()}) != 40:
        raise ValueError("expected 40 distinct batches")
    spec = dict(
        limits=limits,
        atol=ATOL,
        rtol=RTOL,
        seed=SEED,
        panel=manifest,
        training="calibration only, verified archived calls with complete visible groups",
        protocol=get(study / "study.json")["protocol"],
    )
    put(root / "freeze.json", spec)
    put(cases / "manifest.json", dict(freeze=digest(spec), panel=manifest))
    print("Frozen", digest(spec), limits, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["freeze", "analyze"])
    for item in ("corpus", "study", "root"):
        ap.add_argument(item, type=Path)
    args = ap.parse_args()
    if args.stage == "freeze":
        freeze(args.corpus, args.study, args.root)
    else:
        from .kv4_reconstruction_verify import analyze

        analyze(args.corpus, args.study, args.root)


if __name__ == "__main__":
    main()
