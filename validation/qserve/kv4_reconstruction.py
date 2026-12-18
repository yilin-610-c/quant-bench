"""Offline single-step KV4 reconstruction. Nothing in the scorer imports this module."""

import csv
from pathlib import Path

import numpy as np

from qkbench.bench.catalog import CATALOG
from qkbench.bench.kv4 import _batch
from qkbench.bench.kv4_oracle import decode, rotate
from .kv4_acceptance import midround, outside, pack, slots, unpack
from .kv4_replay import get

# Bits refer to whole 68-byte tuples. Keep a head if any visible path explains it.
VISIBLE = {"all": 7, "hide_mid": 5, "hide_fast": 3}
METHODS = ("A", "B", "C")
ATOL, RTOL = 0.002, 0.001


def table(file, rows):
    with Path(file).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def public_reference():
    # Only the checked-in public reference, never a candidate.
    source = get(CATALOG / "qserve_kv4/definition.json")["reference"]
    ns = {}
    exec(compile(source, "qserve_kv4/definition.json", "exec"), ns)
    return ns["run"]


def references(args, gold, fast, ref):
    page = args[-1].clone()
    y = ref(*args[:3], page)
    if not np.array_equal(page.numpy().view(np.uint8), gold.pages):
        raise ValueError("public and independent writes disagree")
    if not np.array_equal(y.numpy(), gold.y.astype(np.float16)):
        raise ValueError("public and independent Y disagree")
    k, v = np.split(args[0].numpy()[:, 4096:].reshape(-1, 16, 128), 2, axis=1)
    ns = args[2].tolist()

    def apply(fn):
        return np.stack([fn(x, n) for x, n in zip(k, ns, strict=True)])

    x = np.concatenate((apply(rotate), v), axis=1).reshape(-1, 128)
    known = [slots(gold.pages, args)]
    for r in (apply(midround), fast):
        if r.shape != k.shape or r.dtype != np.float16 or not np.isfinite(r).all():
            raise ValueError("invalid K rotation")
        known.append(slots(pack(gold.pages, r, args), args))
    return x, np.stack(known)


def recover(rows):
    if rows.dtype != np.uint8 or rows.ndim != 2 or rows.shape[1] != 68:
        raise ValueError("expected packed 128-channel head")
    _, meta = unpack(rows)
    if not np.isfinite(meta).all() or (meta[:, 0] <= 0).any():
        raise ValueError("invalid scale or zero point")
    with np.errstate(over="ignore", invalid="ignore"):
        val = decode(rows[:, :64], meta[:, 0], meta[:, 1])
    if not np.isfinite(val).all():
        raise ValueError("nonfinite read")
    return val.astype(np.float64), meta.astype(np.float64)


def distances(x, ref, candidate, ref_scale, scale):
    """Per channel, in Oracle steps. Positive part before taking a head maximum."""
    if x.shape != candidate.shape or x.shape != ref.shape or x.ndim != 2 or x.shape[1] != 128:
        raise ValueError("expected corresponding 128-vectors")
    if any(
        a.shape != (len(x),) or not np.isfinite(a).all() or (a <= 0).any() for a in (ref_scale, scale)
    ):
        raise ValueError("expected a positive finite scale per head")
    if not all(np.isfinite(a).all() for a in (x, ref, candidate)):
        raise ValueError("nonfinite reconstruction")
    x = x.astype(np.float64)
    loss = np.abs(candidate - x)
    return (
        np.stack(
            [
                np.abs(candidate - ref),
                np.maximum(0, loss - np.abs(ref - x)),
                np.maximum(0, loss - scale[:, None] / 2),
            ],
            -1,
        )
        / ref_scale[:, None, None]
    )


def inspect_heads(x, known, rows):
    if rows.shape != known.shape[1:] or known.shape[0] != 3:
        raise ValueError("mismatched cache")
    ref, rm = recover(known[0])
    val, m = recover(rows)
    diff = distances(x, ref, val, rm[:, 0], m[:, 0])
    path = (known == rows).all(2).T @ np.array([1, 2, 4])

    # Compare both endpoints of this head's interval, not just two independent numbers.
    def edges(meta):
        return (np.array([0.0, 15.0]) - meta[:, 1:]) * meta[:, :1]

    extrema = np.stack((x.min(1), x.max(1)), axis=1).astype(float)
    excess = np.abs(edges(m) - extrema) - np.abs(edges(rm) - extrema)
    meta_ok = (np.abs(m - rm) <= ATOL + RTOL * np.abs(rm)).all(1)
    range_ok = (excess <= ATOL + RTOL * np.abs(extrema)).all(1)
    details = []
    for h in np.flatnonzero((path & 1) == 0):
        c0, c1 = unpack(known[0])[0][h], unpack(rows)[0][h]
        i = int(diff[h, :, 0].argmax())
        row, j = divmod(int(h), 16)
        details.append(
            dict(
                row=row,
                kv="KV"[j // 8],
                head=j % 8,
                path=int(path[h]),
                codes=int((c0 != c1).sum()),
                s0=rm[h, 0],
                s=m[h, 0],
                z0=rm[h, 1],
                z=m[h, 1],
                meta=bool(meta_ok[h]),
                range_ok=bool(range_ok[h]),
                edge_extra=excess[h].max(),
                channel=i,
                x=float(x[h, i]),
                q0=c0[i],
                q=c1[i],
                d0=ref[h, i],
                d=val[h, i],
                **dict(zip(METHODS, diff[h].max(0), strict=True)),
            )
        )
    return path, diff.max(1), meta_ok, range_ok, details


def readback(args, gold, pages):
    if (
        pages.dtype != np.uint8
        or pages.shape != gold.pages.shape
        or not np.array_equal(pages[~gold.writable], gold.pages[~gold.writable])
    ):
        raise ValueError("out-of-slot write or invalid state")
    y, _ = _batch(gold.next_qkv, pages, args[1].numpy(), args[2].numpy() + 1)
    if not np.isfinite(y).all():
        raise ValueError("nonfinite independent readback")
    return outside(y, gold.next_y, ATOL, RTOL) == 0, float(np.max(np.abs(y - gold.next_y)))


def fit(training, mask):
    # One complete call is withheld if any head falls outside the visible set.
    used = [(path, scores) for path, scores in training if ((path & mask) > 0).all()]
    changes = sum(int(((p & 1) == 0).sum()) for p, _ in used)
    maxima = np.concatenate([s for _, s in used]).max(0).tolist() if used else None
    return dict(calls=len(used), changes=changes, maxima=maxima, limits=maxima if changes else None)


def decide(path, scores, ok, mask, limits):
    unknown = (path & mask) == 0
    if not unknown.any():
        return ["known"] * 3
    if not ok:
        return ["review"] * 3
    if limits is None:
        return ["uncalibrated"] * 3
    return ["candidate" if q else "review" for q in (scores[unknown] <= limits).all(0)]


def evaluate(key, data, read_ok, max_read, limits):
    path, scores, meta_ok, range_ok, details = data
    ok = bool(read_ok and meta_ok.all() and range_ok.all())
    row = dict(
        **key,
        heads=len(path),
        mismatch=len(details),
        meta=bool(meta_ok.all()),
        range_ok=bool(range_ok.all()),
        read_ok=read_ok,
        max_read=max_read,
        **dict(zip(METHODS, scores.max(0), strict=True)),
    )
    # Standalone scores cover every head, even ones exactly matching the Oracle.
    worst = int(scores[:, 2].argmax())
    row.update(
        C_row=worst // 16, C_kv="KV"[(worst % 16) // 8], C_head=worst % 8, C_exact=bool(path[worst] & 1)
    )
    raw = decide(path, scores, ok, 0, limits["all"]["limits"])
    row.update({"single_" + m: v for m, v in zip(METHODS, raw, strict=True)})
    for name, mask in VISIBLE.items():
        row[name + "_unknown"] = int(((path & mask) == 0).sum())
        verdict = decide(path, scores, ok, mask, limits[name]["limits"])
        row.update({name + "_" + m: v for m, v in zip(METHODS, verdict, strict=True)})
    return row, [dict(**key, **info) for info in details]
