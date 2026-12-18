"""Cross-check the independent append on CPU before applying any frozen thresholds."""

import hashlib
import math
from pathlib import Path
import struct

import numpy as np

from qkbench.bench.catalog import digest
from .kv4_replay import get
from .kv4_acceptance import slots, unpack, outside
from .kv4_reconstruction import ATOL, RTOL, VISIBLE, references, inspect_heads, readback, public_reference
from .kv4_reconstruction_study import identity, panel, write_results


def cpu_append(args):
    """Independent rotation, scalar bit packing, page offsets and FP16 metadata."""
    x, ids, ns, initial = [t.numpy() for t in args]
    trace = x[:, 4096:].copy().reshape(-1, 16, 128)
    pages = initial.view(np.uint8).copy()
    for row, pos in enumerate(ns.tolist()):
        phase = [pos * math.pow(500000.0, -i / 64) for i in range(64)]
        c, s = [np.array([f(t) for t in phase], dtype=np.float32) for f in (math.cos, math.sin)]
        left, right = np.split(trace[row, :8].astype("f4"), 2, -1)
        trace[row, :8] = np.hstack([left * c - right * s, left * s + right * c])
        for h, y in enumerate(trace[row].astype("f4")):
            page = pages[ids[row, h // 8, pos // 64]]
            loc = (h % 8) * 64 + pos % 64
            lo, hi = min(y), max(y)
            scale = np.float16((hi - lo) / np.float32(15))
            zero = np.float16((-np.float32(15) * lo) / (hi - lo))
            scaled = y * (np.float32(1) / scale) + zero
            codes = [min(15, max(0, round(float(el)))) for el in scaled]
            page[64 * loc : 64 * (loc + 1)] = [
                a + 16 * b for a, b in zip(codes[::2], codes[1::2], strict=True)
            ]
            struct.pack_into("<e", page, 32768 + 2 * loc, float(scale))
            struct.pack_into("<e", page, 33792 + 2 * loc, float(zero))
    return trace, pages


def verify(args, gold, capture):
    trace, expected = cpu_append(args)
    if (
        trace.dtype != capture["trace"].dtype
        or trace.shape != capture["trace"].shape
        or (trace.tobytes() != capture["trace"].tobytes())
    ):
        raise ValueError("unexpected intermediate result")
    pages = capture["pages"]
    if not np.array_equal(expected, pages):
        raise ValueError("device encoding or update differs from independent CPU")
    return readback(args, gold, pages)


def analyze(corpus, study, root):
    spec = get(root / "freeze.json")
    device = root / "device"
    receipt = get(device / "complete.json")
    src = Path(__file__).with_name("kv4_append.cu").read_bytes()
    if (
        receipt["freeze"] != digest(spec)
        or spec["panel"] != receipt["panel"]
        or receipt["repetitions"] != 2
        or hashlib.sha256(src).hexdigest() != receipt["source"]
        or spec["protocol"] != get(study / "study.json")["protocol"]
        or (spec["atol"], spec["rtol"]) != (ATOL, RTOL)
        or set(spec["limits"]) != set(VISIBLE)
    ):
        raise ValueError("freeze or device mismatch")
    ref = public_reference()
    verified = []
    for name, family, args, gold in panel(corpus, study):
        if spec["panel"][name] != dict(key=identity(args), family=family, history=args[2].tolist()):
            raise ValueError("unexpected test batch")
        with np.load(device / (name + ".npz")) as result:
            ok, maximum = verify(args, gold, result)
            x, known = references(args, gold, result["fast"], ref)
            rows = slots(result["pages"], args)
            data = inspect_heads(x, known, rows)
            codes, meta = unpack(rows)
            code0, meta0 = unpack(known[0])
            loose = (
                np.abs(codes.astype(int) - code0).max() <= 1
                and outside(meta, meta0.astype(float), ATOL, RTOL) == 0
                and ok
            )
            key = dict(
                program="cuda_append",
                case=name,
                source=family,
                split="device",
                y_pass=None,
                exact=bool((data[0] & 1).all()),
                loose=bool(loose),
                joint=bool(data[0].all()),
            )
            verified.append((key, data, ok, maximum))
    if len(verified) != len(spec["panel"]):
        raise ValueError("incomplete study")
    # Only the full archive calibration is relevant to the third experiment.
    write_results(root / "verified", verified, spec["limits"])
