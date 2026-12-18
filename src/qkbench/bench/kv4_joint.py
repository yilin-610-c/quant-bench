"""Single-step KV4 acceptance. Match one complete representation per head, then read it back."""

from functools import lru_cache
import hashlib

import numpy as np
from safetensors.numpy import load_file

from .catalog import CATALOG
from .kv4 import _batch, compare
from .kv4_oracle import encode, fields

METHOD = "kv4-joint-v1"
ACCEPT = frozenset(("matched", "accepted"))


@lru_cache(maxsize=1)
def _coefficients():
    # Fixed math constants only, generated without examples by validation/qserve/kv4_coefficients.py.
    path = CATALOG / "qserve_kv4/rope_sm90.safetensors"
    cs = load_file(str(path))["cos_sin"]
    if (
        cs.shape != (191, 64, 2)
        or cs.dtype != np.float32
        or hashlib.sha256(cs.tobytes()).hexdigest()
        != "fc05a1da653724bae5dc45c4b2f66a3e524bc150d567b729099efc0a18937cf4"
    ):
        raise ValueError("incorrect H100 RoPE constants")
    cs.setflags(write=False)
    return cs


def apply_fast(k, cs):
    """Mirror the two fused operations in the pinned sm_90 CUDA fast-math probe."""
    a, b = np.split(k.astype(np.float64), 2, -1)
    c, s = cs[:, None, :, 0], cs[:, None, :, 1]
    left = a * c - (b * s).astype(np.float32)
    right = (b * c).astype(np.float32) + a * s
    return np.concatenate([left, right], -1).astype(np.float32).astype(np.float16)


def fast_rotation(k, lengths):
    return apply_fast(k, _coefficients()[lengths])


def outside(y, ref, atol, rtol):
    if y.shape != ref.shape or not np.isfinite(ref).all():
        raise ValueError("invalid shapes or oracle")
    return int(
        np.count_nonzero(
            ~(np.abs(y.astype(np.float64) - ref) <= atol + rtol * np.abs(ref))
        )
    )


def midround(k, pos):
    # FP64 evaluation followed by FP32 then FP16. Only the conversion differs.
    a, b = np.split(k.astype(np.float64), 2, -1)
    phase = pos * np.power(500000.0, -np.arange(64) / 64)
    c, s = np.cos(phase), np.sin(phase)
    return (
        np.concatenate((a * c - b * s, b * c + a * s), -1)
        .astype(np.float32)
        .astype(np.float16)
    )


def pack(groups, rot, args):
    _, ids, lengths, _ = [t.numpy() for t in args]
    pages = groups.copy()
    for row, n in enumerate(lengths):
        for field, val in zip(
            fields(pages[ids[row, 0, n // 64]]), encode(rot[row]), strict=True
        ):
            field[:, n % 64] = val
    return pages


def slots(cache, args):
    """Each row contains the 64 packed bytes, FP16 scale and FP16 zero of one head."""
    _, ids, ns, _ = [t.numpy() for t in args]
    return np.concatenate(
        [
            np.concatenate(
                [
                    f[:, n % 64].copy().view(np.uint8).reshape(8, -1)
                    for f in fields(cache[idx])
                ],
                1,
            )
            for pages, n in zip(ids, ns, strict=True)
            for idx in pages[:, n // 64]
        ]
    )


def rebuild(rows, args):
    _, ids, ns, base = [t.numpy() for t in args]
    cache = base.view(np.uint8).copy()
    for row, (pages, n) in enumerate(zip(ids, ns, strict=True)):
        for kv, idx in enumerate(pages[:, n // 64]):
            i = 16 * row + 8 * kv
            group = rows[i : i + 8]
            dst = fields(cache[idx])
            dst[0][:, n % 64] = group[:, :64]
            meta = group[:, 64:].copy().view("<f2")
            dst[1][:, n % 64], dst[2][:, n % 64] = meta[:, 0], meta[:, 1]
    return cache


def _match_heads(args, gold, actual):
    """Pick the first complete matching tuple. Prefer the original write if indistinguishable."""
    target = slots(actual, args)
    selected = slots(gold.pages, args)
    unknown = (target != selected).any(axis=1)
    counts = {"fp32": 0, "fast": 0}
    if unknown.any():
        k = args[0].numpy()[:, 4096:5120].reshape(-1, 8, 128)
        lengths = args[2].numpy()
        for path in counts:
            rotated = (
                np.stack([midround(x, n) for x, n in zip(k, lengths, strict=True)])
                if path == "fp32"
                else fast_rotation(k, lengths)
            )
            for index in np.flatnonzero(unknown):
                row, head = divmod(index, 16)
                if head >= 8:
                    continue  # V has no rotation variant.
                try:
                    fields_for_head = encode(rotated[row, head : head + 1])
                except ValueError:
                    continue  # An out-of-domain alternative cannot invalidate other heads.
                variant = np.concatenate([f.view(np.uint8).ravel() for f in fields_for_head])
                if np.array_equal(target[index], variant):
                    selected[index] = variant
                    counts[path] += 1
                    unknown[index] = False
            if not unknown.any():
                break
    return selected, int(unknown.sum()), counts


def judge(args, gold, output, state, policy):
    """Keep exact-match diagnostics separate from the numerical decision."""
    report = compare(args, gold, output, state)
    structural = report["status"] != "failed"
    failed = outside(output.numpy(), gold.y, policy.atol, policy.rtol)
    actual = state.numpy().view(np.uint8)
    exact = np.array_equal(actual, gold.pages)
    report.update(
        cache_equal=exact,
        output_violations=failed,
        state_ok=False,
        unknown_heads=None,
        fp32_heads=0,
        fast_heads=0,
    )
    if not structural:
        return report
    if exact:
        # compare() has already read the actual buffer with an independent reader.
        report.update(unknown_heads=0, state_ok=report["readback"]["max_abs"] == 0)
    else:
        selected, missing, counts = _match_heads(args, gold, actual)
        report.update(
            unknown_heads=missing, fp32_heads=counts["fp32"], fast_heads=counts["fast"]
        )
        if not missing:
            # The next token is read only by the evaluator, never given to the candidate.
            legal = rebuild(selected, args)
            ids, lengths = args[1].numpy(), args[2].numpy()
            read = _batch(gold.next_qkv, actual, ids, lengths + 1)[0]
            expected = _batch(gold.next_qkv, legal, ids, lengths + 1)[0]
            report["state_ok"] = np.array_equal(actual, legal) and np.array_equal(
                read, expected
            )
    if failed:
        report["status"] = "failed"
    elif report["unknown_heads"]:
        report["status"] = "review"
    elif not report["state_ok"]:
        report["status"] = "failed"
    elif report["status"] != "matched":
        report["status"] = "accepted"
    return report


def verified(checks):
    """Both inputs, each replayed twice. A review is never eligible."""
    return (
        len(checks) == 4
        and [c.get("replay") for c in checks] == [0, 1, 0, 1]
        and checks[0].get("seed") == checks[1].get("seed")
        and checks[2].get("seed") == checks[3].get("seed")
        and checks[0].get("seed") != checks[2].get("seed")
        and all(
            c.get("status") in ACCEPT
            and c.get("output_violations") == 0
            and c.get("state_ok") is True
            for c in checks
        )
    )
