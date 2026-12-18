"""CPU-only Task 2 diagnostics. No candidate imports. No verdict or policy change.

Pinned qserve-r4 e107994: benchmark/qserve_swiglu/problem_body.md and
src/qkbench/bench/{inputs.py:131-140,swiglu.py,checker.py:53-59}.
'numpy' models the evaluator's single point, 'staged' uses a high-precision
SiLU plus the required discrete rounding steps. 'outside' is a NumPy
cross-check of the provisional envelope, not the official PyTorch verdict.
"""
import argparse
from bisect import bisect_left
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import numpy as np

# Positive binary16 midpoints are exactly representable in binary64.
_HALF = np.arange(0x7c00, dtype=np.uint16).view(np.float16).astype(np.float64)
_MIDS = [Decimal.from_float(float(x)) for x in (_HALF[1:] + _HALF[:-1]) / 2]
_SILU = np.full(65536, np.nan, dtype=np.float16)


def silu16(g):
    """Evaluate each distinct gate once. Guard the half-precision midpoint."""
    bits = g.view(np.uint16)
    missing = np.isnan(_SILU) & (np.bincount(bits.ravel(), minlength=65536) > 0)
    with localcontext() as ctx:
        ctx.prec = 60
        guard = Decimal("1e-48")
        for k in np.flatnonzero(missing):
            f = float(np.uint16(k).view(np.float16))
            if abs(f) >= 24:  # The remaining magnitude is < 24*exp(-24) < 2^-25.
                _SILU[k] = f if f > 0 else -0.
                continue
            d = Decimal.from_float(f)
            value = abs(d / (1 + (-d).exp()))
            j = bisect_left(_MIDS, value - guard)
            if j != bisect_left(_MIDS, value + guard):
                raise ArithmeticError("SiLU rounding unresolved")
            _SILU[k] = -_HALF[j] if k & 32768 else _HALF[j]
    return _SILU[bits]


def nearest(q, dtype):
    """Round a rational directly with exact distances, ties to even."""
    x = dtype(float(q))
    options = [x, np.nextafter(x, dtype(-np.inf)), np.nextafter(x, dtype(np.inf))]
    return min(options, key=lambda t: (abs(q - Fraction(float(t))), t.tobytes()[0] & 1))


def staged(g, up):
    h = silu16(g)
    # Product of two binary16 operands is exact in binary32.
    v = (h.astype(np.float32) * up).astype(np.float16).astype(np.float64)
    peak = np.max(abs(v), axis=1)
    if not (np.isfinite(peak) & (peak > 0)).all():
        raise ValueError("outside domain: invalid staged peak")
    peaks = [Fraction(float(p)) for p in peak]
    scale = np.array([nearest(p / 127, np.float16) for p in peaks])
    d = np.array([nearest(127 / p, np.float32) for p in peaks])
    # Product of a binary16 value and a binary32 multiplier is exact in binary64.
    q = (v * d[:, None]).astype(np.float32)
    return (np.rint(q).clip(-128, 127).astype(np.int8), scale), (h, v, peak, d, q)


def numpy_point(gate, up):
    g = gate.astype(np.float32)
    h = (g / (1 + np.exp(-g))).astype(np.float16)
    v = (h * up).astype(np.float32)
    p = np.max(abs(v), axis=1)
    if not (np.isfinite(p) & (p > 0)).all():
        raise ValueError("outside domain: invalid evaluator peak")
    return (np.rint(v * (127 / p[:, None])).clip(-128, 127).astype(np.int8),
            (p / 127).astype(np.float16)), (h, v, p)


def envelope(gate, up, *, via_float32=True):
    # Reproduce the observed R4 CPU double -> float -> half conversion.
    # via_float32=False is a separate diagnostic, never used to grade candidates.
    def half(z):
        return (z.astype(np.float32) if via_float32 else z).astype(np.float16)
    g = gate.astype(np.float64)
    silu = g * (1 / (1 + np.exp(-g)))
    eps = np.finfo(np.float32).eps
    err = abs(silu) * (8 + 2 * abs(g)) * eps
    a, b = [half(half(z).astype(np.float64) * up).astype(np.float64)
            for z in (silu - err, silu + err)]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pmin = np.where(lo * hi <= 0, 0, np.minimum(abs(lo), abs(hi))).max(axis=1, keepdims=True)
    pmax = np.maximum(abs(lo), abs(hi)).max(axis=1, keepdims=True)
    if (pmin <= 0).any() or not np.isfinite(pmax).all():
        raise ValueError("indeterminate envelope")
    left = 127 * lo / np.where(lo < 0, pmin, pmax)
    right = 127 * hi / np.where(hi < 0, pmax, pmin)
    cb = [np.rint(z + sign * 4 * eps * abs(z)).clip(-127, 127).astype(np.int8)
          for z, sign in [(left, -1), (right, 1)]]
    sb = [half(p.ravel()/127 * (1 + sign*2*eps)).clip(2.**-24, 65504.)
          for p, sign in [(pmin, -1), (pmax, 1)]]
    return cb, sb


def diagnosis(row, col, g, up, details, base):
    h, v, peak, d, q = details
    peak_col = int(np.argmax(abs(v[row])))
    j = peak_col if col is None else col
    exact = Fraction(float(v[row,j])) * 127 / Fraction(float(peak[row]))
    return dict(peak_col=peak_col, peak=float(peak[row]), numpy_peak=float(base[2][row]),
                inspected_col=j, gate=float(g[row,j]), up=float(up[row,j]),
                h=float(h[row,j]), numpy_h=float(base[0][row,j]),
                v=float(v[row,j]), numpy_v=float(base[1][row,j]),
                multiplier_fp32=float(d[row]), q_fp32=float(q[row,j]),
                exact_ratio=str(exact), exact_ratio_is_half=(exact.denominator == 2),
                distance_to_half=abs(float(q[row,j]) % 1 - .5))


def audit(input_path, output_path=None, limit=12, codes="codes", scales="scales", xkey=None):
    """Return JSON-compatible counts and selected discrepancies, using zero-based indices."""
    with np.load(input_path, allow_pickle=False) as f:
        x = f[xkey or ("X" if "X" in f else "x")]
    with np.load(input_path if output_path is None else output_path, allow_pickle=False) as f:
        observed = (f[codes], f[scales])
    if x.ndim != 2 or x.dtype != np.float16 or min(x.shape) == 0 or x.shape[1] % 2:
        raise ValueError("expected float16 X[M,2I]")
    m, width = x.shape[0], x.shape[1] // 2
    if (observed[0].dtype != np.int8 or observed[0].shape != (m, width)
            or observed[1].dtype != np.float16 or observed[1].shape != (m,)):
        raise ValueError("expected int8 codes[M,I], float16 scales[M]")
    names = ("codes", "scales")
    summary = {n: dict.fromkeys(("elements", "vs_numpy", "vs_staged", "numpy_vs_staged",
                                "outside", "ambiguous", "numpy_outside", "staged_outside"), 0)
               for n in names}
    result = dict(rows=m, width=width, status="ok", **summary, examples=[])
    if not np.isfinite(x).all():
        return dict(rows=m, width=width, status="unresolved", reason="nonfinite X")
    with np.errstate(over="ignore", under="ignore"):
        for start in range(0, m, 16):
            sl = slice(start, start+16)
            g, up = np.split(x[sl], 2, axis=1)
            try:
                ref, base = numpy_point(g, up)
                hp, details = staged(g, up)
                bounds = envelope(g, up)
                if (hp[1] == 0).any() or (ref[1] == 0).any():
                    raise ValueError("outside domain: zero scale")
            except (ValueError, ArithmeticError) as exc:
                return dict(rows=m, width=width, status="unresolved", row_block=start, reason=str(exc))
            for name, obs, pt, high, (lo, hi) in zip(names, observed, ref, hp, bounds):
                value = obs[sl]
                outside = ~np.isfinite(value) | (value < lo) | (value > hi)
                stats = summary[name]
                stats["elements"] += int(value.size)
                for key, mask in (("vs_numpy", value != pt), ("vs_staged", value != high),
                                  ("numpy_vs_staged", pt != high), ("outside", outside),
                                  ("ambiguous", lo != hi), ("numpy_outside", (pt < lo) | (pt > hi)),
                                  ("staged_outside", (high < lo) | (high > hi))):
                    stats[key] += int(np.count_nonzero(mask))
                diff = (value != pt) | (value != high) | outside
                for pos in np.argwhere(diff)[:max(0, limit - len(result["examples"]))]:
                    idx = tuple(map(int, pos))
                    r, j = idx[0], idx[1] if len(idx) > 1 else None
                    result["examples"].append(dict(field=name, row=start+r, col=j,
                        observed=value[idx].item() if np.isfinite(value[idx]) else None,
                        numpy=pt[idx].item(), staged=high[idx].item(), outside=bool(outside[idx]),
                        interval=[lo[idx].item(), hi[idx].item()],
                        **diagnosis(r, j, g, up, details, base)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path")
    parser.add_argument("output_path", nargs="?")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--xkey")
    parser.add_argument("--codes", default="codes")
    parser.add_argument("--scales", default="scales")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
