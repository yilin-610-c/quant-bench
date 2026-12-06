"""E1: how often do production-style A8 quantizer arithmetics flip codes, and what
does that do to the output relative to (a) the 2-ULP gate and (b) A8 quantization error.
CPU only; numpy float32 ops are IEEE correctly rounded, so each variant is emulated exactly.
"""
import sys
import numpy as np
sys.path.insert(0, "/home/lyl610/year4courses/fyp/kernel-agent-bench/src")
from qkbench.tasks.c1c2 import reference as ref
from qkbench.harness.check import ulp_distance

F32 = np.float32


def make_weight(rng, n, k):
    h = k // 128
    q = rng.integers(0, 16, size=(n, k))
    z = rng.integers(4, 12, size=(n, h))
    b = rng.integers(1, 9, size=(n, h))
    qW = (q[:, 0::2] + 16 * q[:, 1::2]).astype(np.uint8)
    sW = (rng.uniform(0.5, 1.5, size=n) * 1e-3).astype(F32)
    return ref.Weight(qW, b.astype(np.uint8), z.astype(np.uint8), sW)


def make_x(rng, m, k, kind):
    x = rng.standard_normal((m, k))
    if kind == "outlier":          # LLM-like: ~1% persistent channels, 20-60x larger
        ch = rng.choice(k, size=k // 100, replace=False)
        x[:, ch] *= rng.uniform(20, 60, size=ch.size)
    elif kind == "laplace":
        x = rng.laplace(size=(m, k))
    return x.astype(np.float16)


def quant(x, variant):
    x32 = x.astype(F32)
    amax = np.abs(x32).max(axis=1)
    s = (amax / F32(127)).astype(F32)                       # spec RN32(amax/127)
    s_dec = s
    if variant == "spec":
        u = x32 / s[:, None]
    elif variant == "recip_quotient":                       # x * RN32(1/s)
        u = x32 * (F32(1) / s)[:, None]
    elif variant == "qserve_like":                          # x * RN32(127/amax), decode FP16(amax/127)
        u = x32 * (F32(127) / amax)[:, None]
        s_dec = s.astype(np.float16).astype(F32)
    elif variant == "inv127_codes":                         # x * RN32(127/amax), FP32 decode scale
        u = x32 * (F32(127) / amax)[:, None]
    elif variant == "fp16_scale":                           # spec codes, FP16 decode scale
        u = x32 / s[:, None]
        s_dec = s.astype(np.float16).astype(F32)
    a = np.clip(np.rint(u), -127, 127).astype(np.int8)
    return a, s_dec


def study(kind, m=256, n=512, k=4096, seed=0):
    rng = np.random.default_rng(seed)
    w, x = make_weight(rng, n, k), make_x(rng, m, k, kind)
    r = ref.reconstruct(w)
    a0, s0 = ref.quantize(x)
    y_star = ref.c2(w, x)
    # A8 quantization error: same W_hat, unquantized X, FP64
    w_hat = r.astype(np.float64) * w.sW.astype(np.float64)[:, None]
    y_ideal = x.astype(np.float64) @ w_hat.T
    qerr = np.linalg.norm(y_star - y_ideal) / np.linalg.norm(y_ideal)
    print(f"\n== activations={kind}  M={m} N={n} K={k}   A8 quantization rel. error ||Y*-Y_fp||/||Y_fp|| = {qerr:.3e}")
    print(f"{'variant':16s} {'code flips':>10s} {'rows hit':>8s} {'out>2ULP':>9s} {'maxULP':>10s} "
          f"{'relerr vs Y*':>12s} {'ratio to qerr':>13s} {'relerr vs Y_fp':>14s} {'FP16 out differs':>16s}")
    for v in ["spec", "recip_quotient", "inv127_codes", "fp16_scale", "qserve_like"]:
        a, s = quant(x, v)
        flips = int((a != a0).sum())
        rows = int((a != a0).any(axis=1).sum())
        y = ref.exact_epilogue(ref.safe_integer_dot(a, r), s, w.sW)
        d = ulp_distance(y, y_star)
        rel = np.linalg.norm(y.astype(np.float64) - y_star) / np.linalg.norm(y_star)
        rel_fp = np.linalg.norm(y - y_ideal) / np.linalg.norm(y_ideal)
        f16 = float((y.astype(np.float16) != y_star.astype(np.float16)).mean())
        print(f"{v:16s} {flips:10d} {rows:8d} {float((d > 2).mean()):9.4f} {int(d.max()):10d} "
              f"{rel:12.3e} {rel/qerr:13.2e} {rel_fp:14.6e} {f16:16.4f}")


if __name__ == "__main__":
    for kind in ["gaussian", "laplace", "outlier"]:
        study(kind)
