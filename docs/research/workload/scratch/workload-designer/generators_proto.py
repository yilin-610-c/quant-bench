#!/usr/bin/env python3
"""CPU-validated workload generator prototypes for QServe Task 1 & Task 2.

- Task 1: QServe W4A8 G128 GEMM (no bias)
    Inputs: A [M, K] int8, qweight [N, K/2] int8 (OmniServe 32x32 packed u4),
            s2_zeros [K/128, N] int8 (low8(-z*s2)), s2_scales [K/128, N] int8 (u8),
            s1_scales [N] fp16, ascales [M] fp16.
    Output: Y [M, N] fp16.
- Task 2: QServe SiluAndMulQuant (SwiGLU + dynamic per-token symmetric A8 quant)
    Input:  X [M, 2*D] fp16 (concat(gate[M, D], up[M, D])).
    Outputs: A_q [M, D] int8, ascales [M] fp16.

Design goals:
- Zero-dependency Python 3.12 stdlib CPU reference & validation engine (using exact
  IEEE-754 fp16/fp32 struct rounding + R1's compiled C++ scalar.so decoder).
- SOL-ExecBench compatible PyTorch `get_inputs(axes_and_scalars, device)` wrappers
  provided when PyTorch is available.
- Strict determinism via explicit per-workload seeds.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # Pure-Python CPU validation mode when torch is unavailable


FP16_MAX = 65504.0
FP16_MIN_NORMAL = 2.0 ** -14          # 6.103515625e-5
FP16_MIN_SUBNORMAL = 2.0 ** -24       # 5.960464477539063e-8
DEFAULT_SCALAR_SO = Path(
    "/home/lyl610/year4courses/fyp/.worktrees/qserve-r1/artifacts/qserve/scalar.so"
)


# ---------------------------------------------------------------------------
# Exact IEEE-754 FP16 / FP32 / INT8 rounding helpers
# ---------------------------------------------------------------------------

def fp16(x: float) -> float:
    """Exact IEEE-754 binary16 round-to-nearest-even (overflow -> +-inf)."""
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return x
    try:
        return struct.unpack("<e", struct.pack("<e", float(x)))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def fp32(x: float) -> float:
    """Exact IEEE-754 binary32 round-to-nearest-even."""
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", float(x)))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def rni_sat_s8(x: float) -> int:
    """Models PTX `cvt.rni.sat.s8.f32`: round-to-nearest-even, saturate [-128, 127]."""
    if math.isnan(x):
        # PTX ISA converts NaN -> 0 for integer targets, though callers must avoid NaN.
        return 0
    if x >= 127.0:
        return 127
    if x <= -128.0:
        return -128
    return int(round(x))


def u8_to_s8(v: int) -> int:
    v &= 0xFF
    return v - 256 if v >= 128 else v


def s8_to_u8(v: int) -> int:
    return v & 0xFF


def student_t(rng: random.Random, df: float) -> float:
    """Draw Student-t(df) using normal / sqrt(chi2 / df) with stdlib only."""
    z = rng.gauss(0.0, 1.0)
    # Gamma(k=df/2, theta=2) == chi2(df)
    chi2 = rng.gammavariate(df * 0.5, 2.0)
    return z / math.sqrt(chi2 / df)


# ---------------------------------------------------------------------------
# Exact OmniServe G128 Packing (matches w4a8_linear.py:201-282 & scalar.cpp)
# ---------------------------------------------------------------------------

def pack_qserve_g128_py(
    q_logical: Sequence[Sequence[int]],   # [N][K], values in 0..15
    s2_logical: Sequence[Sequence[int]],  # [N][K//128], values in 1..255
    z_logical: Sequence[Sequence[int]],   # [N][K//128], values in 0..15
) -> Tuple[bytearray, bytearray, bytearray]:
    """Pack logical (q, s2, z) into OmniServe physical byte buffers.

    Returns unsigned bytearrays (qweight_u8, s2_scales_u8, s2_zeros_u8) whose
    raw bytes match int8 physical storage of shapes [N, K//2], [J, N], [J, N].
    """
    n = len(q_logical)
    k = len(q_logical[0])
    assert n >= 64 and n % 64 == 0, f"Invalid N={n}"
    assert k >= 256 and k % 128 == 0, f"Invalid K={k}"
    j = k // 128

    qweight = bytearray(n * (k // 2))
    s2_scales = bytearray(j * n)
    s2_zeros = bytearray(j * n)

    k_tiles = k // 32
    for row in range(n):
        tile = row // 32
        high = (row % 32) // 16
        quarter = (row % 16) // 8
        lane = row % 8
        meta = tile * 32 + lane * 4 + high * 2 + quarter

        s_row = s2_logical[row]
        z_row = z_logical[row]
        for g in range(j):
            s = s_row[g]
            z = z_row[g]
            assert 1 <= s <= 255, f"s2 out of u8 positive range: {s}"
            assert 0 <= z <= 15, f"z out of u4 range: {z}"
            idx = g * n + meta
            s2_scales[idx] = s & 0xFF
            s2_zeros[idx] = (-z * s) & 0xFF

        q_row = q_logical[row]
        shift = 4 * high
        for col in range(k):
            q = q_row[col]
            s = s_row[col // 128]
            z = z_row[col // 128]
            w8 = (q - z) * s
            assert 0 <= q <= 15
            assert q * s <= 255, f"Cross-lane carry violation: q={q}, s={s}"
            assert -128 <= w8 <= 127, f"Signed INT8 overflow: (q-z)*s={w8}"

            block = (tile * k_tiles + col // 32) * 512
            pidx = (
                block
                + 64 * lane
                + 16 * ((col % 16) // 4)
                + 8 * ((col % 32) // 16)
                + 4 * quarter
                + (col % 4)
            )
            qweight[pidx] |= (q & 0x0F) << shift

    return qweight, s2_scales, s2_zeros


def decode_with_r1_scalar_so(
    n: int,
    k: int,
    qweight_u8: bytearray,
    s2_scales_u8: bytearray,
    s2_zeros_u8: bytearray,
    so_path: Path = DEFAULT_SCALAR_SO,
) -> Tuple[bytes, bytes]:
    """Invoke R1's independent compiled C++ scalar decoder via ctypes."""
    lib = ctypes.CDLL(str(so_path.resolve()))
    lib.decode.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 5
    lib.decode.restype = None

    p_buf = (ctypes.c_uint8 * len(qweight_u8)).from_buffer(qweight_u8)
    s_buf = (ctypes.c_uint8 * len(s2_scales_u8)).from_buffer(s2_scales_u8)
    z_buf = (ctypes.c_uint8 * len(s2_zeros_u8)).from_buffer(s2_zeros_u8)
    codes_out = (ctypes.c_uint8 * (n * k))()
    weights_out = (ctypes.c_int8 * (n * k))()

    lib.decode(n, k, p_buf, s_buf, z_buf, codes_out, weights_out)
    return bytes(codes_out), bytes(weights_out)


# ---------------------------------------------------------------------------
# Task 1 Weight Generators: Method 1 (Constrained Logical) & Method 2 (QoQ Prog)
# ---------------------------------------------------------------------------

def gen_task1_weights_method1_constrained(
    n: int,
    k: int,
    rng: random.Random,
    s2_min: int = 2,
    s2_max: int = 16,
    include_u8_signbit_groups: bool = False,
) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[float]]:
    """Method 1: Direct constrained logical (q, s2, z, s1) synthesis.

    Guarantees q*s2 <= 255 and -128 <= (q-z)*s2 <= 127 for every group, including
    offset byte wraparound (z*s2 > 128) and optional s2=128 unsigned-byte stress.
    """
    j = k // 128
    q_log: List[List[int]] = []
    s2_log: List[List[int]] = []
    z_log: List[List[int]] = []
    s1_log: List[float] = []

    base_s1 = 1.0 / (math.sqrt(k) * 40.0)  # Matches typical W_deq std ~ 1/sqrt(K)
    for row in range(n):
        # Channel-varying positive FP16 scale
        s1 = fp16(max(FP16_MIN_NORMAL, base_s1 * math.exp(rng.gauss(0.0, 0.3))))
        s1_log.append(s1)
        s_row: List[int] = []
        z_row: List[int] = []
        q_row: List[int] = []
        for g in range(j):
            if include_u8_signbit_groups and g == j - 1 and row % 8 == 0:
                s = 128
            else:
                s = rng.randint(s2_min, s2_max)
            # Ensure non-empty feasible interval [q_low, q_high] for ANY s in [1..255]:
            # require z <= min(15, 255 // s) so q = z (w8 = 0) is always feasible.
            z_max = min(15, 255 // s)
            z = rng.randint(0, z_max)
            q_lo = max(0, z - (128 // s))
            q_hi = min(15, z + (127 // s), 255 // s)
            assert q_lo <= q_hi
            s_row.append(s)
            z_row.append(z)
            q_row.extend(rng.randint(q_lo, q_hi) for _ in range(128))
        s2_log.append(s_row)
        z_log.append(z_row)
        q_log.append(q_row)
    return q_log, s2_log, z_log, s1_log


def gen_task1_weights_method2_progressive_qoq(
    n: int,
    k: int,
    rng: random.Random,
    protective_max: int = 119,
) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[float]]:
    """Method 2: Synthetic FP weight -> 2-stage QoQ Progressive Group Quantization.

    Follows QServe paper (arXiv:2405.04532v3) Section 4.1 Eq. (4)-(5) & Fig. 6:
      Stage 1: Per-channel symmetric INT8 with protective range [-119, 119].
      Stage 2: Per-group (G=128) asymmetric UINT4 with integer s2_u8 and z_u4.
    """
    j = k // 128
    base_std = 1.0 / math.sqrt(k)
    q_log: List[List[int]] = []
    s2_log: List[List[int]] = []
    z_log: List[List[int]] = []
    s1_log: List[float] = []

    for _ in range(n):
        ch_std = base_std * math.exp(rng.gauss(0.0, 0.35))
        w_fp = [rng.gauss(0.0, ch_std) for _ in range(k)]
        amax = max(abs(v) for v in w_fp)
        s1 = fp16(max(FP16_MIN_NORMAL, amax / float(protective_max)))
        s1_log.append(s1)

        # Stage 1: protective INT8 in [-119, 119]
        w_s1 = [
            max(-protective_max, min(protective_max, int(round(v / s1))))
            for v in w_fp
        ]

        # Stage 2: per-group asymmetric UINT4 on Stage-1 integers
        s_row: List[int] = []
        z_row: List[int] = []
        q_row: List[int] = []
        for g in range(j):
            grp = w_s1[g * 128 : (g + 1) * 128]
            w_min = min(grp)
            w_max = max(grp)
            s2 = max(1, int(round((w_max - w_min) / 15.0)))
            z = max(0, min(15, int(round(-w_min / float(s2)))))
            q_lo = max(0, z - (128 // s2))
            q_hi = min(15, z + (127 // s2), 255 // s2)
            s_row.append(s2)
            z_row.append(z)
            for v in grp:
                q = int(round(v / float(s2))) + z
                q = max(q_lo, min(q_hi, q))
                q_row.append(q)
        s2_log.append(s_row)
        z_log.append(z_row)
        q_log.append(q_row)
    return q_log, s2_log, z_log, s1_log


# ---------------------------------------------------------------------------
# Activation Distributions & QServe Dynamic Per-Token A8 Quantizer
# ---------------------------------------------------------------------------

def sample_float_activations(
    m: int,
    k: int,
    rng: random.Random,
    profile: str = "post_rot_heavy_tail",
) -> List[List[float]]:
    """Sample realistic or stress floating-point activations [M, K]."""
    rows: List[List[float]] = []

    if profile == "gaussian":
        for _ in range(m):
            rows.append([rng.gauss(0.0, 1.0) for _ in range(k)])

    elif profile == "post_rot_heavy_tail":
        # Models post-RMSNorm + Hadamard-rotated block inputs (mild heavy tail, varying row scale)
        for _ in range(m):
            row_scale = 0.5 * math.exp(rng.gauss(0.0, 0.25))
            rows.append([row_scale * student_t(rng, df=5.0) for _ in range(k)])

    elif profile == "per_channel_outlier":
        # Models LLM.int8() / SmoothQuant / weakly-smoothed down_proj channel outliers (~0.2% cols)
        n_out = max(1, int(round(0.002 * k)))
        outlier_cols = set(rng.sample(range(k), n_out))
        col_scales = [
            (rng.uniform(10.0, 20.0) if c in outlier_cols else rng.uniform(0.4, 0.8))
            for c in range(k)
        ]
        for _ in range(m):
            rows.append([rng.gauss(0.0, col_scales[c]) for c in range(k)])

    elif profile == "massive_token_outlier":
        # Models Sun et al. (arXiv:2402.17762) BOS/delimiter massive token-channel spikes
        spike_tokens = {0}
        if m > 2:
            spike_tokens.add(m // 2)
            spike_tokens.add(m - 1)
        spike_cols = sorted(rng.sample(range(k), min(4, k)))
        for r in range(m):
            row = [rng.gauss(0.0, 0.5) for _ in range(k)]
            if r in spike_tokens:
                for c in spike_cols:
                    sign = -1.0 if (r + c) % 2 == 0 else 1.0
                    row[c] = sign * rng.uniform(40.0, 80.0)
            rows.append(row)

    elif profile == "multi_scale_rows":
        # Spans 3+ orders of magnitude across token rows to catch row/col scale swaps
        for r in range(m):
            exp = -2.0 + 3.5 * (r / max(1, m - 1))
            scale = 10.0 ** exp
            rows.append([rng.gauss(0.0, scale) for _ in range(k)])

    else:
        raise ValueError(f"Unknown activation profile: {profile}")
    return rows


def quantize_per_token_a8_qserve(
    x_rows: Sequence[Sequence[float]],
    zero_row_policy: str = "safe_zero",
) -> Tuple[List[List[int]], List[float]]:
    """Exact QServe quant_kernel<half, at::Half*, true> (fused_kernels.cu:58-87).

    Inputs are first cast to FP16 (matching runtime FP16 activation buffers).
    Uses unrounded FP32 amax to compute tmp_scale = 127.0f / amax, and stores
    ascales[m] = FP16_RN(amax / 127.0f).
    """
    a_rows: List[List[int]] = []
    scales: List[float] = []
    for row in x_rows:
        row_h = [fp16(v) for v in row]
        amax = fp32(max((abs(v) for v in row_h), default=0.0))
        if amax == 0.0:
            if zero_row_policy == "raw_cuda_div0":
                scales.append(fp16(0.0))
                # 127.0f / 0.0f = +inf; 0.0f * +inf = NaN -> PTX cvt.rni.sat.s8 gives 0
                a_rows.append([rni_sat_s8(fp32(v) * float("inf")) for v in row_h])
            else:
                scales.append(fp16(0.0))
                a_rows.append([0] * len(row_h))
            continue
        scale_h = fp16(fp32(amax / 127.0))
        tmp_scale = fp32(127.0 / amax)
        codes = [rni_sat_s8(fp32(fp32(v) * tmp_scale)) for v in row_h]
        scales.append(scale_h)
        a_rows.append(codes)
    return a_rows, scales


# ---------------------------------------------------------------------------
# Task 2 (SiluAndMulQuant) Generator & Unfused-FP16 vs Fused-FP32 References
# ---------------------------------------------------------------------------

def silu_fp32(x: float) -> float:
    xf = fp32(x)
    if xf < -88.0:
        return fp32(0.0)
    return fp32(xf / fp32(1.0 + fp32(math.exp(-xf))))


def ref_task2_unfused_fp16(
    x_rows: Sequence[Sequence[float]],  # [M, 2*D] fp16
) -> Tuple[List[List[int]], List[float], bool]:
    """Exact QServe baseline: activation_kernels.cu:10-30 + fused_kernels.cu:58-87."""
    m = len(x_rows)
    d = len(x_rows[0]) // 2
    inter_rows: List[List[float]] = []
    has_nonfinite = False
    for r in range(m):
        row = x_rows[r]
        inter: List[float] = []
        for j in range(d):
            g = fp16(row[j])
            u = fp16(row[d + j])
            sg = fp16(silu_fp32(g))        # activation_kernels.cu:12 casts silu to T=half!
            prod = fp16(fp32(sg) * fp32(u))  # materialized in FP16 HBM buffer!
            if not math.isfinite(prod):
                has_nonfinite = True
            inter.append(prod)
        inter_rows.append(inter)
    codes, scales = quantize_per_token_a8_qserve(inter_rows, zero_row_policy="raw_cuda_div0")
    return codes, scales, has_nonfinite


def ref_task2_fused_fp32(
    x_rows: Sequence[Sequence[float]],  # [M, 2*D] fp16
) -> Tuple[List[List[int]], List[float], List[List[float]]]:
    """Fused FP32 candidate semantics: keeps silu(g)*u in FP32 before per-token quant."""
    m = len(x_rows)
    d = len(x_rows[0]) // 2
    codes_all: List[List[int]] = []
    scales: List[float] = []
    scaled_pre_round: List[List[float]] = []
    for r in range(m):
        row = x_rows[r]
        h = [fp32(silu_fp32(fp16(row[j])) * fp32(fp16(row[d + j]))) for j in range(d)]
        amax = max((abs(v) for v in h), default=0.0)
        if amax == 0.0:
            scales.append(fp16(0.0))
            codes_all.append([0] * d)
            scaled_pre_round.append([0.0] * d)
            continue
        scales.append(fp16(fp32(amax / 127.0)))
        tmp = fp32(127.0 / amax)
        pre = [fp32(v * tmp) for v in h]
        scaled_pre_round.append(pre)
        codes_all.append([rni_sat_s8(v) for v in pre])
    return codes_all, scales, scaled_pre_round


def gen_task2_inputs_py(
    m: int,
    d: int,
    seed: int,
    profile: str = "swiglu_channel_outlier",
    fp16_intermediate_cap: float = 32768.0,
) -> List[List[float]]:
    """Generate FP16 [M, 2*D] gate+up inputs with explicit FP16-product safety control."""
    rng = random.Random(seed)
    rows: List[List[float]] = []

    if profile == "swiglu_channel_outlier":
        n_out = max(1, int(round(0.002 * d)))
        out_cols = set(rng.sample(range(d), n_out))
        for _ in range(m):
            gate = [
                fp16(rng.gauss(0.0, 8.0 if j in out_cols else 1.0)) for j in range(d)
            ]
            up = [
                fp16(rng.gauss(0.0, 8.0 if j in out_cols else 1.0)) for j in range(d)
            ]
            # Guarantee |silu(g)*u| <= fp16_intermediate_cap so unfused FP16 never overflows
            for j in range(d):
                prod = abs(silu_fp32(gate[j]) * up[j])
                if prod > fp16_intermediate_cap:
                    shrink = math.sqrt(fp16_intermediate_cap / prod) * 0.95
                    gate[j] = fp16(gate[j] * shrink)
                    up[j] = fp16(up[j] * shrink)
            rows.append(gate + up)

    elif profile == "massive_token_outlier":
        spike_tokens = {0, m - 1} if m > 1 else {0}
        for r in range(m):
            gate = [fp16(rng.gauss(0.0, 1.0)) for _ in range(d)]
            up = [fp16(rng.gauss(0.0, 1.0)) for _ in range(d)]
            if r in spike_tokens:
                # Plant negative massive spike safely below FP16_MAX (65504)
                j_spike = d - 1 if r == m - 1 else (d // 2)
                gate[j_spike] = fp16(80.0)
                up[j_spike] = fp16(-400.0)  # silu(80)*(-400) = -32000.0
            rows.append(gate + up)

    elif profile == "witness_latecol_tiesafe":
        # Deterministic tie-safe witness: every code is >= 0.15 away from k + 0.5,
        # and unique row extreme is NEGATIVE at the final column j = d - 1!
        # Uses g = 20.0 (where silu(20) == 20.0 exact in fp16 & fp32!) and exact dyadic u.
        for r in range(m):
            row_scale = 2.0 ** (r % 4)  # 1, 2, 4, 8 -> row-varying scales
            gate = [fp16(20.0)] * d
            up = [fp16(0.0)] * d
            # Unique negative extreme at last column d-1: h = -127 * row_scale
            # Pick u = -6.35 -> wait, use exact binary: g=16.0 (silu(16)=16.0 in fp16),
            # choose amax = 127 * 0.25 * row_scale = 31.75 * row_scale -> u = -31.75/16 * row_scale
            # Even simpler: g=32.0 (silu(32)=32.0 exact in fp16 & fp32!),
            # amax = 127 * 0.25 * row_scale = 31.75 * row_scale -> u_max = -127/128 * row_scale
            for j in range(d - 1):
                if j % 5 == 0:
                    # Negative gate suppression test: g = -4.0 -> silu(-4) ≈ -0.0719, tiny code
                    gate[j] = fp16(-4.0)
                    up[j] = fp16(row_scale)
                else:
                    gate[j] = fp16(32.0)
                    # Choose exact integer target code k in [-100..100] -> exact u = (k/128)*row_scale
                    k_int = ((r * 37 + j * 13) % 201) - 100
                    # Since h = 32 * (k_int/128)*row_scale = 0.25*k_int*row_scale,
                    # h * 127 / (31.75 * row_scale) = k_int EXACTLY (distance 0.5 from any tie)!
                    up[j] = fp16((k_int / 128.0) * row_scale)
            gate[d - 1] = fp16(32.0)
            up[d - 1] = fp16((-127.0 / 128.0) * row_scale)
            rows.append(gate + up)

    else:
        raise ValueError(f"Unknown Task 2 profile: {profile}")
    return rows


# ---------------------------------------------------------------------------
# SOL-ExecBench Compatible PyTorch Entrypoints (when torch is installed)
# ---------------------------------------------------------------------------

def get_inputs_task1_torch(axes_and_scalars: Dict[str, Any], device: Any) -> Dict[str, Any]:
    """SOL-compatible 2-arg custom_inputs_entrypoint for Task 1 (Method 2 + joint A8).

    Uses ambient torch RNG (seeded by SOL harness) so multi-round checks get fresh draws.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for get_inputs_task1_torch")
    m, n, k = int(axes_and_scalars["M"]), int(axes_and_scalars["N"]), int(axes_and_scalars["K"])
    j = k // 128
    # Stage 1: synthetic FP weights scaled as 1/sqrt(K) -> protective [-119, 119]
    ch_std = (1.0 / math.sqrt(k)) * torch.exp(torch.randn((n, 1), device=device) * 0.35)
    w_fp = torch.randn((n, k), device=device) * ch_std
    s1 = (w_fp.abs().amax(dim=1).clamp_min(1e-5) / 119.0).clamp_min(FP16_MIN_NORMAL).half()
    w_s1 = torch.round(w_fp / s1.float()[:, None]).clamp(-119, 119).view(n, j, 128)
    # Stage 2: per-group asymmetric u4
    w_min = w_s1.amin(dim=-1, keepdim=True)
    w_max = w_s1.amax(dim=-1, keepdim=True)
    s2 = torch.round((w_max - w_min) / 15.0).clamp_min(1.0).to(torch.int32)
    z = torch.round(-w_min / s2.float()).clamp(0, 15).to(torch.int32)
    q_lo = (z - (128 // s2)).clamp_min(0)
    q_hi = torch.minimum((z + (127 // s2)).clamp_max(15), 255 // s2)
    q = (torch.round(w_s1 / s2.float()).to(torch.int32) + z).clamp(q_lo, q_hi)

    # Exact OmniServe 32x32 packing (w4a8_linear.py:201-282); pack in uint8 then view as int8
    q_re = (
        q.reshape(n // 32, 2, 2, 8, k // 32, 2, 4, 4)
        .permute(0, 4, 3, 6, 5, 2, 7, 1)
        .contiguous()
        .to(torch.uint8)
    )
    qweight = (
        ((q_re[..., 1] << 4) | (q_re[..., 0] & 0x0F))
        .view(torch.int8)
        .reshape(n, k // 2)
        .contiguous()
    )

    def pack_meta(t_nj: Any) -> Any:
        t_jn = t_nj.squeeze(-1).transpose(0, 1).contiguous()
        return t_jn.reshape(j, n // 32, 4, 8).transpose(-2, -1).reshape(j, n).contiguous()

    s2_phys = pack_meta(s2)
    z_phys = pack_meta(z)
    s2_scales = (s2_phys & 0xFF).to(torch.uint8).view(torch.int8).contiguous()
    s2_zeros = ((-z_phys * s2_phys) & 0xFF).to(torch.uint8).view(torch.int8).contiguous()

    # Joint Float -> Dynamic per-token A8 activations
    row_scale = 0.5 * torch.exp(torch.randn((m, 1), device=device) * 0.25)
    x_fp = (torch.randn((m, k), device=device) * row_scale).half()
    amax = x_fp.float().abs().amax(dim=1).clamp_min(1e-3)
    ascales = (amax / 127.0).half()
    a_q = torch.round(x_fp.float() * (127.0 / amax[:, None])).clamp(-127, 127).to(torch.int8)
    return {
        "A": a_q.contiguous(),
        "qweight": qweight,
        "s2_zeros": s2_zeros,
        "s2_scales": s2_scales,
        "s1_scales": s1.contiguous(),
        "ascales": ascales.contiguous(),
    }


def get_inputs_task2_torch(axes_and_scalars: Dict[str, Any], device: Any) -> Dict[str, Any]:
    """SOL-compatible 2-arg custom_inputs_entrypoint for Task 2 (SwiGLU + channel outliers)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for get_inputs_task2_torch")
    m, d = int(axes_and_scalars["M"]), int(axes_and_scalars["D"])
    n_out = max(1, int(round(0.002 * d)))
    col_std = torch.ones((1, d), device=device)
    out_idx = torch.randperm(d, device=device)[:n_out]
    col_std[:, out_idx] = 8.0
    gate = torch.randn((m, d), device=device) * col_std
    up = torch.randn((m, d), device=device) * col_std
    # Cap |silu(g)*u| <= 32768 to keep FP16 intermediate safely finite
    prod = (torch.nn.functional.silu(gate) * up).abs()
    over = prod > 32768.0
    if over.any():
        shrink = torch.where(over, torch.sqrt(32768.0 / prod.clamp_min(1.0)) * 0.95, 1.0)
        gate = gate * shrink
        up = up * shrink
    x = torch.cat([gate, up], dim=-1).half().contiguous()
    return {"X": x}


# ---------------------------------------------------------------------------
# CPU Self-Validation Suite (runs with Python 3.12 stdlib + R1 scalar.so)
# ---------------------------------------------------------------------------

def _sha256_bytes(*chunks: bytes) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()[:16]


def run_cpu_validation() -> Dict[str, Any]:
    report: Dict[str, Any] = {}

    # 1. Task 1 Method 1 & Method 2 packing round-trip against R1 compiled C++ scalar.so
    t1_checks = []
    for label, mode, n, k, seed in [
        ("m1_realistic_s2_2_16", "m1", 64, 256, 1001),
        ("m1_u8_signbit_s2_128", "m1_u8", 128, 384, 1002),
        ("m2_progressive_qoq_64x256", "m2", 64, 256, 2001),
        ("m2_progressive_qoq_192x512", "m2", 192, 512, 2002),
    ]:
        rng = random.Random(seed)
        if mode == "m1":
            q, s2, z, s1 = gen_task1_weights_method1_constrained(n, k, rng, 2, 16, False)
        elif mode == "m1_u8":
            q, s2, z, s1 = gen_task1_weights_method1_constrained(n, k, rng, 9, 16, True)
        else:
            q, s2, z, s1 = gen_task1_weights_method2_progressive_qoq(n, k, rng)

        qw, s2b, z2b = pack_qserve_g128_py(q, s2, z)
        dec_q, dec_w_raw = decode_with_r1_scalar_so(n, k, qw, s2b, z2b)

        expected_q = bytes(v for row in q for v in row)
        expected_w = [((q[r][c] - z[r][c // 128]) * s2[r][c // 128]) for r in range(n) for c in range(k)]
        dec_w = [u8_to_s8(b) for b in dec_w_raw]
        assert dec_q == expected_q, f"{label}: U4 code mismatch vs R1 scalar.so!"
        assert dec_w == expected_w, f"{label}: W8 mismatch vs R1 scalar.so!"

        all_s2 = [v for row in s2 for v in row]
        wrap_cnt = sum(1 for r in range(n) for g in range(k // 128) if z[r][g] * s2[r][g] > 128)
        u8_sign_cnt = sum(1 for v in all_s2 if v >= 128)
        max_qs = max(q[r][c] * s2[r][c // 128] for r in range(n) for c in range(k))
        assert max_qs <= 255
        assert min(dec_w) >= -128 and max(dec_w) <= 127

        # Determinism check
        rng2 = random.Random(seed)
        if mode == "m1":
            q2, s2_2, z2, _ = gen_task1_weights_method1_constrained(n, k, rng2, 2, 16, False)
        elif mode == "m1_u8":
            q2, s2_2, z2, _ = gen_task1_weights_method1_constrained(n, k, rng2, 9, 16, True)
        else:
            q2, s2_2, z2, _ = gen_task1_weights_method2_progressive_qoq(n, k, rng2)
        qw2, s2b2, z2b2 = pack_qserve_g128_py(q2, s2_2, z2)
        assert _sha256_bytes(qw, s2b, z2b) == _sha256_bytes(qw2, s2b2, z2b2)

        # Quick end-to-end GEMM output finiteness check with joint A8 activations (M=4)
        a_fp = sample_float_activations(4, k, random.Random(seed + 99), "post_rot_heavy_tail")
        a_q, asc = quantize_per_token_a8_qserve(a_fp)
        y_vals = []
        for mr in range(4):
            arow = a_q[mr]
            asc_f = fp32(asc[mr])
            for nr in range(n):
                base_idx = nr * k
                dot = sum(arow[c] * dec_w[base_idx + c] for c in range(k))
                gain = fp32(fp32(s1[nr]) * asc_f)
                yv = fp16(fp32(fp32(float(dot)) * gain))
                assert math.isfinite(yv), f"{label}: non-finite GEMM output Y!"
                y_vals.append(yv)

        t1_checks.append({
            "case": label,
            "shape": [n, k],
            "scalar_so_exact_match": True,
            "s2_range": [min(all_s2), max(all_s2)],
            "w8_range": [min(dec_w), max(dec_w)],
            "max_qs": max_qs,
            "offset_wrap_groups": wrap_cnt,
            "u8_signbit_groups": u8_sign_cnt,
            "gemm_m4_y_finite": True,
            "gemm_m4_y_absmax": round(max(abs(v) for v in y_vals), 4),
            "digest": _sha256_bytes(qw, s2b, z2b),
        })
    report["task1_weight_packing_vs_r1_scalar_so"] = t1_checks

    # 2. Task 1 Joint Float->A8 Activation stats vs Naive Uniform INT8
    act_stats = []
    for prof in ["gaussian", "post_rot_heavy_tail", "per_channel_outlier", "massive_token_outlier"]:
        rng = random.Random(3001)
        x_fp = sample_float_activations(16, 512, rng, prof)
        a_q, asc = quantize_per_token_a8_qserve(x_fp)
        flat_a = [v for row in a_q for v in row]
        mean_abs = sum(abs(v) for v in flat_a) / len(flat_a)
        std_a = math.sqrt(sum(v * v for v in flat_a) / len(flat_a))
        small_frac = sum(1 for v in flat_a if abs(v) <= 1) / len(flat_a)
        all_hit_127 = all(max(abs(v) for v in row) == 127 for row in a_q)
        act_stats.append({
            "profile": prof,
            "all_rows_max_abs_eq_127": all_hit_127,
            "mean_abs_code": round(mean_abs, 2),
            "rms_code": round(std_a, 2),
            "frac_in_minus1_0_plus1": round(small_frac, 4),
            "ascales_min_max": [round(min(asc), 6), round(max(asc), 6)],
            "ascales_ratio": round(max(asc) / max(min(asc), 1e-12), 2),
        })
    report["task1_joint_a8_activation_stats"] = act_stats

    # 3. Task 2 Standard/Outlier/Tie-Safe Witness: Unfused FP16 vs Fused FP32
    t2_checks = []
    for prof, m, d, seed in [
        ("swiglu_channel_outlier", 8, 512, 4001),
        ("massive_token_outlier", 8, 512, 4002),
        ("witness_latecol_tiesafe", 8, 11008, 4003),
    ]:
        x_rows = gen_task2_inputs_py(m, d, seed, prof)
        c_unfused, s_unfused, nonfin = ref_task2_unfused_fp16(x_rows)
        c_fused, s_fused, pre_fused = ref_task2_fused_fp32(x_rows)
        assert not nonfin, f"{prof}: unexpected FP16 intermediate overflow!"
        total = m * d
        diff_codes = 0
        max_code_diff = 0
        diff_outside_tieband = 0
        for r in range(m):
            for j in range(d):
                diff = abs(c_unfused[r][j] - c_fused[r][j])
                if diff > 0:
                    diff_codes += 1
                    max_code_diff = max(max_code_diff, diff)
                    frac = abs(pre_fused[r][j] - math.floor(pre_fused[r][j]) - 0.5)
                    if frac > 0.12:  # generous check for FP16 intermediate rounding (~1e-3*127)
                        diff_outside_tieband += 1
        scale_rel_max = max(
            abs(s_unfused[r] - s_fused[r]) / max(abs(s_fused[r]), 1e-12) for r in range(m)
        )
        if prof == "witness_latecol_tiesafe":
            assert diff_codes == 0, f"Tie-safe witness had {diff_codes} diffs!"
            assert scale_rel_max == 0.0, f"Tie-safe witness scale diff {scale_rel_max}!"
            # Also confirm broken reduction missing last column fails dramatically
            for r in range(m):
                assert c_fused[r][d - 1] == -127
        t2_checks.append({
            "profile": prof,
            "shape": [m, d],
            "unfused_fp16_nonfinite": nonfin,
            "code_diffs_unfused_vs_fused": diff_codes,
            "code_diff_frac": round(diff_codes / total, 6),
            "max_code_diff": max_code_diff,
            "diffs_outside_tieband": diff_outside_tieband,
            "max_scale_rel_diff": round(scale_rel_max, 6),
        })
    report["task2_unfused_fp16_vs_fused_fp32"] = t2_checks

    # 4. Task 2 Explicit Contract-Boundary Trap Demonstrations
    # Trap A: FP16 intermediate overflow (g=300, u=300 -> silu(g)*u = 90000 > 65504)
    _, s_a_unf, nonfin_a = ref_task2_unfused_fp16([[300.0, 1.0, 300.0, 1.0]])
    c_a_fus, s_a_fus, _ = ref_task2_fused_fp32([[300.0, 1.0, 300.0, 1.0]])
    # Trap B: Nonzero negative gate (g=-21, u=1.0) -> FP16 silu(-21) underflows to -0.0!
    c_b_unf, s_b_unf, _ = ref_task2_unfused_fp16([[-21.0, -21.0, 1.0, -0.5]])
    c_b_fus, s_b_fus, _ = ref_task2_fused_fp32([[-21.0, -21.0, 1.0, -0.5]])
    # Trap C: Subnormal FP16 scale total underflow (amax ~ 5e-7 < 3.785e-6)
    c_c_fus, s_c_fus, _ = ref_task2_fused_fp32([[1e-3, 0.0, 1e-3, 0.0]])
    report["task2_edge_trap_proofs"] = {
        "trap_a_fp16_intermediate_overflow": {
            "input": "gate=[300,1], up=[300,1]",
            "unfused_fp16_overflowed": nonfin_a,
            "unfused_scale": str(s_a_unf[0]),
            "fused_fp32_scale": s_a_fus[0],
            "fused_fp32_codes": c_a_fus[0],
        },
        "trap_b_neg_gate_underflow_zero_row": {
            "input": "gate=[-21,-21], up=[1.0,-0.5]",
            "unfused_fp16_scale": s_b_unf[0],
            "unfused_fp16_codes": c_b_unf[0],
            "fused_fp32_scale": s_b_fus[0],
            "fused_fp32_codes": c_b_fus[0],
        },
        "trap_c_subnormal_scale_underflow_to_zero": {
            "input": "gate=[1e-3,0], up=[1e-3,0]",
            "fused_fp16_scale": s_c_fus[0],
            "fused_fp32_codes": c_c_fus[0],
        },
    }

    # 5. Validate sample_workloads.jsonl + sample_workloads_meta.jsonl if present alongside
    wl_path = Path(__file__).parent / "sample_workloads.jsonl"
    meta_path = Path(__file__).parent / "sample_workloads_meta.jsonl"
    if wl_path.exists() and meta_path.exists():
        wls = [json.loads(line) for line in wl_path.read_text().splitlines() if line.strip()]
        metas = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
        assert len(wls) == len(metas)
        assert [w["uuid"] for w in wls] == [m["uuid"] for m in metas]
        for w in wls:
            types = {spec["type"] for spec in w["inputs"].values()}
            if "custom" in types:
                assert types == {"custom"}, f"SOL forbids mixing custom with {types}: {w['uuid']}"
        report["sample_jsonl_schema_check"] = {
            "workloads_count": len(wls),
            "meta_uuid_1to1_match": True,
            "sol_no_mix_custom_rule_passed": True,
        }

    return report


if __name__ == "__main__":
    res = run_cpu_validation()
    print(json.dumps(res, indent=2))
