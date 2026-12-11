#!/usr/bin/env python3
"""Reproducible CPU statistics for real Llama-3-8B QServe W4A8 G128 projections.

Reads ONLY from the cached R1 artifacts directory (strictly read-only):
  /home/lyl610/year4courses/fyp/.worktrees/qserve-r1/artifacts/qserve/

Decodes packed `qweight`, `s2_scales`, `s2_zeros`, and `s1_scales` via BOTH:
  1. R1's compiled C++ independent scalar decoder (`scalar.so`, from `validation/qserve/scalar.cpp`)
  2. Vectorized NumPy inverse-permutation matching R1's `validation/qserve/draft_reference.py`
     and `validation/qserve/layers.py`

Asserts 100% bit-for-bit equality across:
  - SHA-256 of all 20 raw tensors in `layer.pt` vs `manifest.json`
  - Concatenation of `q_proj`, `k_proj`, `v_proj` into `qkv_proj`
  - C++ scalar decoder vs vectorized inverse-permute decoder vs R1 `.pt["weight"]`
  - Exact integer reconstruction `(q - z) * s2 == W8_phys` with unique `z in 0..15`
  - Exact match against all summary invariants in `layers.json`

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 compute_qserve_stats.py \
      --artifacts-dir /home/lyl610/year4courses/fyp/.worktrees/qserve-r1/artifacts/qserve \
      --out-json qserve_real_weight_stats.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import pickle
import sys
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

try:
    import torch  # type: ignore
except ImportError:
    torch = None


DEFAULT_ARTIFACTS_DIR = Path(
    "/home/lyl610/year4courses/fyp/.worktrees/qserve-r1/artifacts/qserve"
)
GROUP_SIZE = 128

_STORAGE_DTYPES = {
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "ShortStorage": np.int16,
    "IntStorage": np.int32,
    "LongStorage": np.int64,
    "HalfStorage": np.float16,
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "BoolStorage": np.bool_,
}


def _round_obj(obj: Any, digits: int = 6) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return obj
        if obj == 0.0:
            return 0.0
        # Keep 6 significant digits for tiny scales (e.g. FP16 subnormals ~1e-6)
        if abs(obj) < 1e-2:
            return float(f"{obj:.6g}")
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round_obj(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_obj(v, digits) for v in obj]
    return obj


def load_pt_as_numpy(path: Path) -> Any:
    """Load a PyTorch .pt file to contiguous NumPy arrays (torch if available, else ZIP/pickle)."""
    if torch is not None:
        obj = torch.load(path, map_location="cpu", weights_only=True)

        def _convert(x: Any) -> Any:
            if isinstance(x, torch.Tensor):
                return np.array(x.detach().cpu().contiguous().numpy(), copy=True)
            if isinstance(x, dict):
                return {k: _convert(v) for k, v in x.items()}
            if isinstance(x, list):
                return [_convert(v) for v in x]
            if isinstance(x, tuple):
                return tuple(_convert(v) for v in x)
            return x

        return _convert(obj)

    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_name = next(
            n for n in names if n.endswith("/data.pkl") or n == "data.pkl"
        )
        prefix = pkl_name[: -len("data.pkl")]
        data_bytes = zf.read(pkl_name)

        class _StorageRef:
            def __init__(self, dtype: Any, key: str, numel: int):
                self.dtype = dtype
                self.key = key
                self.numel = numel
                self.buf = zf.read(f"{prefix}data/{key}")

        def _rebuild_tensor_v2(
            storage: _StorageRef,
            storage_offset: int,
            size: tuple[int, ...],
            stride: tuple[int, ...],
            requires_grad: bool,
            backward_hooks: Any,
            metadata: Any = None,
        ) -> np.ndarray:
            arr = np.frombuffer(storage.buf, dtype=storage.dtype)
            itemsize = np.dtype(storage.dtype).itemsize
            byte_strides = tuple(int(s) * itemsize for s in stride)
            sub = arr[storage_offset:]
            view = np.lib.stride_tricks.as_strided(
                sub, shape=tuple(int(d) for d in size), strides=byte_strides
            )
            return np.array(view, copy=True)

        class _SafeTorchUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in _STORAGE_DTYPES:
                    return _STORAGE_DTYPES[name]
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                raise RuntimeError(f"Disallowed pickle global: {module}.{name}")

            def persistent_load(self, saved_id: Any) -> _StorageRef:
                if not (isinstance(saved_id, tuple) and saved_id[0] == "storage"):
                    raise RuntimeError(f"Unexpected persistent_id: {saved_id}")
                _, dtype, key, _location, numel = saved_id
                return _StorageRef(dtype, str(key), int(numel))

        return _SafeTorchUnpickler(io.BytesIO(data_bytes)).load()


def decode_with_r1_scalar_so(
    lib_path: Path, qweight: np.ndarray, s2_scales: np.ndarray, s2_zeros: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Invoke R1's compiled scalar.so (from validation/qserve/scalar.cpp) via ctypes."""
    q_c = np.ascontiguousarray(qweight, dtype=np.int8)
    s_c = np.ascontiguousarray(s2_scales, dtype=np.int8)
    z_c = np.ascontiguousarray(s2_zeros, dtype=np.int8)
    n, half_k = q_c.shape
    k = 2 * half_k
    codes = np.empty((n, k), dtype=np.uint8)
    weights = np.empty((n, k), dtype=np.int8)
    fn = ctypes.CDLL(str(lib_path.resolve())).decode
    fn.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5
    fn.restype = None
    fn(
        n,
        k,
        q_c.ctypes.data,
        s_c.ctypes.data,
        z_c.ctypes.data,
        codes.ctypes.data,
        weights.ctypes.data,
    )
    return codes, weights


def decode_vectorized_r1_reference(
    qweight: np.ndarray, s2_scales: np.ndarray, s2_zeros: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy mirror of R1 draft_reference.py:29-41 and layers.py:46-50."""
    n, half_k = qweight.shape
    k = 2 * half_k
    j = k // GROUP_SIZE
    assert n % 32 == 0 and k % GROUP_SIZE == 0

    packed = qweight.view(np.uint8)
    pair = np.stack((packed & 0x0F, (packed >> 4) & 0x0F), axis=-1)
    tiled = pair.reshape(n // 32, k // 32, 8, 4, 2, 2, 4, 2)
    codes = np.ascontiguousarray(
        tiled.transpose(0, 7, 5, 2, 1, 4, 3, 6).reshape(n, k), dtype=np.uint8
    )

    order = np.arange(n, dtype=np.int64)
    meta = (order // 32) * 32 + (order % 8) * 4 + ((order % 32) // 16) * 2 + ((order % 16) // 8)
    s2_u8 = np.ascontiguousarray((s2_scales[:, meta].T.astype(np.int32)) & 0xFF)
    off_u8 = np.ascontiguousarray((s2_zeros[:, meta].T.astype(np.int32)) & 0xFF)

    phys_s = s2_scales.reshape(j, n // 32, 8, 4).transpose(0, 1, 3, 2).reshape(j, n).T
    assert np.array_equal((phys_s.astype(np.int32)) & 0xFF, s2_u8)

    raw = (
        codes.reshape(n, j, GROUP_SIZE).astype(np.int32) * s2_u8[:, :, None]
        + off_u8[:, :, None]
    ) & 0xFF
    w8 = np.where(raw < 128, raw, raw - 256).astype(np.int8).reshape(n, k)
    return codes, s2_u8, off_u8, w8


def recover_unique_zeros(
    codes: np.ndarray, s2_u8: np.ndarray, off_u8: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    """Recover unique logical UINT4 zero-point z in 0..15 per group (mirrors R1 layers.py:50-58)."""
    n, k = codes.shape
    j = k // GROUP_SIZE
    groups = codes.reshape(n, j, GROUP_SIZE)
    q_min = groups.min(axis=-1).astype(np.int32)
    q_max = groups.max(axis=-1).astype(np.int32)

    match = np.zeros_like(s2_u8, dtype=np.int32)
    zero = np.zeros_like(s2_u8, dtype=np.int32)
    for zp in range(16):
        ok = (
            (((-zp * s2_u8) & 0xFF) == off_u8)
            & ((q_min - zp) * s2_u8 >= -128)
            & ((q_max - zp) * s2_u8 <= 127)
        )
        zero[ok] = zp
        match += ok.astype(np.int32)

    invalid = (match == 0) | (q_max * s2_u8 > 255) | (s2_u8 == 0)
    summary = {
        "no_z": int((match == 0).sum()),
        "multi_z": int((match > 1).sum()),
        "unique_z": int((match == 1).sum()),
        "invalid": int(invalid.sum()),
    }
    return zero, summary


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    xm = xf - xf.mean()
    ym = yf - yf.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(xm, ym) / denom)


def _average_ranks(a: np.ndarray) -> np.ndarray:
    x = np.asarray(a).ravel()
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    change = np.empty(n + 1, dtype=np.bool_)
    change[0] = True
    change[1:-1] = sx[1:] != sx[:-1]
    change[-1] = True
    bounds = np.flatnonzero(change)
    starts, ends = bounds[:-1], bounds[1:]
    avg = 0.5 * (starts + ends - 1) + 1.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(_average_ranks(x), _average_ranks(y))


_STD_Q_PROBS = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0]
_STD_Q_LABELS = ["min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max"]


def moments_from_counts(
    values: np.ndarray,
    counts: np.ndarray,
    extra_tail: bool = False,
) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(counts, dtype=np.int64)
    total = int(c.sum())
    w = c / float(total)
    mean = float(np.dot(w, v))
    diff = v - mean
    var = float(np.dot(w, diff * diff))
    std = math.sqrt(max(var, 0.0))
    skew = float(np.dot(w, diff**3) / (std**3)) if std > 0 else 0.0
    ex_kurt = float(np.dot(w, diff**4) / (std**4) - 3.0) if std > 0 else 0.0

    cdf = np.cumsum(c)
    probs = (
        [0.0, 0.001, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999, 1.0]
        if extra_tail
        else _STD_Q_PROBS
    )
    labels = (
        ["min", "p00_1", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "p99_9", "max"]
        if extra_tail
        else _STD_Q_LABELS
    )
    q_dict: dict[str, float] = {}
    for label, p in zip(labels, probs):
        pos = p * (total - 1)
        lo_i, hi_i = int(math.floor(pos)), int(math.ceil(pos))
        frac = pos - lo_i
        v_lo = float(v[int(np.searchsorted(cdf, lo_i, side="right"))])
        v_hi = float(v[int(np.searchsorted(cdf, hi_i, side="right"))])
        q_dict[label] = v_lo * (1.0 - frac) + v_hi * frac

    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "excess_kurtosis": ex_kurt,
        "quantiles": q_dict,
    }


def continuous_summary(arr: np.ndarray, chunk_moments: bool = False) -> dict[str, Any]:
    x = np.asarray(arr).ravel()
    n = int(x.size)
    if chunk_moments and n > 4_000_000:
        chunk = 4_000_000
        s1 = s2_raw = 0.0
        for i in range(0, n, chunk):
            c = x[i : i + chunk].astype(np.float64)
            s1 += float(c.sum())
            s2_raw += float(np.dot(c, c))
        mean = s1 / n
        rms = math.sqrt(s2_raw / n)
        m2 = m3 = m4 = 0.0
        for i in range(0, n, chunk):
            d = x[i : i + chunk].astype(np.float64) - mean
            d2 = d * d
            m2 += float(d2.sum())
            m3 += float((d2 * d).sum())
            m4 += float((d2 * d2).sum())
        std = math.sqrt(max(m2 / n, 0.0))
        skew = (m3 / n) / (std**3) if std > 0 else 0.0
        ex_kurt = (m4 / n) / (std**4) - 3.0 if std > 0 else 0.0
        xs = np.sort(x)
    else:
        xf = x.astype(np.float64)
        mean = float(xf.mean())
        rms = math.sqrt(float(np.mean(xf * xf)))
        d = xf - mean
        d2 = d * d
        std = math.sqrt(max(float(np.mean(d2)), 0.0))
        skew = float(np.mean(d2 * d) / (std**3)) if std > 0 else 0.0
        ex_kurt = float(np.mean(d2 * d2) / (std**4) - 3.0) if std > 0 else 0.0
        xs = np.sort(xf)

    q_dict: dict[str, float] = {}
    for label, p in zip(_STD_Q_LABELS, _STD_Q_PROBS):
        pos = p * (n - 1)
        lo_i, hi_i = int(math.floor(pos)), int(math.ceil(pos))
        frac = pos - lo_i
        q_dict[label] = float(float(xs[lo_i]) * (1.0 - frac) + float(xs[hi_i]) * frac)

    return {
        "mean": mean,
        "std": std,
        "rms": rms,
        "skewness": skew,
        "excess_kurtosis": ex_kurt,
        "quantiles": q_dict,
    }


def _small_q(arr: np.ndarray, probs: tuple[float, ...], labels: tuple[str, ...]) -> dict[str, float]:
    vals = np.quantile(np.asarray(arr, dtype=np.float64), probs)
    return {k: float(v) for k, v in zip(labels, vals)}


def analyze_slice(
    name: str,
    codes: np.ndarray,
    w8: np.ndarray,
    s2: np.ndarray,
    z: np.ndarray,
    off_u8: np.ndarray,
    s1_f16: np.ndarray,
    head_dim: int | None = None,
    include_s2_tables: bool = True,
) -> dict[str, Any]:
    n, k = codes.shape
    j = k // GROUP_SIZE
    num_weights = n * k
    num_groups = n * j

    codes_g = codes.reshape(n, j, GROUP_SIZE)
    w8_g = w8.reshape(n, j, GROUP_SIZE)
    s2_i32 = s2.astype(np.int32)
    z_i32 = z.astype(np.int32)
    off_i8 = np.where(off_u8 < 128, off_u8, off_u8 - 256).astype(np.int32)
    math_neg_zs = -z_i32 * s2_i32
    s1_f64 = s1_f16.astype(np.float64)

    # 1. Exact invariants & physical byte wraparound
    w8_exact = (codes_g.astype(np.int32) - z_i32[:, :, None]) * s2_i32[:, :, None]
    w8_mismatch = int((w8_exact != w8_g.astype(np.int32)).sum())
    assert w8_mismatch == 0

    qs_prod = codes_g.astype(np.int32) * s2_i32[:, :, None]
    qs_max = int(qs_prod.max())
    qs_gt_127 = int((qs_prod > 127).sum())
    qs_gt_255 = int((qs_prod > 255).sum())
    assert qs_gt_255 == 0
    grp_has_qs_gt_127 = int((qs_prod.max(axis=-1) > 127).sum())

    scaled_zero_wraps_pos = int((math_neg_zs < -128).sum())
    full_cb_lower_fail = (0 - z_i32) * s2_i32 < -128
    full_cb_upper_fail = (15 - z_i32) * s2_i32 > 127
    full_cb_qs_fail = 15 * s2_i32 > 255
    full_cb_safe = ~(full_cb_lower_fail | full_cb_upper_fail | full_cb_qs_fail)

    q_min_g = codes_g.min(axis=-1).astype(np.int32)
    q_max_g = codes_g.max(axis=-1).astype(np.int32)
    upper_fail_pairs = sorted(
        {
            (int(sv), int(zv))
            for sv, zv in zip(
                s2_i32[full_cb_upper_fail].tolist(), z_i32[full_cb_upper_fail].tolist()
            )
        }
    )

    invariants = {
        "shape": [n, k],
        "group_size": GROUP_SIZE,
        "num_groups": num_groups,
        "num_weights": num_weights,
        "w8_no_wrap_mismatches": w8_mismatch,
        "max_q_times_s2": qs_max,
        "count_q_times_s2_gt_255": qs_gt_255,
        "count_q_times_s2_gt_127": qs_gt_127,
        "frac_q_times_s2_gt_127": qs_gt_127 / num_weights,
        "frac_groups_any_q_times_s2_gt_127": grp_has_qs_gt_127 / num_groups,
        "groups_s2_ge_128": int((s2_i32 >= 128).sum()),
        "groups_scaled_zero_wrap_pos": scaled_zero_wraps_pos,
        "groups_scaled_zero_eq_neg128": int((math_neg_zs == -128).sum()),
        "groups_full_cb_safe": int(full_cb_safe.sum()),
        "frac_groups_full_cb_safe": float(full_cb_safe.mean()),
        "groups_full_cb_lower_fail": int(full_cb_lower_fail.sum()),
        "groups_full_cb_upper_fail": int(full_cb_upper_fail.sum()),
        "groups_full_cb_qs_fail": int(full_cb_qs_fail.sum()),
        "full_cb_upper_fail_s2_z_pairs": [list(p) for p in upper_fail_pairs],
        "full_cb_upper_fail_max_q": (
            int(q_max_g[full_cb_upper_fail].max()) if full_cb_upper_fail.any() else None
        ),
    }

    # 2. UINT4 codes q (0..15)
    q_counts = np.bincount(codes.ravel(), minlength=16)
    q_probs = q_counts / float(num_weights)
    nz = q_probs > 0
    q_entropy = float(-(q_probs[nz] * np.log2(q_probs[nz])).sum())
    q_mom = moments_from_counts(np.arange(16), q_counts)

    q_centered = codes_g.astype(np.int32) - z_i32[:, :, None]
    qc_counts = np.bincount((q_centered + 15).ravel(), minlength=31)
    qc_mom = moments_from_counts(np.arange(-15, 16), qc_counts)

    q_span_g = q_max_g - q_min_g
    q_mean_g = codes_g.mean(axis=-1, dtype=np.float64)
    q_std_g = codes_g.std(axis=-1, dtype=np.float64)
    bitmask = np.bitwise_or.reduce((np.uint16(1) << codes_g.astype(np.uint16)), axis=-1)
    lut_popcnt = np.array([bin(i).count("1") for i in range(65536)], dtype=np.int32)
    nunique_q_g = lut_popcnt[bitmask]

    q_stats = {
        "counts": {str(i): int(q_counts[i]) for i in range(16)},
        "percentages": {str(i): float(100.0 * q_probs[i]) for i in range(16)},
        "mean": q_mom["mean"],
        "std": q_mom["std"],
        "entropy_bits": q_entropy,
        "entropy_ratio_to_4bits": q_entropy / 4.0,
        "sat_q0_frac": float(q_probs[0]),
        "sat_q15_frac": float(q_probs[15]),
        "sat_endpoints_frac": float(q_probs[0] + q_probs[15]),
        "centered_q_minus_z": {
            "mean": qc_mom["mean"],
            "std": qc_mom["std"],
            "skewness": qc_mom["skewness"],
            "excess_kurtosis": qc_mom["excess_kurtosis"],
            "frac_exact_zero": float(qc_counts[15] / num_weights),
        },
        "within_group_utilization": {
            "q_span_mean": float(q_span_g.mean()),
            "q_span_counts": {
                str(i): int(c)
                for i, c in enumerate(np.bincount(q_span_g.ravel(), minlength=16))
                if c > 0
            },
            "frac_full_span_0_to_15": float(((q_min_g == 0) & (q_max_g == 15)).mean()),
            "nunique_q_mean": float(nunique_q_g.mean()),
            "frac_all_16_codes": float((nunique_q_g == 16).mean()),
            "group_q_mean_minus_z_std": float((q_mean_g - z_i32).std()),
            "group_q_std_mean": float(q_std_g.mean()),
        },
    }

    # 3. Logical INT8 weights W8 = (q - z) * s2
    w8_counts = np.bincount((w8.astype(np.int32) + 128).ravel(), minlength=256)
    w8_mom = moments_from_counts(np.arange(-128, 128), w8_counts, extra_tail=True)
    cnt_zero = int(w8_counts[128])
    cnt_gt_119 = int((np.abs(w8.astype(np.int32)) > 119).sum())
    tail_gt_119 = {
        str(v): int(w8_counts[v + 128])
        for v in range(-128, 128)
        if abs(v) > 119 and w8_counts[v + 128] > 0
    }

    grp_w8_min = w8_g.min(axis=-1).astype(np.int32)
    grp_w8_max = w8_g.max(axis=-1).astype(np.int32)
    grp_w8_range = grp_w8_max - grp_w8_min
    grp_w8_absmax = np.maximum(np.abs(grp_w8_min), np.abs(grp_w8_max))
    grp_w8_std = w8_g.std(axis=-1, dtype=np.float64)
    ch_w8_absmax = grp_w8_absmax.max(axis=-1)
    ch_w8_std = w8.std(axis=-1, dtype=np.float64)

    w8_stats = {
        "min": int(w8.min()),
        "max": int(w8.max()),
        "mean": w8_mom["mean"],
        "std": w8_mom["std"],
        "skewness": w8_mom["skewness"],
        "excess_kurtosis": w8_mom["excess_kurtosis"],
        "quantiles": w8_mom["quantiles"],
        "count_exact_zero": cnt_zero,
        "frac_exact_zero": cnt_zero / num_weights,
        "count_eq_neg128": int(w8_counts[0]),
        "count_eq_neg127": int(w8_counts[1]),
        "count_eq_pos127": int(w8_counts[255]),
        "count_abs_gt_119": cnt_gt_119,
        "frac_abs_gt_119": cnt_gt_119 / num_weights,
        "tail_abs_gt_119_counts": tail_gt_119,
        "num_distinct_values": int((w8_counts > 0).sum()),
        "channel_absmax_w8_q": _small_q(
            ch_w8_absmax, (0.0, 0.05, 0.50, 0.95, 1.0), ("min", "p05", "p50", "p95", "max")
        ),
        "frac_ch_absmax_ge_115": float((ch_w8_absmax >= 115).mean()),
        "frac_ch_absmax_gt_119": float((ch_w8_absmax > 119).mean()),
        "group_std_w8_q": _small_q(grp_w8_std, (0.05, 0.50, 0.95), ("p05", "p50", "p95")),
    }

    # 4. Group scale s2 distribution, variance decomposition & K-group profile
    s2_max_val = int(s2_i32.max())
    s2_counts = np.bincount(s2_i32.ravel(), minlength=s2_max_val + 1)
    s2_mom = moments_from_counts(np.arange(s2_max_val + 1), s2_counts)
    s2_obs_vals = [int(v) for v in range(s2_max_val + 1) if s2_counts[v] > 0]

    ch_s2_min = s2_i32.min(axis=1)
    ch_s2_max = s2_i32.max(axis=1)
    ch_s2_mean = s2_i32.mean(axis=1, dtype=np.float64)
    ch_s2_std = s2_i32.std(axis=1, dtype=np.float64)
    ch_s2_range = ch_s2_max - ch_s2_min
    ch_s2_cv = ch_s2_std / ch_s2_mean

    s2_f64 = s2_i32.astype(np.float64)
    grand_mean_s2 = float(s2_f64.mean())
    tot_var_s2 = float(np.var(s2_f64))
    ch_effect_var = float(np.var(s2_f64.mean(axis=1)))
    kgrp_mean_s2 = s2_f64.mean(axis=0)
    grp_effect_var = float(np.var(kgrp_mean_s2))
    resid_var_s2 = float(
        np.var(s2_f64 - s2_f64.mean(axis=1, keepdims=True) - kgrp_mean_s2[None, :] + grand_mean_s2)
    )

    kgrp_w_deq_rms = np.sqrt(
        ((w8_g.astype(np.float64) * s1_f64[:, None, None]) ** 2).mean(axis=(0, 2))
    )
    kgrp_idx = np.arange(j, dtype=np.float64)

    s2_stats = {
        "min": int(s2_i32.min()),
        "max": s2_max_val,
        "mean": s2_mom["mean"],
        "std": s2_mom["std"],
        "quantiles": s2_mom["quantiles"],
        "counts": {str(v): int(s2_counts[v]) for v in s2_obs_vals},
        "percentages": {str(v): float(100.0 * s2_counts[v] / num_groups) for v in s2_obs_vals},
        "within_channel_variation": {
            "ch_min_q": _small_q(ch_s2_min, (0.05, 0.50, 0.95), ("p05", "p50", "p95")),
            "ch_max_q": _small_q(ch_s2_max, (0.05, 0.50, 0.95), ("p05", "p50", "p95")),
            "ch_range_q": _small_q(
                ch_s2_range, (0.0, 0.05, 0.50, 0.95, 1.0), ("min", "p05", "p50", "p95", "max")
            ),
            "ch_std_mean": float(ch_s2_std.mean()),
            "ch_cv_mean": float(ch_s2_cv.mean()),
            "frac_constant_s2": float((ch_s2_range == 0).mean()),
            "frac_max_s2_eq_16": float((ch_s2_max == 16).mean()),
        },
        "variance_decomposition": {
            "total_var": tot_var_s2,
            "between_output_channel_frac": ch_effect_var / tot_var_s2 if tot_var_s2 > 0 else 0.0,
            "between_k_group_frac": grp_effect_var / tot_var_s2 if tot_var_s2 > 0 else 0.0,
            "interaction_residual_frac": resid_var_s2 / tot_var_s2 if tot_var_s2 > 0 else 0.0,
        },
        "k_group_profile": {
            "num_k_groups": j,
            "min": float(kgrp_mean_s2.min()),
            "p50": float(np.median(kgrp_mean_s2)),
            "max": float(kgrp_mean_s2.max()),
            "first_8": [round(float(x), 4) for x in kgrp_mean_s2[:8]],
            "last_8": [round(float(x), 4) for x in kgrp_mean_s2[-8:]],
            "pearson_with_g_idx": pearson_corr(kgrp_idx, kgrp_mean_s2),
            "spearman_with_g_idx": spearman_corr(kgrp_idx, kgrp_mean_s2),
            "pearson_with_kgrp_w_deq_rms": pearson_corr(kgrp_mean_s2, kgrp_w_deq_rms),
            "kgrp_w_deq_rms_range": [float(kgrp_w_deq_rms.min()), float(kgrp_w_deq_rms.max())],
        },
    }

    # 5. Zero-point z and physical s2_zeros
    z_counts = np.bincount(z_i32.ravel(), minlength=16)
    z_mom = moments_from_counts(np.arange(16), z_counts)
    z_stats = {
        "logical_z_u4": {
            "min": int(z_i32.min()),
            "max": int(z_i32.max()),
            "mean": z_mom["mean"],
            "std": z_mom["std"],
            "quantiles": z_mom["quantiles"],
            "counts": {str(i): int(z_counts[i]) for i in range(16) if z_counts[i] > 0},
            "percentages": {
                str(i): float(100.0 * z_counts[i] / num_groups)
                for i in range(16)
                if z_counts[i] > 0
            },
        },
        "math_neg_z_times_s2_range": [int(math_neg_zs.min()), int(math_neg_zs.max())],
        "physical_s2_zeros_int8_range": [int(off_i8.min()), int(off_i8.max())],
        "physical_s2_zeros_frac_positive_wrapped": float((off_i8 > 0).mean()),
    }

    # 6. Channel scale s1_scales (FP16)
    s1_sum = continuous_summary(s1_f64)
    s1_med = s1_sum["quantiles"]["p50"]
    s1_p01, s1_p99 = s1_sum["quantiles"]["p01"], s1_sum["quantiles"]["p99"]
    s1_min, s1_max = s1_sum["quantiles"]["min"], s1_sum["quantiles"]["max"]
    s1_subnormal = int(((s1_f64 != 0.0) & (np.abs(s1_f64) < 2.0**-14)).sum())

    s1_head_decomp: dict[str, Any] | None = None
    if head_dim is not None and n % head_dim == 0:
        n_heads = n // head_dim
        s1_by_head = s1_f64.reshape(n_heads, head_dim)
        tot_v = float(np.var(s1_f64))
        s1_head_decomp = {
            "num_heads": n_heads,
            "head_dim": head_dim,
            "between_head_var_frac": float(np.var(s1_by_head.mean(axis=1))) / tot_v if tot_v > 0 else 0.0,
            "between_head_pos_var_frac": float(np.var(s1_by_head.mean(axis=0))) / tot_v if tot_v > 0 else 0.0,
            "rope_half_split_corr": pearson_corr(
                s1_by_head[:, : head_dim // 2], s1_by_head[:, head_dim // 2 :]
            ),
        }

    s1_stats = {
        "mean": s1_sum["mean"],
        "std": s1_sum["std"],
        "cv": s1_sum["std"] / s1_sum["mean"] if s1_sum["mean"] > 0 else float("nan"),
        "quantiles": s1_sum["quantiles"],
        "max_to_min_ratio": s1_max / s1_min if s1_min > 0 else float("inf"),
        "p99_to_p01_ratio": s1_p99 / s1_p01 if s1_p01 > 0 else float("inf"),
        "count_zero": int((s1_f64 == 0.0).sum()),
        "count_negative": int((s1_f64 < 0.0).sum()),
        "count_subnormal_fp16": s1_subnormal,
        "count_nonfinite": int((~np.isfinite(s1_f64)).sum()),
        "count_gt_2x_median": int((s1_f64 > 2.0 * s1_med).sum()),
        "count_gt_3x_median": int((s1_f64 > 3.0 * s1_med).sum()),
        "count_gt_5x_median": int((s1_f64 > 5.0 * s1_med).sum()),
        "head_structure": s1_head_decomp,
    }

    # 7. Dequantized FP weight W_deq = W8 * s1 (exact in float32)
    w_deq_f32 = w8.astype(np.float32) * s1_f16.astype(np.float32)[:, None]
    w_deq_sum = continuous_summary(w_deq_f32, chunk_moments=True)
    inv_sqrt_k = 1.0 / math.sqrt(k)
    ch_w_deq_std = ch_w8_std * s1_f64
    max_f16_err = float(np.abs(w_deq_f32.astype(np.float16).astype(np.float32) - w_deq_f32).max())
    del w_deq_f32

    w_deq_stats = {
        **w_deq_sum,
        "inv_sqrt_K": inv_sqrt_k,
        "std_over_inv_sqrt_K": w_deq_sum["std"] / inv_sqrt_k,
        "std_over_init_range_0p02": w_deq_sum["std"] / 0.02,
        "channel_std_w_deq_q": _small_q(
            ch_w_deq_std, (0.0, 0.05, 0.50, 0.95, 1.0), ("min", "p05", "p50", "p95", "max")
        ),
        "max_fp16_cast_abs_err": max_f16_err,
    }

    # 8. Joint relationships & correlations
    abs_z_dev = np.abs(z_i32.astype(np.float64) - 7.5)
    s2_vs_z: dict[str, Any] = {
        "pearson_s2_z": pearson_corr(s2_i32, z_i32),
        "spearman_s2_z": spearman_corr(s2_i32, z_i32),
        "pearson_s2_abs_z_minus_7p5": pearson_corr(s2_i32, abs_z_dev),
        "spearman_s2_abs_z_minus_7p5": spearman_corr(s2_i32, abs_z_dev),
    }
    if include_s2_tables:
        s2_z_cond: dict[str, Any] = {}
        contingency: dict[str, dict[str, int]] = {}
        for sv in s2_obs_vals:
            mask = s2_i32 == sv
            zs = z_i32[mask]
            zc = np.bincount(zs, minlength=16)
            contingency[str(sv)] = {str(zv): int(zc[zv]) for zv in range(16) if zc[zv] > 0}
            q_sub = codes_g[mask]
            s2_z_cond[str(sv)] = {
                "n": int(mask.sum()),
                "z_range": [int(zs.min()), int(zs.max())],
                "z_std": float(zs.std()),
                "max_zs": int((zs * sv).max()),
                "max_15_minus_z_s": int(((15 - zs) * sv).max()),
                "full_cb": float(full_cb_safe[mask].mean()),
                "q_span_mean": float(q_span_g[mask].mean()),
                "q15_frac": float((q_sub == 15).mean()),
                "w8_std_mean": float(grp_w8_std[mask].mean()),
            }
        s2_vs_z["conditional_by_s2"] = s2_z_cond
        s2_vs_z["contingency_s2_by_z"] = contingency

    log_s1 = np.log(s1_f64)
    q_edges = np.quantile(s1_f64, [0.0, 0.25, 0.50, 0.75, 1.0])
    s1_quartiles = []
    for qi in range(4):
        m_q = (
            (s1_f64 >= q_edges[qi]) & (s1_f64 < q_edges[qi + 1])
            if qi < 3
            else (s1_f64 >= q_edges[qi]) & (s1_f64 <= q_edges[qi + 1])
        )
        s1_quartiles.append(
            {
                "q": f"Q{qi + 1}",
                "s1_range": [float(q_edges[qi]), float(q_edges[qi + 1])],
                "mean_s2": float(ch_s2_mean[m_q].mean()),
                "max_s2": float(ch_s2_max[m_q].mean()),
                "w8_std": float(ch_w8_std[m_q].mean()),
                "w_deq_std": float(ch_w_deq_std[m_q].mean()),
            }
        )
    top1_m = s1_f64 >= np.quantile(s1_f64, 0.99)
    top1 = {
        "s1_p99": float(np.quantile(s1_f64, 0.99)),
        "n": int(top1_m.sum()),
        "mean_s2": float(ch_s2_mean[top1_m].mean()),
        "max_s2": float(ch_s2_max[top1_m].mean()),
        "w8_std": float(ch_w8_std[top1_m].mean()),
        "w_deq_std": float(ch_w_deq_std[top1_m].mean()),
    }

    joint = {
        "s2_vs_z": s2_vs_z,
        "s1_vs_s2_channel_level": {
            "pearson_s1_mean_s2": pearson_corr(s1_f64, ch_s2_mean),
            "spearman_s1_mean_s2": spearman_corr(s1_f64, ch_s2_mean),
            "pearson_log_s1_mean_s2": pearson_corr(log_s1, ch_s2_mean),
            "spearman_s1_max_s2": spearman_corr(s1_f64, ch_s2_max),
            "spearman_s1_std_s2": spearman_corr(s1_f64, ch_s2_std),
            "spearman_s1_ch_w8_std": spearman_corr(s1_f64, ch_w8_std),
            "by_s1_quartile": s1_quartiles,
            "top_1pct_s1": top1,
        },
        "q_utilization_vs_s2_and_z": {
            "pearson_q_span_s2": pearson_corr(q_span_g, s2_i32),
            "pearson_group_q_std_s2": pearson_corr(q_std_g, s2_i32),
            "pearson_group_q_mean_z": pearson_corr(q_mean_g, z_i32),
            "pearson_group_w8_std_s2": pearson_corr(grp_w8_std, s2_i32),
            "pearson_group_w8_range_s2": pearson_corr(grp_w8_range, s2_i32),
        },
        "spatial_structure": {
            "within_group_lag1_q": pearson_corr(codes_g[:, :, :-1], codes_g[:, :, 1:]),
            "within_group_lag1_w8": pearson_corr(w8_g[:, :, :-1], w8_g[:, :, 1:]),
            "adj_k_group_s2": pearson_corr(s2_i32[:, :-1], s2_i32[:, 1:]),
            "adj_k_group_z": pearson_corr(z_i32[:, :-1], z_i32[:, 1:]),
            "adj_out_ch_s1": pearson_corr(s1_f64[:-1], s1_f64[1:]),
            "adj_out_ch_s2": pearson_corr(s2_i32[:-1, :], s2_i32[1:, :]),
        },
    }

    return {
        "invariants_and_packing": invariants,
        "q_uint4": q_stats,
        "w8_int8": w8_stats,
        "s2_scales": s2_stats,
        "z_zeros": z_stats,
        "s1_scales": s1_stats,
        "w_deq_fp": w_deq_stats,
        "joint_relationships": joint,
    }


def verify_manifest_and_layer_pt(artifacts_dir: Path) -> dict[str, Any]:
    manifest = json.loads((artifacts_dir / "manifest.json").read_text())
    layer = load_pt_as_numpy(artifacts_dir / "layer.pt")
    assert len(manifest) == 20
    for entry in manifest:
        key = entry["key"]
        arr = layer[key]
        assert list(arr.shape) == entry["shape"]
        assert arr.nbytes == entry["bytes"]
        assert hashlib.sha256(arr.tobytes()).hexdigest() == entry["sha256"]
    return layer


def run_sampling_unit_ablation(
    codes: np.ndarray,
    s2: np.ndarray,
    z: np.ndarray,
    s1_f16: np.ndarray,
    target_n: int = 1024,
    target_k: int = 4096,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Quantify invariant preservation and distribution fidelity across 4 empirical sampling units."""
    rng = np.random.default_rng(seed)
    n_src, k_src = codes.shape
    j_src = k_src // GROUP_SIZE
    j_tgt = target_k // GROUP_SIZE
    codes_g = codes.reshape(n_src, j_src, GROUP_SIZE)
    s2_flat, z_flat, q_flat = s2.ravel(), z.ravel(), codes.ravel()
    codes_g_flat = codes_g.reshape(n_src * j_src, GROUP_SIZE)
    s1_f64 = s1_f16.astype(np.float64)

    def _eval(q_s: np.ndarray, s2_s: np.ndarray, z_s: np.ndarray, s1_s: np.ndarray) -> dict[str, Any]:
        w8_exact = (q_s - z_s[:, :, None]) * s2_s[:, :, None]
        ovf = (w8_exact < -128) | (w8_exact > 127)
        qs_ovf = (q_s * s2_s[:, :, None]) > 255
        w_deq = w8_exact.astype(np.float64) * s1_s[:, None, None]
        return {
            "shape": [int(q_s.shape[0]), int(q_s.shape[1] * GROUP_SIZE)],
            "ovf_weights_frac": float(ovf.mean()),
            "ovf_groups_frac": float(ovf.any(axis=-1).mean()),
            "qs_gt_255_count": int(qs_ovf.sum()),
            "w8_range": [int(w8_exact.min()), int(w8_exact.max())],
            "w8_std": float(w8_exact.std()),
            "w_deq_std": float(w_deq.std()),
            "r_qmean_z": pearson_corr(q_s.mean(axis=-1), z_s),
            "r_s1_mean_s2": pearson_corr(s1_s, s2_s.mean(axis=1)),
            "r_gidx_s2": pearson_corr(np.arange(q_s.shape[1]), s2_s.mean(axis=0)),
        }

    q1 = q_flat[rng.integers(0, q_flat.size, size=(target_n, j_tgt, GROUP_SIZE))].astype(np.int32)
    s2_1 = s2_flat[rng.integers(0, s2_flat.size, size=(target_n, j_tgt))].astype(np.int32)
    z1 = z_flat[rng.integers(0, z_flat.size, size=(target_n, j_tgt))].astype(np.int32)
    s1_1 = s1_f64[rng.integers(0, n_src, size=target_n)]

    pair_idx = rng.integers(0, s2_flat.size, size=(target_n, j_tgt))
    q2 = q_flat[rng.integers(0, q_flat.size, size=(target_n, j_tgt, GROUP_SIZE))].astype(np.int32)
    s2_2, z2 = s2_flat[pair_idx].astype(np.int32), z_flat[pair_idx].astype(np.int32)
    s1_2 = s1_f64[rng.integers(0, n_src, size=target_n)]

    grp_idx = rng.integers(0, s2_flat.size, size=(target_n, j_tgt))
    q3 = codes_g_flat[grp_idx].astype(np.int32)
    s2_3, z3 = s2_flat[grp_idx].astype(np.int32), z_flat[grp_idx].astype(np.int32)
    s1_3 = s1_f64[rng.integers(0, n_src, size=target_n)]

    ch_idx_a = rng.integers(0, n_src, size=target_n)
    q4a = codes_g[ch_idx_a].astype(np.int32)
    s2_4a, z4a, s1_4a = s2[ch_idx_a].astype(np.int32), z[ch_idx_a].astype(np.int32), s1_f64[ch_idx_a]

    ch_idx_b = rng.integers(0, n_src, size=target_n)
    g_map = np.floor(np.linspace(0, j_src - 1, j_tgt)).astype(np.int64)
    q4b = codes_g[ch_idx_b[:, None], g_map[None, :]].astype(np.int32)
    s2_4b = s2[ch_idx_b[:, None], g_map[None, :]].astype(np.int32)
    z4b = z[ch_idx_b[:, None], g_map[None, :]].astype(np.int32)
    s1_4b = s1_f64[ch_idx_b]

    return {
        "seed": seed,
        "unit_1_independent_element_and_param": _eval(q1, s2_1, z1, s1_1),
        "unit_2_joint_s2_z_independent_q": _eval(q2, s2_2, z2, s1_2),
        "unit_3_atomic_group128_independent_s1": _eval(q3, s2_3, z3, s1_3),
        "unit_4a_atomic_channel_native_K": _eval(q4a, s2_4a, z4a, s1_4a),
        "unit_4b_channel_quantile_matched_k": _eval(q4b, s2_4b, z4b, s1_4b),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    t0 = time.perf_counter()

    artifacts_dir: Path = args.artifacts_dir
    scalar_so = artifacts_dir / "scalar.so"
    layers_json = json.loads((artifacts_dir / "layers.json").read_text())
    config_json = json.loads((artifacts_dir / "config.json").read_text())

    layer_pt = verify_manifest_and_layer_pt(artifacts_dir)
    head_dim = config_json["hidden_size"] // config_json["num_attention_heads"]
    assert head_dim == 128

    projections_out: dict[str, Any] = {}
    qkv_subslices_out: dict[str, Any] = {}
    qkv_cross_slice: dict[str, Any] = {}
    sampling_ablation_out: dict[str, Any] = {}
    verification_log: dict[str, Any] = {
        "loader_backend": "torch" if torch is not None else "pure_python_zip_numpy",
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "manifest_20_tensors_sha256_verified": True,
        "projections_verified": {},
    }

    for proj_name, stem, components in (
        ("o_proj", "self_attn", ("o_proj",)),
        ("qkv_proj", "self_attn", ("q_proj", "k_proj", "v_proj")),
        ("down_proj", "mlp", ("down_proj",)),
    ):
        pt_obj = load_pt_as_numpy(artifacts_dir / f"{proj_name}.pt")
        qweight, s2_zeros, s2_scales, s1_scales = pt_obj["args"]
        w_saved = pt_obj["weight"]

        for idx, field in enumerate(("qweight", "s2_zeros", "s2_scales", "s1_scales")):
            shards = [layer_pt[f"model.layers.0.{stem}.{c}.{field}"] for c in components]
            cat = np.concatenate(shards, axis=1 if field.startswith("s2_") else 0)
            assert np.array_equal(pt_obj["args"][idx], cat)

        codes_cpp, w8_cpp = decode_with_r1_scalar_so(scalar_so, qweight, s2_scales, s2_zeros)
        codes_vec, s2_u8, off_u8, w8_vec = decode_vectorized_r1_reference(
            qweight, s2_scales, s2_zeros
        )
        assert np.array_equal(codes_cpp, codes_vec)
        assert np.array_equal(w8_cpp, w8_vec)
        assert np.array_equal(w8_cpp, w_saved)

        z_u4, z_check = recover_unique_zeros(codes_cpp, s2_u8, off_u8)
        assert z_check["no_z"] == 0 and z_check["multi_z"] == 0 and z_check["invalid"] == 0

        ref_meta = layers_json[proj_name]
        assert list(codes_cpp.shape) == ref_meta["shape"]
        assert s2_u8.size == ref_meta["groups"]
        assert [int(s2_u8.min()), int(s2_u8.max())] == ref_meta["scales"]
        assert [int(codes_cpp.min()), int(codes_cpp.max())] == ref_meta["codes"]
        assert [int(w8_cpp.min()), int(w8_cpp.max())] == ref_meta["weight"]

        verification_log["projections_verified"][proj_name] = {
            "shape": list(codes_cpp.shape),
            "matches_layer_pt_concat": True,
            "dual_decode_0_diff": True,
            "matches_layers_json": True,
            "zero_recovery": z_check,
        }

        hdim = head_dim if proj_name == "o_proj" else None
        projections_out[proj_name] = analyze_slice(
            proj_name, codes_cpp, w8_cpp, s2_u8, z_u4, off_u8, s1_scales,
            head_dim=hdim, include_s2_tables=True,
        )
        sampling_ablation_out[proj_name] = run_sampling_unit_ablation(
            codes_cpp, s2_u8, z_u4, s1_scales, target_n=1024, target_k=4096, seed=20261211
        )

        if proj_name == "qkv_proj":
            qh = s1_scales[0:4096].astype(np.float64).reshape(32, head_dim).mean(axis=0)
            kh = s1_scales[4096:5120].astype(np.float64).reshape(8, head_dim).mean(axis=0)
            vh = s1_scales[5120:6144].astype(np.float64).reshape(8, head_dim).mean(axis=0)
            qkv_cross_slice = {
                "head_pos_mean_s1_corr_q_vs_k": pearson_corr(qh, kh),
                "head_pos_mean_s1_log_corr_q_vs_k": pearson_corr(np.log(qh), np.log(kh)),
                "head_pos_mean_s1_corr_q_vs_v": pearson_corr(qh, vh),
                "head_pos_mean_s1_corr_k_vs_v": pearson_corr(kh, vh),
            }
            for sub_name, lo, hi in (
                ("q_proj", 0, 4096),
                ("k_proj", 4096, 5120),
                ("v_proj", 5120, 6144),
            ):
                sub_q = layer_pt[f"model.layers.0.self_attn.{sub_name}.qweight"]
                sub_z = layer_pt[f"model.layers.0.self_attn.{sub_name}.s2_zeros"]
                sub_s = layer_pt[f"model.layers.0.self_attn.{sub_name}.s2_scales"]
                sub_c = layer_pt[f"model.layers.0.self_attn.{sub_name}.s1_scales"]
                sub_codes_cpp, sub_w8_cpp = decode_with_r1_scalar_so(
                    scalar_so, sub_q, sub_s, sub_z
                )
                assert np.array_equal(sub_codes_cpp, codes_cpp[lo:hi])
                assert np.array_equal(sub_w8_cpp, w8_cpp[lo:hi])
                assert np.array_equal(sub_c, s1_scales[lo:hi])

                qkv_subslices_out[sub_name] = analyze_slice(
                    sub_name,
                    codes_cpp[lo:hi],
                    w8_cpp[lo:hi],
                    s2_u8[lo:hi],
                    z_u4[lo:hi],
                    off_u8[lo:hi],
                    s1_scales[lo:hi],
                    head_dim=head_dim,
                    include_s2_tables=False,
                )

    elapsed = time.perf_counter() - t0
    out_payload = _round_obj(
        {
            "provenance": {
                "checkpoint": "mit-han-lab/Llama-3-8B-QServe-g128",
                "checkpoint_hf_revision": "ade8a3884742fb31bcb76fd98cd4ed589aa58a70",
                "checkpoint_scope": "model.layers.0.{self_attn.{o,q,k,v}_proj, mlp.down_proj}",
                "omniserve_commit": "02b2925aa6fa3b92b06316a1524b7f38922cd9c8",
                "r1_worktree_commit": "0d94bcaeb4774415756a0f6c7a9d685f3eda627c",
                "artifacts_dir": str(artifacts_dir),
                "model_config": {
                    "hidden_size": config_json["hidden_size"],
                    "intermediate_size": config_json["intermediate_size"],
                    "num_attention_heads": config_json["num_attention_heads"],
                    "num_key_value_heads": config_json["num_key_value_heads"],
                    "num_hidden_layers": config_json["num_hidden_layers"],
                    "initializer_range": config_json["initializer_range"],
                    "hidden_act": config_json["hidden_act"],
                },
                "runtime_seconds": round(elapsed, 3),
            },
            "verification": verification_log,
            "projections": projections_out,
            "qkv_subslices": qkv_subslices_out,
            "qkv_cross_slice_s1_analysis": qkv_cross_slice,
            "sampling_unit_ablation": sampling_ablation_out,
        }
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, separators=(",", ":")) + "\n")
    print(f"Wrote {args.out_json} ({args.out_json.stat().st_size} bytes) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
