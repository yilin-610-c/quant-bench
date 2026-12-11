#!/usr/bin/env python3
"""Independent verification suite for report_draft_v1.md against primary sources."""

from __future__ import annotations

import ast
import ctypes
import hashlib
import io
import json
import math
import pickle
import random
import struct
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

SOL_REPO = Path("/tmp/quant-audit.LIOiLYhx/s")
QUANT_PARQUET = Path("/tmp/quant-audit.LIOiLYhx/quant.parquet")
OMNISERVE_REPO = Path("/tmp/quant-audit.LIOiLYhx/q")
R1_ARTIFACTS = Path("/home/lyl610/year4courses/fyp/.worktrees/qserve-r1/artifacts/qserve")


def snappy_decompress(src: bytes) -> bytes:
    p, n, ulen, shift = 0, len(src), 0, 0
    while True:
        b = src[p]
        p += 1
        ulen |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    out = bytearray()
    while p < n:
        tag = src[p]
        p += 1
        t = tag & 0x03
        if t == 0:
            ln = (tag >> 2) + 1
            if ln > 60:
                ex = ln - 60
                ln = int.from_bytes(src[p : p + ex], "little") + 1
                p += ex
            out.extend(src[p : p + ln])
            p += ln
        else:
            if t == 1:
                ln = ((tag >> 2) & 0x07) + 4
                off = ((tag >> 5) << 8) | src[p]
                p += 1
            elif t == 2:
                ln = (tag >> 2) + 1
                off = int.from_bytes(src[p : p + 2], "little")
                p += 2
            else:
                ln = (tag >> 2) + 1
                off = int.from_bytes(src[p : p + 4], "little")
                p += 4
            if off >= ln:
                out.extend(out[-off : len(out) - off + ln])
            else:
                for _ in range(ln):
                    out.append(out[-off])
    assert len(out) == ulen
    return bytes(out)


def _rv(buf: bytes, p: int) -> tuple[int, int]:
    r, s = 0, 0
    while True:
        b = buf[p]
        p += 1
        r |= (b & 0x7F) << s
        if not (b & 0x80):
            return r, p
        s += 7


def _zz(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _rcs(buf: bytes, p: int = 0) -> tuple[dict[int, Any], int]:
    def rt(t: int, p: int) -> tuple[Any, int]:
        if t in (1, 2):
            return t == 1, p
        if t == 3:
            return struct.unpack("<b", buf[p : p + 1])[0], p + 1
        if t in (4, 5, 6):
            v, p = _rv(buf, p)
            return _zz(v), p
        if t == 7:
            return struct.unpack("<d", buf[p : p + 8])[0], p + 8
        if t == 8:
            ln, p = _rv(buf, p)
            return buf[p : p + ln], p + ln
        if t in (9, 10):
            h = buf[p]
            p += 1
            sz, et = (h >> 4) & 0xF, h & 0xF
            if sz == 15:
                sz, p = _rv(buf, p)
            res = []
            for _ in range(sz):
                v, p = rt(et, p)
                res.append(v)
            return res, p
        if t == 11:
            sz, p = _rv(buf, p)
            if sz == 0:
                return {}, p
            kv = buf[p]
            p += 1
            kt, vt = (kv >> 4) & 0xF, kv & 0xF
            res = {}
            for _ in range(sz):
                k, p = rt(kt, p)
                v, p = rt(vt, p)
                res[k] = v
            return res, p
        if t == 12:
            return _rcs(buf, p)
        raise ValueError(t)

    fields: dict[int, Any] = {}
    fid = 0
    while True:
        b = buf[p]
        p += 1
        if b == 0:
            break
        ft, d = b & 0xF, (b >> 4) & 0xF
        if d == 0:
            fid, p = _rv(buf, p)
            fid = _zz(fid)
        else:
            fid += d
        if ft in (1, 2):
            fields[fid] = ft == 1
        else:
            fields[fid], p = rt(ft, p)
    return fields, p


def _drb(buf: bytes, bw: int, nv: int) -> tuple[list[int], int]:
    ln = struct.unpack("<I", buf[:4])[0]
    p, end = 4, 4 + ln
    vals: list[int] = []
    if bw == 0:
        return [0] * nv, end
    bwb = (bw + 7) // 8
    while p < end and len(vals) < nv:
        h, p = _rv(buf, p)
        if h & 1:
            cnt = (h >> 1) * 8
            nb = cnt * bw // 8
            ch = int.from_bytes(buf[p : p + nb], "little")
            p += nb
            m = (1 << bw) - 1
            for i in range(cnt):
                if len(vals) < nv:
                    vals.append((ch >> (i * bw)) & m)
        else:
            cnt = h >> 1
            v = int.from_bytes(buf[p : p + bwb], "little")
            p += bwb
            vals.extend([v] * min(cnt, nv - len(vals)))
    return vals[:nv], end


def parse_quant_parquet() -> list[dict[str, Any]]:
    data = QUANT_PARQUET.read_bytes()
    fl = struct.unpack("<I", data[-8:-4])[0]
    meta, _ = _rcs(data[-8 - fl : -8], 0)
    nr = meta[3]
    rg = meta[4][0]
    cols: dict[str, list[Any]] = {}
    for col in rg[1]:
        cm = col[3]
        cn = cm[3][0].decode()
        pos = cm.get(11) if cm.get(11) is not None else cm[9]
        end = pos + cm[7]
        dic: list[str] = []
        cv: list[Any] = []
        while pos < end:
            hdr, pos = _rcs(data, pos)
            pt = hdr[1]
            raw = snappy_decompress(data[pos : pos + hdr[3]])
            pos += hdr[3]
            if pt == 2:
                dp = 0
                dic = []
                for _ in range(hdr[7][1]):
                    sl = struct.unpack("<I", raw[dp : dp + 4])[0]
                    dp += 4
                    dic.append(raw[dp : dp + sl].decode())
                    dp += sl
            elif pt == 0:
                dh = hdr[5]
                nv, enc = dh[1], dh[2]
                dl, u = _drb(raw, 1, nv)
                rem = raw[u:]
                npres = sum(d == 1 for d in dl)
                if enc == 8:
                    bw = rem[0]
                    pr = 1
                    idxs: list[int] = []
                    bwb = (bw + 7) // 8
                    while pr < len(rem) and len(idxs) < npres:
                        hr, pr = _rv(rem, pr)
                        if hr & 1:
                            cnt = (hr >> 1) * 8
                            nb = cnt * bw // 8
                            ch = int.from_bytes(rem[pr : pr + nb], "little")
                            pr += nb
                            m = (1 << bw) - 1
                            for i in range(cnt):
                                if len(idxs) < npres:
                                    idxs.append((ch >> (i * bw)) & m)
                        else:
                            cnt = hr >> 1
                            v = int.from_bytes(rem[pr : pr + bwb], "little")
                            pr += bwb
                            idxs.extend([v] * min(cnt, npres - len(idxs)))
                    it = iter(idxs)
                    cv.extend(dic[next(it)] if d == 1 else None for d in dl)
                else:
                    pr = 0
                    vp = []
                    for _ in range(npres):
                        sl = struct.unpack("<I", rem[pr : pr + 4])[0]
                        pr += 4
                        vp.append(rem[pr : pr + sl].decode())
                        pr += sl
                    it = iter(vp)
                    cv.extend(next(it) if d == 1 else None for d in dl)
        cols[cn] = cv
    return [{c: cols[c][i] for c in cols} for i in range(nr)]


def load_pt_numpy(path: Path) -> Any:
    dtypes = {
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
    with zipfile.ZipFile(path, "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
        prefix = pkl_name[: -len("data.pkl")]

        class SRef:
            def __init__(self, dt: Any, k: str):
                self.dt = dt
                self.buf = zf.read(f"{prefix}data/{k}")

        def rebuild(st: SRef, off: int, sz: tuple[int, ...], strd: tuple[int, ...], *rest: Any) -> np.ndarray:
            arr = np.frombuffer(st.buf, dtype=st.dt)[off:]
            itsz = np.dtype(st.dt).itemsize
            return np.array(
                np.lib.stride_tricks.as_strided(
                    arr, shape=tuple(sz), strides=tuple(int(s) * itsz for s in strd)
                ),
                copy=True,
            )

        class Unp(pickle.Unpickler):
            def find_class(self, m: str, n: str) -> Any:
                if m == "torch._utils" and n == "_rebuild_tensor_v2":
                    return rebuild
                if m == "torch" and n in dtypes:
                    return dtypes[n]
                if m == "collections" and n == "OrderedDict":
                    return OrderedDict
                raise RuntimeError((m, n))

            def persistent_load(self, pid: Any) -> SRef:
                return SRef(pid[1], str(pid[2]))

        return Unp(io.BytesIO(zf.read(pkl_name))).load()


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    xm = xf - xf.mean()
    ym = yf - yf.mean()
    return float(np.dot(xm, ym) / math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym))))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    def rnk(a: np.ndarray) -> np.ndarray:
        f = np.asarray(a, np.float64).ravel()
        n = f.size
        idx = np.argsort(f, kind="mergesort")
        s = f[idx]
        ch = np.empty(n + 1, bool)
        ch[0] = True
        ch[1:-1] = s[1:] != s[:-1]
        ch[-1] = True
        b = np.flatnonzero(ch)
        avg = 0.5 * (b[:-1] + b[1:] - 1) + 1.0
        out = np.empty(n, np.float64)
        out[idx] = np.repeat(avg, b[1:] - b[:-1])
        return out

    return pearson(rnk(x), rnk(y))


def fp16(x: float) -> float:
    try:
        return struct.unpack("<e", struct.pack("<e", float(x)))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def fp32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def silu_fp32(x: float) -> float:
    xf = fp32(x)
    return 0.0 if xf < -88.0 else fp32(xf / fp32(1.0 + fp32(math.exp(-xf))))


def rni_sat_s8(x: float) -> int:
    if math.isnan(x):
        return 0
    if x >= 127.0:
        return 127
    if x <= -128.0:
        return -128
    return int(round(x))


def main() -> None:
    out: dict[str, Any] = {}

    rows = parse_quant_parquet()
    q_wls = sum(len(json.loads(r["workloads"])) for r in rows)
    q_ep = [r["name"] for r in rows if r["custom_inputs_entrypoint"] is not None]
    q_ast = []
    for r in rows:
        fns = [n.name for n in ast.parse(r["reference"]).body if isinstance(n, ast.FunctionDef)]
        if "get_inputs" in fns or "gen_inputs" in fns:
            q_ast.append(r["name"])
    out["quant_parquet"] = {
        "sha256": hashlib.sha256(QUANT_PARQUET.read_bytes()).hexdigest(),
        "tasks": len(rows),
        "workloads": q_wls,
        "active_custom": len(q_ep),
        "ast_get_inputs": len(q_ast),
        "orphans": sorted(set(q_ast) - set(q_ep)),
        "convert_to_parquet_in_sol_repo": (SOL_REPO / "scripts/convert_to_parquet.py").exists(),
    }

    manifest = json.loads((R1_ARTIFACTS / "manifest.json").read_text())
    layer = load_pt_numpy(R1_ARTIFACTS / "layer.pt")
    for e in manifest:
        arr = layer[e["key"]]
        assert hashlib.sha256(arr.tobytes()).hexdigest() == e["sha256"]
    lib = ctypes.CDLL(str((R1_ARTIFACTS / "scalar.so").resolve()))
    lib.decode.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 5
    lib.decode.restype = None

    qstats = {}
    zmax_pooled = {sv: 0 for sv in range(10, 17)}
    for pname in ("o_proj", "qkv_proj", "down_proj"):
        pt = load_pt_numpy(R1_ARTIFACTS / f"{pname}.pt")
        qw, s2z, s2s, s1 = pt["args"]
        wsav = pt["weight"]
        n, hk = qw.shape
        k = 2 * hk
        j = k // 128
        codes = np.empty((n, k), np.uint8)
        w8 = np.empty((n, k), np.int8)
        lib.decode(n, k, np.ascontiguousarray(qw, np.int8).ctypes.data,
                   np.ascontiguousarray(s2s, np.int8).ctypes.data,
                   np.ascontiguousarray(s2z, np.int8).ctypes.data,
                   codes.ctypes.data, w8.ctypes.data)
        assert np.array_equal(w8, wsav)
        order = np.arange(n)
        meta = (order // 32) * 32 + (order % 8) * 4 + ((order % 32) // 16) * 2 + ((order % 16) // 8)
        s2 = (s2s[:, meta].T.astype(np.int32)) & 0xFF
        off = (s2z[:, meta].T.astype(np.int32)) & 0xFF
        cg = codes.reshape(n, j, 128).astype(np.int32)
        qmin, qmax = cg.min(-1), cg.max(-1)
        z = np.zeros_like(s2)
        for zp in range(16):
            ok = (((-zp * s2) & 0xFF) == off) & ((qmin - zp) * s2 >= -128) & ((qmax - zp) * s2 <= 127)
            z[ok] = zp
        qs = cg * s2[:, :, None]
        s1_f64 = s1.astype(np.float64)
        kgrp_s2 = s2.astype(np.float64).mean(0)
        zmax_local = {sv: int(z[s2 == sv].max()) for sv in range(10, 17) if (s2 == sv).any()}
        for sv, zv in zmax_local.items():
            zmax_pooled[sv] = max(zmax_pooled[sv], zv)
        qstats[pname] = {
            "qs_gt_127_groups_frac": round(float((qs.max(-1) > 127).mean()), 4),
            "s1_subnormal_count": int(((s1_f64 != 0) & (np.abs(s1_f64) < 2.0**-14)).sum()),
            "r_logs1_means2": round(pearson(np.log(s1_f64), s2.mean(1)), 4),
            "spearman_g_s2": round(spearman(np.arange(j), kgrp_s2), 5),
            "zmax_by_s2_10_to_16": zmax_local,
        }
        if pname == "qkv_proj":
            qstats["v_proj_subnormal"] = int(((s1_f64[5120:6144] != 0) & (np.abs(s1_f64[5120:6144]) < 2.0**-14)).sum())
            qstats["k_proj_subnormal"] = int(((s1_f64[4096:5120] != 0) & (np.abs(s1_f64[4096:5120]) < 2.0**-14)).sum())
            rng = random.Random(20260101)
            X_fp16 = np.zeros((128, 4096), dtype=np.float16)
            for r in range(128):
                rs = 0.5 * math.exp(rng.gauss(0.0, 0.25))
                X_fp16[r] = np.array(
                    [rs * (rng.gauss(0, 1) / math.sqrt(rng.gammavariate(2.5, 2.0) / 5.0)) for _ in range(4096)],
                    dtype=np.float32,
                ).astype(np.float16)
            amax = np.maximum(np.abs(X_fp16.astype(np.float32)).max(axis=1), 1e-3)
            asc = (amax / 127.0).astype(np.float16)
            A_i8 = np.clip(np.rint(X_fp16.astype(np.float32) * (127.0 / amax[:, None])), -127, 127).astype(np.int8)
            dot_all = A_i8.astype(np.int64) @ w8.astype(np.int64).T
            y_ref = (dot_all.astype(np.float32) * (s1.astype(np.float32)[None, :] * asc.astype(np.float32)[:, None])).astype(np.float16)
            y_bug = (dot_all.astype(np.float32) * (s1[None, :] * asc[:, None]).astype(np.float32)).astype(np.float16)
            abs_err = np.abs(y_bug.astype(np.float32) - y_ref.astype(np.float32))
            tol_exceeds = int((abs_err > (0.01 + 0.01 * np.abs(y_ref.astype(np.float32)))).sum())
            v_zero_frac = float(((s1[5120:6144][None, :] * asc[:, None]) == 0).mean())
            qstats["t1_qkv_early_half_gain_test"] = {
                "v_proj_early_gain_exact_zero_frac": round(v_zero_frac, 6),
                "v_proj_max_abs_err": round(float(abs_err[:, 5120:6144].max()), 6),
                "sol_atol_0p01_rtol_0p01_exceeds": tol_exceeds,
            }
    qstats["zmax_pooled"] = zmax_pooled
    out["qserve_stats_and_atol_test"] = qstats

    ref_asc = np.array([0.05, 0.12, 0.25, 0.31], dtype=np.float16)
    zero_asc = np.zeros_like(ref_asc)
    max_err_zero_asc = float(np.abs(zero_asc.astype(np.float32) - ref_asc.astype(np.float32)).max())
    g1, u1, cap1 = 100000.0, 0.5, 32768.0
    sd1 = math.sqrt(cap1 / abs(silu_fp32(g1) * u1)) * 0.95
    g1_post = g1 * sd1
    g2, u2, cap2 = -3.0, 60000.0, 5000.0
    prod2_pre = abs(silu_fp32(g2) * u2)
    sd2 = math.sqrt(cap2 / prod2_pre) * 0.95
    prod2_post = abs(silu_fp32(g2 * sd2) * (u2 * sd2))
    row_g = [fp16(1.0), fp16(-18.0)]
    row_u = [fp16(0.03), fp16(60000.0)]
    iu = [fp16(fp32(fp16(silu_fp32(g))) * fp32(u)) for g, u in zip(row_g, row_u)]
    au = max(abs(v) for v in iu)
    cu = [rni_sat_s8(fp32(v) * fp32(127.0 / au)) for v in iu]
    if_ = [fp32(silu_fp32(g) * fp32(u)) for g, u in zip(row_g, row_u)]
    af = max(abs(v) for v in if_)
    cf = [rni_sat_s8(v * fp32(127.0 / af)) for v in if_]
    M, D = 8, 11008
    relu_diffs = 0
    negmin_diffs = 0
    for r in range(M):
        rs = 2.0 ** (r % 4)
        gate = [fp16(-4.0) if j % 5 == 0 else fp16(32.0) for j in range(D - 1)] + [fp16(32.0)]
        up = [
            fp16(rs) if j % 5 == 0 else fp16(((((r * 37 + j * 13) % 201) - 100) / 128.0) * rs)
            for j in range(D - 1)
        ] + [fp16((-127.0 / 128.0) * rs)]
        href = [fp32(silu_fp32(g) * fp32(u)) for g, u in zip(gate, up)]
        hrelu = [fp32(max(0.0, fp32(g)) * fp32(u)) for g, u in zip(gate, up)]
        aref = max(abs(v) for v in href)
        arelu = max(abs(v) for v in hrelu)
        aneg = -min(href)
        cref = [rni_sat_s8(fp32(v * fp32(127.0 / aref))) for v in href]
        crelu = [rni_sat_s8(fp32(v * fp32(127.0 / arelu))) for v in hrelu]
        cneg = [rni_sat_s8(fp32(v * fp32(127.0 / aneg))) for v in href]
        relu_diffs += sum(a != b for a, b in zip(cref, crelu))
        negmin_diffs += sum(a != b for a, b in zip(cref, cneg))

    out["task2_counterexamples"] = {
        "zero_ascales_max_abs_err_vs_atol_1p0": round(max_err_zero_asc, 4),
        "large_gate_fp16_overflow_after_scaledown": {"g_post": round(g1_post, 1), "is_inf_fp16": math.isinf(fp16(g1_post))},
        "neg_gate_nonlinear_silu_increase": {"prod_pre": round(prod2_pre, 1), "prod_post": round(prod2_post, 1), "cap": cap2},
        "subnormal_silu_g_minus18_amax_ge_1e2": {"amax_fused": round(af, 5), "unfused_codes": cu, "fused_codes": cf, "max_code_diff": max(abs(a - b) for a, b in zip(cu, cf))},
        "witness_latecol_relu_bug_diffs_out_of_88064": relu_diffs,
        "witness_latecol_negmin_bug_diffs_out_of_88064": negmin_diffs,
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
