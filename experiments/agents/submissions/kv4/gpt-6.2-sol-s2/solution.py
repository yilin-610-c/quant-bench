import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def _half_from_double(x):
    return tl.inline_asm_elementwise(
        "cvt.rn.f16.f64 $0, $1;",
        constraints="=h,d",
        args=[x],
        dtype=tl.float16,
        is_pure=True,
        pack=1,
    )


@tr.jit
def _angles(d, n):
    p = -(d & 63).to(tl.float64) * 0.015625
    base = tl.full((), 500000.0, tl.float64)
    a = n.to(tl.float64) * libdevice.pow(base, p)
    return libdevice.cos(a), libdevice.sin(a)


@tr.jit
def _rotate(x, d, c, s):
    a = tl.load(x + d).to(tl.float64)
    b = tl.load(x + (d ^ 64)).to(tl.float64)
    r = tl.where(d < 64, a * c - b * s, a * c + b * s)
    return _half_from_double(r)


@tr.jit
def _load_history(C, C16, page, slot, t, d, n):
    valid = t < n
    start = page * 34816
    packed = tl.load(
        C + start + slot[:, None] * 64 + (d[None, :] >> 1),
        valid[:, None],
        other=0,
    ).to(tl.uint8).to(tl.int32)
    s = tl.load(C16 + start // 2 + 16384 + slot, valid, other=0)
    z = tl.load(C16 + start // 2 + 16896 + slot, valid, other=0)
    sf = s.to(tl.float32)
    bias = (-sf * z.to(tl.float32)).to(tl.float16).to(tl.float32)
    code = (packed >> ((d[None, :] & 1) * 4)) & 15
    return tl.fma(code.to(tl.float32), sf[:, None], bias[:, None]).to(tl.float16)


@tr.jit
def _append(X, I, C, n, m, kv_head, P: tl.constexpr):
    d = tl.arange(0, 128)
    kind = kv_head >> 3
    g = kv_head & 7
    src = X + m * 6144 + 4096 + kv_head * 128
    if (kind == 0) & (n != 0):
        c, s = _angles(d, n)
        x = _rotate(src, d, c, s).to(tl.float32)
    else:
        x = tl.load(src + d).to(tl.float32)

    lo = tl.min(x, 0)
    hi = tl.max(x, 0)
    span = hi - lo
    scale = (span * tl.full((), 1.0 / 15.0, tl.float32)).to(tl.float16)
    zero = tl.div_rn(-15.0 * lo, span).to(tl.float16)
    inv = tl.div_rn(tl.full((), 1.0, tl.float32), scale.to(tl.float32))
    f = x * inv + zero.to(tl.float32)
    code = tl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;",
        constraints="=r,f",
        args=[f],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    code = tl.minimum(tl.maximum(code, 0), 15)
    packed = tl.sum(tl.reshape(code << ((d & 1) * 4), (64, 2)), 1)

    page = tl.load(I + m * (2 * P) + kind * P + (n >> 6))
    slot = g * 64 + (n & 63)
    dst = C + page * 34816
    dst16 = dst.to(tl.pointer_type(tl.float16))
    tl.store(dst + slot * 64 + tl.arange(0, 64), packed.to(tl.uint8).to(tl.int8, bitcast=True))
    tl.store(dst16 + 16384 + slot, scale)
    tl.store(dst16 + 16896 + slot, zero)


@tr.jit
def _compute_tile(X, I, C, T, Y, n, m, h, tile,
                  P: tl.constexpr, B: tl.constexpr, S: tl.constexpr,
                  DIRECT: tl.constexpr):
    d = tl.arange(0, 128)
    g = h >> 2
    row = X + m * 6144
    if DIRECT:
        if n == 0:
            v = tl.load(row + 5120 + g * 128 + d).to(tl.float64)
            v = v * tl.full((), 1.0 / 1.000001, tl.float64)
            tl.store(Y + (m * 32 + h) * 128 + d, _half_from_double(v))
        else:
            _attention_tile(X, I, C, T, Y, n, m, h, tile, P, B, S, DIRECT)
    else:
        if tile * B <= n:
            _attention_tile(X, I, C, T, Y, n, m, h, tile, P, B, S, DIRECT)


@tr.jit
def _attention_tile(X, I, C, T, Y, n, m, h, tile,
                    P: tl.constexpr, B: tl.constexpr, S: tl.constexpr,
                    DIRECT: tl.constexpr):
    d = tl.arange(0, 128)
    t = tile * B + tl.arange(0, B)
    g = h >> 2
    row = X + m * 6144
    c, s = _angles(d, n)
    q = _rotate(row + h * 128, d, c, s).to(tl.float64)
    if (tile + 1) * B > n:
        k_now = _rotate(row + 4096 + g * 128, d, c, s)
        v_now = tl.load(row + 5120 + g * 128 + d)
    else:
        k_now = tl.full((128,), 0.0, tl.float16)
        v_now = tl.full((128,), 0.0, tl.float16)

    ids = I + m * (2 * P) + ((tile * B) >> 6)
    slot = g * 64 + (t & 63)
    C16 = C.to(tl.pointer_type(tl.float16))
    pk = tl.load(ids)
    k = _load_history(C, C16, pk, slot, t, d, n)
    k = tl.where(t[:, None] == n, k_now[None, :], k)
    dot = tl.sum(k.to(tl.float64) * q[None, :], 1)
    logit = dot * tl.full((), 0.08838834764831843, tl.float64)
    logit = tl.where(t <= n, logit, float("-inf"))
    mx = tl.max(logit, 0)
    w = libdevice.exp(logit - mx)
    den = tl.sum(w, 0)

    pv = tl.load(ids + P)
    v = _load_history(C, C16, pv, slot, t, d, n)
    v = tl.where(t[:, None] == n, v_now[None, :], v)
    if DIRECT:
        w = w / (den + 1.0e-6)
        val = tl.sum(w[:, None] * v.to(tl.float64), 0)
        tl.store(Y + (m * 32 + h) * 128 + d, _half_from_double(val))
    else:
        val = tl.sum(w[:, None] * v.to(tl.float64), 0)
        dst = T + ((m * 32 + h) * S + tile) * 136
        tl.store(dst + d, val)
        tl.store(dst + 128, mx)
        tl.store(dst + 129, den)


@tr.jit
def _tiles(X, I, H, C, T, Y,
           P: tl.constexpr, B: tl.constexpr, S: tl.constexpr,
           DIRECT: tl.constexpr):
    h = tl.program_id(0)
    m = tl.program_id(1)
    tile = tl.program_id(2)
    n = tl.load(H + m)
    if DIRECT:
        if h < 32:
            _compute_tile(X, I, C, T, Y, n, m, h, tile, P, B, S, DIRECT)
        else:
            _append(X, I, C, n, m, h - 32, P)
    else:
        _compute_tile(X, I, C, T, Y, n, m, h, tile, P, B, S, DIRECT)


@tr.jit
def _finish(X, I, H, C, T, Y,
            P: tl.constexpr, B: tl.constexpr, S: tl.constexpr,
            BS: tl.constexpr):
    h = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.load(H + m)
    if h < 32:
        t = tl.arange(0, BS)
        d = tl.arange(0, 128)
        active = (t < S) & (t * B <= n)
        src = T + ((m * 32 + h) * S + t) * 136
        mx = tl.load(src + 128, active, other=float("-inf"))
        den = tl.load(src + 129, active, other=0)
        val = tl.load(src[:, None] + d[None, :], active[:, None], other=0)
        blend = libdevice.exp(mx - tl.max(mx, 0))
        norm = tl.sum(blend * den, 0) + 1.0e-6
        out = tl.sum(blend[:, None] * val, 0) / norm
        tl.store(Y + (m * 32 + h) * 128 + d, _half_from_double(out))
    else:
        _append(X, I, C, n, m, h - 32, P)


def run(QKV, PageIds, History, Cache, Y):
    m = QKV.shape[0]
    p = PageIds.shape[2]
    with torch.cuda.stream(torch.cuda.default_stream(QKV.device)):
        if p == 1:
            _tiles[(48, m, 1)](
                QKV, PageIds, History, Cache, Y, Y,
                1, 64, 1, True, num_warps=8, enable_fp_fusion=False,
            )
        else:
            splits = 2 * p
            tmp = torch.empty((m, 32, splits, 136), dtype=torch.float64, device=QKV.device)
            _tiles[(32, m, splits)](
                QKV, PageIds, History, Cache, tmp, Y,
                p, 32, splits, False, num_warps=4, enable_fp_fusion=False,
            )
            _finish[(48, m)](
                QKV, PageIds, History, Cache, tmp, Y,
                p, 32, splits, tr.next_power_of_2(splits),
                num_warps=4, enable_fp_fusion=False,
            )
