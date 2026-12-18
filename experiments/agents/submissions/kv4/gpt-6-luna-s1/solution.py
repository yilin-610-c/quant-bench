import triton
import triton.language as tl


@triton.jit
def _rotate(x, partner, d, pos):
    j = d % 64
    angle = pos.to(tl.float32) * tl.exp(-j.to(tl.float32) * 0.2059102893371582)
    c = tl.cos(angle)
    s = tl.sin(angle)
    a = tl.where(d < 64, x, partner)
    b = tl.where(d < 64, partner, x)
    out = tl.where(d < 64, a * c - b * s, b * c + a * s)
    return out.to(tl.float16).to(tl.float32)


@triton.jit
def _append(QKV, PageIds, History, Cache, P: tl.constexpr):
    b = tl.program_id(0)
    kind_head = tl.program_id(1)
    kind = kind_head // 8
    head = kind_head % 8
    pos = tl.load(History + b)
    page_id = tl.load(PageIds + b * 2 * P + kind * P + pos // 64)
    slot = head * 64 + pos % 64

    d = tl.arange(0, 128)
    base = b * 6144 + tl.where(kind == 0, 4096 + head * 128, 5120 + head * 128)
    x = tl.load(QKV + base + d).to(tl.float32)
    if kind == 0:
        other_d = tl.where(d < 64, d + 64, d - 64)
        other = tl.load(QKV + base + other_d).to(tl.float32)
        x = _rotate(x, other, d, pos)

    lo = tl.min(x, 0)
    hi = tl.max(x, 0)
    span = hi - lo
    scale = ((span / 15.0).to(tl.float16)).to(tl.float32)
    zero = ((-15.0 * lo / span).to(tl.float16)).to(tl.float32)
    q = tl.round(x * (1.0 / scale) + zero)
    q = tl.minimum(15.0, tl.maximum(0.0, q)).to(tl.int32)

    pair = tl.arange(0, 64)
    packed = tl.load(q + pair * 2) | (tl.load(q + pair * 2 + 1) << 4)
    byte_offset = page_id * 34816 + slot * 64 + pair
    tl.store(Cache + byte_offset, packed.to(tl.uint8).to(tl.int8))

    meta = tl.cast(Cache, tl.pointer_type(tl.float16))
    tl.store(meta + page_id * 17408 + 16384 + slot, scale.to(tl.float16))
    tl.store(meta + page_id * 17408 + 16896 + slot, zero.to(tl.float16))


@triton.jit
def _attention(QKV, PageIds, History, Cache, Y, P: tl.constexpr,
               BLOCK_S: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(History + b)
    kvh = h // 4

    d = tl.arange(0, 128)
    qbase = b * 6144 + h * 128
    qx = tl.load(QKV + qbase + d).to(tl.float32)
    qother = tl.load(QKV + qbase + tl.where(d < 64, d + 64, d - 64)).to(tl.float32)
    q = _rotate(qx, qother, d, pos)

    kbase = b * 6144 + 4096 + kvh * 128
    kx = tl.load(QKV + kbase + d).to(tl.float32)
    kother = tl.load(QKV + kbase + tl.where(d < 64, d + 64, d - 64)).to(tl.float32)
    current_k = _rotate(kx, kother, d, pos)
    vbase = b * 6144 + 5120 + kvh * 128
    current_v = tl.load(QKV + vbase + d).to(tl.float32)

    meta = tl.cast(Cache, tl.pointer_type(tl.float16))
    m = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0.0, tl.float32)
    accum = tl.full((128,), 0.0, tl.float32)

    for start in range(0, pos + 1, BLOCK_S):
        tok = start + tl.arange(0, BLOCK_S)
        valid = tok <= pos
        is_current = tok == pos
        page_id = tl.load(
            PageIds + b * 2 * P + (tok // 64),
            mask=valid & ~is_current,
            other=0,
        )
        slot = kvh * 64 + tok % 64
        packed_offset = page_id[:, None] * 34816 + slot[:, None] * 64 + (d[None, :] // 2)
        packed = tl.load(
            Cache + packed_offset,
            mask=valid[:, None] & ~is_current[:, None],
            other=0,
        ).to(tl.int32) & 255
        code = tl.where((d[None, :] & 1) == 0, packed & 15, (packed >> 4) & 15)

        scale = tl.load(
            meta + page_id * 17408 + 16384 + slot,
            mask=valid & ~is_current,
            other=0,
        ).to(tl.float32)
        zero = tl.load(
            meta + page_id * 17408 + 16896 + slot,
            mask=valid & ~is_current,
            other=0,
        ).to(tl.float32)
        offset = (-scale * zero).to(tl.float16).to(tl.float32)
        decoded = (scale[:, None] * code.to(tl.float32) + offset[:, None]).to(
            tl.float16
        ).to(tl.float32)

        keys = tl.where(is_current[:, None], current_k[None, :], decoded)
        values = tl.where(is_current[:, None], current_v[None, :], decoded)
        # Historical K and V have distinct physical pages and metadata.
        vpage = tl.load(
            PageIds + b * 2 * P + P + (tok // 64),
            mask=valid & ~is_current,
            other=0,
        )
        vpacked_offset = vpage[:, None] * 34816 + slot[:, None] * 64 + (d[None, :] // 2)
        vpacked = tl.load(
            Cache + vpacked_offset,
            mask=valid[:, None] & ~is_current[:, None],
            other=0,
        ).to(tl.int32) & 255
        vcode = tl.where((d[None, :] & 1) == 0, vpacked & 15, (vpacked >> 4) & 15)
        vscale = tl.load(
            meta + vpage * 17408 + 16384 + slot,
            mask=valid & ~is_current,
            other=0,
        ).to(tl.float32)
        vzero = tl.load(
            meta + vpage * 17408 + 16896 + slot,
            mask=valid & ~is_current,
            other=0,
        ).to(tl.float32)
        voffset = (-vscale * vzero).to(tl.float16).to(tl.float32)
        vdecoded = (vscale[:, None] * vcode.to(tl.float32) + voffset[:, None]).to(
            tl.float16
        ).to(tl.float32)
        values = tl.where(is_current[:, None], current_v[None, :], vdecoded)

        logits = tl.sum(keys * q[None, :], 1) * 0.08838834764831845
        logits = tl.where(valid, logits, -float("inf"))
        chunk_m = tl.max(logits, 0)
        new_m = tl.maximum(m, chunk_m)
        old_scale = tl.exp(m - new_m)
        weights = tl.exp(logits - new_m)
        weights = tl.where(valid, weights, 0.0)
        accum = accum * old_scale + tl.sum(weights[:, None] * values, 0)
        denom = denom * old_scale + tl.sum(weights, 0)
        m = new_m

    result = accum / (denom + 1.0e-6)
    tl.store(Y + b * 4096 + h * 128 + d, result.to(tl.float16))


def run(QKV, PageIds, History, Cache, Y):
    m = QKV.shape[0]
    p = PageIds.shape[2]
    _append[(m, 16)](QKV, PageIds, History, Cache, p, num_warps=4)
    _attention[(m, 32)](
        QKV, PageIds, History, Cache, Y, p, 16, num_warps=4
    )
    return Y
