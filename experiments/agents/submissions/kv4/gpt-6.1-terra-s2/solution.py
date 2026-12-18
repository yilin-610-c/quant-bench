import math
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice

_A = tuple(math.pow(500000.0, -i / 8.0) for i in range(8))
_B = tuple(math.pow(500000.0, -i / 64.0) for i in range(8))


@tr.jit
def _prepare(QKV, IDS, HIST, CACHE, ROT, P: tl.constexpr,
             A: tl.constexpr, B: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.load(HIST + b)
    d = tl.arange(0, 128)
    j = d % 64

    fa = tl.full((128,), A[0], tl.float64)
    fb = tl.full((128,), B[0], tl.float64)
    for i in tl.static_range(1, 8):
        fa = tl.where(j // 8 == i, A[i], fa)
        fb = tl.where(j % 8 == i, B[i], fb)
    angle = n.to(tl.float64) * (fa * fb)
    cs = libdevice.cos(angle)
    sn = libdevice.sin(angle)

    a = tl.load(QKV + b * 6144 + h * 128 + j).to(tl.float64)
    c = tl.load(QKV + b * 6144 + h * 128 + j + 64).to(tl.float64)
    x64 = tl.where(d < 64, a * cs - c * sn, c * cs + a * sn)
    x = x64.to(tl.float32).to(tl.float16).to(tl.float32)
    tl.store(ROT + b * 5120 + h * 128 + d, x)

    if h >= 32:
        g = h - 32
        v = tl.load(QKV + b * 6144 + 5120 + g * 128 + d).to(tl.float32)

        low = tl.min(x, axis=0)
        high = tl.max(x, axis=0)
        delta = high - low
        scale = (delta * (1.0 / 15.0)).to(tl.float16).to(tl.float32)
        zero = tl.div_rn(-15.0 * low, delta).to(tl.float16).to(tl.float32)
        inv = tl.div_rn(1.0, scale)
        qf = tl.minimum(tl.maximum(x * inv + zero, 0.0), 15.0)
        q = tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;", "=r,f", [qf],
            dtype=tl.int32, is_pure=True, pack=1,
        )

        vl = tl.min(v, axis=0)
        vh = tl.max(v, axis=0)
        vd = vh - vl
        vs = (vd * (1.0 / 15.0)).to(tl.float16).to(tl.float32)
        vz = tl.div_rn(-15.0 * vl, vd).to(tl.float16).to(tl.float32)
        vi = tl.div_rn(1.0, vs)
        vf = tl.minimum(tl.maximum(v * vi + vz, 0.0), 15.0)
        vq = tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;", "=r,f", [vf],
            dtype=tl.int32, is_pure=True, pack=1,
        )

        ix = tl.arange(0, 64)
        qe = tl.gather(q, ix * 2, axis=0)
        qo = tl.gather(q, ix * 2 + 1, axis=0)
        ve = tl.gather(vq, ix * 2, axis=0)
        vo = tl.gather(vq, ix * 2 + 1, axis=0)
        kp = tl.load(IDS + b * (2 * P) + n // 64)
        vp = tl.load(IDS + b * (2 * P) + P + n // 64)
        slot = g * 64 + n % 64
        tl.store(CACHE + kp * 34816 + slot * 64 + ix,
                 (qe | (qo << 4)).to(tl.int8))
        tl.store(CACHE + vp * 34816 + slot * 64 + ix,
                 (ve | (vo << 4)).to(tl.int8))
        c16 = tl.cast(CACHE, tl.pointer_type(tl.float16))
        tl.store(c16 + kp * 17408 + 16384 + slot, scale)
        tl.store(c16 + kp * 17408 + 16896 + slot, zero)
        tl.store(c16 + vp * 17408 + 16384 + slot, vs)
        tl.store(c16 + vp * 17408 + 16896 + slot, vz)


@tr.jit
def _attention(QKV, IDS, HIST, CACHE, ROT, Y,
               P: tl.constexpr, T: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = h // 4
    n = tl.load(HIST + b)
    d = tl.arange(0, 128)
    t = tl.arange(0, T)
    hist = t < n
    valid = t < 64 * P
    slot = g * 64 + t % 64
    c16 = tl.cast(CACHE, tl.pointer_type(tl.float16))

    q = tl.load(ROT + b * 5120 + h * 128 + d).to(tl.float32)
    curk = tl.load(ROT + b * 5120 + (32 + g) * 128 + d).to(tl.float32)
    kp = tl.load(IDS + b * (2 * P) + t // 64, mask=valid, other=0)
    ks = tl.load(c16 + kp * 17408 + 16384 + slot,
                 mask=hist, other=0).to(tl.float32)
    kz = tl.load(c16 + kp * 17408 + 16896 + slot,
                 mask=hist, other=0).to(tl.float32)
    byte = tl.load(
        CACHE + kp[:, None] * 34816 + slot[:, None] * 64 + d[None, :] // 2,
        mask=hist[:, None], other=0,
    ).to(tl.uint8).to(tl.int32)
    code = (byte >> ((d[None, :] % 2) * 4)) & 15
    bias = (-ks * kz).to(tl.float16).to(tl.float32)
    k = tl.fma(code.to(tl.float32), ks[:, None], bias[:, None])
    k = k.to(tl.float16).to(tl.float32)
    k = tl.where(t[:, None] == n, curk[None, :], k)
    logits = tl.sum(k * q[None, :], axis=1) * 0.08838834764831845
    logits = tl.where(t <= n, logits, -float("inf"))
    mx = tl.max(logits, axis=0)
    w = tl.exp(logits - mx)
    denom = tl.sum(w, axis=0) + 1.0e-6

    vp = tl.load(IDS + b * (2 * P) + P + t // 64, mask=valid, other=0)
    vs = tl.load(c16 + vp * 17408 + 16384 + slot,
                 mask=hist, other=0).to(tl.float32)
    vz = tl.load(c16 + vp * 17408 + 16896 + slot,
                 mask=hist, other=0).to(tl.float32)
    vb = tl.load(
        CACHE + vp[:, None] * 34816 + slot[:, None] * 64 + d[None, :] // 2,
        mask=hist[:, None], other=0,
    ).to(tl.uint8).to(tl.int32)
    vc = (vb >> ((d[None, :] % 2) * 4)) & 15
    v_bias = (-vs * vz).to(tl.float16).to(tl.float32)
    v = tl.fma(vc.to(tl.float32), vs[:, None], v_bias[:, None])
    v = v.to(tl.float16).to(tl.float32)
    curv = tl.load(QKV + b * 6144 + 5120 + g * 128 + d).to(tl.float32)
    v = tl.where(t[:, None] == n, curv[None, :], v)
    out = tl.sum(w[:, None] * v, axis=0) / denom
    tl.store(Y + b * 4096 + h * 128 + d, out)


def run(QKV, PageIds, History, Cache, Y):
    m = QKV.shape[0]
    p = PageIds.shape[2]
    rot = torch.empty((m, 40, 128), device=QKV.device, dtype=torch.float16)
    _prepare[(m, 40)](
        QKV, PageIds, History, Cache, rot, p, _A, _B,
        num_warps=4, enable_fp_fusion=False,
    )
    _attention[(m, 32)](
        QKV, PageIds, History, Cache, rot, Y,
        p, tr.next_power_of_2(64 * p),
        num_warps=8, enable_fp_fusion=False,
    )
