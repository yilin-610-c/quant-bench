import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def _decode(QKV, IDS, HIST, CACHE, Y, P: tl.constexpr, T: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = h // 4
    n = tl.load(HIST + b)

    d = tl.arange(0, 128)
    j = d % 64
    tt = tl.arange(0, T)

    freq = libdevice.pow(
        tl.full((128,), 500000.0, tl.float64),
        -j.to(tl.float64) * 0.015625,
    )
    angle = n.to(tl.float64) * freq
    cs = libdevice.cos(angle)
    sn = libdevice.sin(angle)

    qa = tl.load(QKV + b * 6144 + h * 128 + j).to(tl.float64)
    qb = tl.load(QKV + b * 6144 + h * 128 + j + 64).to(tl.float64)
    qr64 = tl.where(d < 64, qa * cs - qb * sn, qb * cs + qa * sn)
    qr = qr64.to(tl.float32).to(tl.float16).to(tl.float32)

    ka = tl.load(QKV + b * 6144 + 4096 + g * 128 + j).to(tl.float64)
    kb = tl.load(QKV + b * 6144 + 4096 + g * 128 + j + 64).to(tl.float64)
    kr64 = tl.where(d < 64, ka * cs - kb * sn, kb * cs + ka * sn)
    kr = kr64.to(tl.float32).to(tl.float16).to(tl.float32)
    vr = tl.load(QKV + b * 6144 + 5120 + g * 128 + d).to(tl.float32)

    c16 = tl.cast(CACHE, tl.pointer_type(tl.float16))
    valid_page = tt < 64 * P
    hist = tt < n
    kp = tl.load(IDS + b * (2 * P) + tt // 64, mask=valid_page, other=0)
    vp = tl.load(IDS + b * (2 * P) + P + tt // 64, mask=valid_page, other=0)
    slot = g * 64 + tt % 64

    ks = tl.load(c16 + kp * 17408 + 16384 + slot, mask=hist, other=0).to(tl.float32)
    kz = tl.load(c16 + kp * 17408 + 16896 + slot, mask=hist, other=0).to(tl.float32)
    kbyte = tl.load(
        CACHE + kp[:, None] * 34816 + slot[:, None] * 64 + d[None, :] // 2,
        mask=hist[:, None],
        other=0,
    ).to(tl.uint8).to(tl.int32)
    kcode = (kbyte >> ((d[None, :] % 2) * 4)) & 15
    kbias = (-ks * kz).to(tl.float16).to(tl.float32)
    kh = tl.fma(kcode.to(tl.float32), ks[:, None], kbias[:, None])
    kh = kh.to(tl.float16).to(tl.float32)
    kval = tl.where(tt[:, None] == n, kr[None, :], kh)

    logits = tl.sum(kval * qr[None, :], axis=1) * 0.08838834764831845
    logits = tl.where(tt <= n, logits, -float("inf"))
    mx = tl.max(logits, axis=0)
    weights = tl.exp(logits - mx)
    denom = tl.sum(weights, axis=0) + 1.0e-6

    vs = tl.load(c16 + vp * 17408 + 16384 + slot, mask=hist, other=0).to(tl.float32)
    vz = tl.load(c16 + vp * 17408 + 16896 + slot, mask=hist, other=0).to(tl.float32)
    vbyte = tl.load(
        CACHE + vp[:, None] * 34816 + slot[:, None] * 64 + d[None, :] // 2,
        mask=hist[:, None],
        other=0,
    ).to(tl.uint8).to(tl.int32)
    vcode = (vbyte >> ((d[None, :] % 2) * 4)) & 15
    vbias = (-vs * vz).to(tl.float16).to(tl.float32)
    vh = tl.fma(vcode.to(tl.float32), vs[:, None], vbias[:, None])
    vh = vh.to(tl.float16).to(tl.float32)
    vval = tl.where(tt[:, None] == n, vr[None, :], vh)
    result = tl.sum(weights[:, None] * vval, axis=0) / denom
    tl.store(Y + b * 4096 + h * 128 + d, result)

    if h % 4 == 0:
        kl = tl.min(kr, axis=0)
        khigh = tl.max(kr, axis=0)
        kd = khigh - kl
        kscale = (kd * (1.0 / 15.0)).to(tl.float16).to(tl.float32)
        kzero = tl.div_rn(-15.0 * kl, kd).to(tl.float16).to(tl.float32)
        kinv = tl.div_rn(1.0, kscale)
        kqf = tl.minimum(tl.maximum(kr * kinv + kzero, 0.0), 15.0)
        kq = tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[kqf],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )

        vl = tl.min(vr, axis=0)
        vhigh = tl.max(vr, axis=0)
        vd = vhigh - vl
        vscale = (vd * (1.0 / 15.0)).to(tl.float16).to(tl.float32)
        vzero = tl.div_rn(-15.0 * vl, vd).to(tl.float16).to(tl.float32)
        vinv = tl.div_rn(1.0, vscale)
        vqf = tl.minimum(tl.maximum(vr * vinv + vzero, 0.0), 15.0)
        vq = tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[vqf],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )

        idx = tl.arange(0, 64)
        ke = tl.gather(kq, idx * 2, axis=0)
        ko = tl.gather(kq, idx * 2 + 1, axis=0)
        ve = tl.gather(vq, idx * 2, axis=0)
        vo = tl.gather(vq, idx * 2 + 1, axis=0)
        cur_kp = tl.load(IDS + b * (2 * P) + n // 64)
        cur_vp = tl.load(IDS + b * (2 * P) + P + n // 64)
        cur_slot = g * 64 + n % 64
        tl.store(CACHE + cur_kp * 34816 + cur_slot * 64 + idx, (ke | (ko << 4)).to(tl.int8))
        tl.store(CACHE + cur_vp * 34816 + cur_slot * 64 + idx, (ve | (vo << 4)).to(tl.int8))
        tl.store(c16 + cur_kp * 17408 + 16384 + cur_slot, kscale)
        tl.store(c16 + cur_kp * 17408 + 16896 + cur_slot, kzero)
        tl.store(c16 + cur_vp * 17408 + 16384 + cur_slot, vscale)
        tl.store(c16 + cur_vp * 17408 + 16896 + cur_slot, vzero)


def run(QKV, PageIds, History, Cache, Y):
    m = QKV.shape[0]
    p = PageIds.shape[2]
    _decode[(m, 32)](
        QKV, PageIds, History, Cache, Y,
        P=p, T=tr.next_power_of_2(64 * p),
        num_warps=8,
        enable_fp_fusion=False,
    )
