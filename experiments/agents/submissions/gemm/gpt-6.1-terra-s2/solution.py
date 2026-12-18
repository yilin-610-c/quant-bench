import torch
import triton as tr
import triton.language as tl


@tr.jit
def _small_m(A, Q, Z, S, S1, AS, Y, T,
             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             GROUPS_PER_SPLIT: tl.constexpr, SPLITS: tl.constexpr):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    m = tl.program_id(2)

    r = tl.arange(0, 16)
    k = tl.arange(0, 128)
    w = r % 8
    v = r // 8
    n0 = b * 32 + v * 8 + w
    n1 = n0 + 16
    c = k // 32
    x = (k // 16) % 2
    yy = (k // 4) % 4
    t = k % 4
    local_addr = (c[None, :] * 512 + w[:, None] * 64
                  + yy[None, :] * 16 + x[None, :] * 8
                  + v[:, None] * 4 + t[None, :])
    d0 = tl.full((16,), 0, tl.int32)
    d1 = tl.full((16,), 0, tl.int32)

    for j in range(GROUPS_PER_SPLIT):
        group = sp * GROUPS_PER_SPLIT + j
        valid = group < K // 128
        p = tl.load(Q + b * K * 16 + group * 2048 + local_addr,
                    valid, other=0).to(tl.int32)
        md = group * N + b * 32 + 4 * w + v
        s0 = tl.load(S + md, valid, other=0).to(tl.int32) & 255
        s1 = tl.load(S + md + 2, valid, other=0).to(tl.int32) & 255
        z0 = tl.load(Z + md, valid, other=0).to(tl.int32)
        z1 = tl.load(Z + md + 2, valid, other=0).to(tl.int32)
        w0 = ((p & 15) * s0[:, None] + z0[:, None]).to(tl.int8).to(tl.int32)
        w1 = (((p >> 4) & 15) * s1[:, None] + z1[:, None]).to(tl.int8).to(tl.int32)
        av = tl.load(A + m * K + group * 128 + k,
                     valid, other=0).to(tl.int32)
        d0 += tl.sum(w0 * av[None, :], axis=1)
        d1 += tl.sum(w1 * av[None, :], axis=1)

    if SPLITS == 1:
        a = tl.load(AS + m).to(tl.float32)
        g0 = a * tl.load(S1 + n0).to(tl.float32)
        g1 = a * tl.load(S1 + n1).to(tl.float32)
        tl.store(Y + m * N + n0, d0.to(tl.float32) * g0)
        tl.store(Y + m * N + n1, d1.to(tl.float32) * g1)
    else:
        off = sp * M * N + m * N
        tl.store(T + off + n0, d0)
        tl.store(T + off + n1, d1)


@tr.jit
def _unpack(Q, Z, S, W, N: tl.constexpr, K: tl.constexpr):
    b = tl.program_id(0)
    group = tl.program_id(1)
    r = tl.arange(0, 16)
    k = tl.arange(0, 128)
    w = r % 8
    v = r // 8
    n0 = b * 32 + v * 8 + w
    n1 = n0 + 16
    c = k // 32
    x = (k // 16) % 2
    yy = (k // 4) % 4
    t = k % 4
    addr = (b * K * 16 + group * 2048 + c[None, :] * 512
            + w[:, None] * 64 + yy[None, :] * 16
            + x[None, :] * 8 + v[:, None] * 4 + t[None, :])
    p = tl.load(Q + addr).to(tl.int32)
    md = group * N + b * 32 + 4 * w + v
    s0 = tl.load(S + md).to(tl.int32) & 255
    s1 = tl.load(S + md + 2).to(tl.int32) & 255
    z0 = tl.load(Z + md).to(tl.int32)
    z1 = tl.load(Z + md + 2).to(tl.int32)
    w0 = ((p & 15) * s0[:, None] + z0[:, None]).to(tl.int8)
    w1 = (((p >> 4) & 15) * s1[:, None] + z1[:, None]).to(tl.int8)
    kk = group * 128 + k
    tl.store(W + n0[:, None] * K + kk[None, :], w0)
    tl.store(W + n1[:, None] * K + kk[None, :], w1)


@tr.jit
def _matmul(A, Q, Z, S, S1, AS, Y, T,
            M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
            SPLIT: tl.constexpr, STEPS: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    ps = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    b = rn // 32
    u = (rn // 16) % 2
    v = (rn // 8) % 2
    w = rn % 8
    mn = b * 32 + 4 * w + 2 * u + v
    acc = tl.full((BM, BN), 0, tl.int32)

    for j in range(STEPS):
        k = (ps * STEPS + j) * BK + rk
        av = tl.load(A + rm[:, None] * K + k[None, :],
                     (rm[:, None] < M) & (k[None, :] < K), other=0)
        c = k // 32
        x = (k // 16) % 2
        yy = (k // 4) % 4
        t = k % 4
        addr = (b[None, :] * (K * 16) + c[:, None] * 512
                + w[None, :] * 64 + yy[:, None] * 16
                + x[:, None] * 8 + v[None, :] * 4 + t[:, None])
        p = tl.load(Q + addr,
                    (k[:, None] < K) & (rn[None, :] < N), other=0).to(tl.int32)
        q = (p >> (u[None, :] * 4)) & 15
        group = (ps * STEPS + j) * (BK // 128)
        md = group * N + mn
        ss = tl.load(S + md, (rn < N) & (group < K // 128), other=0).to(tl.int32) & 255
        zz = tl.load(Z + md, (rn < N) & (group < K // 128), other=0).to(tl.int32)
        weight = (q * ss[None, :] + zz[None, :]).to(tl.int8)
        acc = tl.dot(av, weight, acc)

    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if SPLIT == 1:
        a_scale = tl.load(AS + rm, rm < M, other=0).to(tl.float32)
        w_scale = tl.load(S1 + rn, rn < N, other=0).to(tl.float32)
        gain = a_scale[:, None] * w_scale[None, :]
        tl.store(Y + rm[:, None] * N + rn[None, :],
                 acc.to(tl.float32) * gain, mask)
    else:
        tl.store(T + ps * M * N + rm[:, None] * N + rn[None, :],
                 acc, mask)


@tr.jit
def _finish(T, S1, AS, Y,
            M: tl.constexpr, N: tl.constexpr,
            SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < M * N
    total = tl.full((BLOCK,), 0, tl.int32)
    for s in range(SPLIT):
        total += tl.load(T + s * M * N + idx, mask, other=0)
    m = idx // N
    n = idx % N
    a = tl.load(AS + m, mask, other=0).to(tl.float32)
    b = tl.load(S1 + n, mask, other=0).to(tl.float32)
    gain = a * b
    tl.store(Y + idx, total.to(tl.float32) * gain, mask)


def run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y):
    m, k = A.shape
    n = qweight.shape[0]

    if m <= 4:
        groups_per_split = 4
        splits = tr.cdiv(k // 128, groups_per_split)
        tmp = (torch.empty((splits, m, n), device=A.device, dtype=torch.int32)
               if splits > 1 else Y)
        _small_m[(n // 32, splits, m)](
            A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y, tmp,
            m, n, k, groups_per_split, splits, num_warps=4)
        if splits > 1:
            _finish[(tr.cdiv(m * n, 256),)](
                tmp, s1_scales, ascales, Y, m, n, splits, 256, num_warps=4)
    elif m >= 32 and m % 8 == 0:
        weights = torch.empty((n, k), device=A.device, dtype=torch.int8)
        _unpack[(n // 32, k // 128)](
            qweight, s2_zeros, s2_scales, weights, n, k, num_warps=4)
        dots = torch._int_mm(A, weights.t())
        _finish[(tr.cdiv(m * n, 256),)](
            dots, s1_scales, ascales, Y, m, n, 1, 256, num_warps=4)
    else:
        bm = 16 if m <= 16 else 32
        bn = 64
        bk = 128
        splits = 4 if m < 64 and k >= 2048 else 1
        steps = tr.cdiv(k, splits * bk)
        tmp = (torch.empty((splits, m, n), device=A.device, dtype=torch.int32)
               if splits > 1 else Y)
        _matmul[(tr.cdiv(m, bm), tr.cdiv(n, bn), splits)](
            A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y, tmp,
            m, n, k, bm, bn, bk, splits, steps, num_warps=4)
        if splits > 1:
            _finish[(tr.cdiv(m * n, 256),)](
                tmp, s1_scales, ascales, Y, m, n, splits, 256, num_warps=4)
