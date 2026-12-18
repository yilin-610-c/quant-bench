import torch
import triton as tr
import triton.language as tl


@tr.jit
def _gemv(A, Q, Z, S, S1, AS, Y, T,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          CHUNK: tl.constexpr, NS: tl.constexpr):
    b = tl.program_id(0)
    split = tl.program_id(1)
    m = tl.program_id(2)

    i = tl.arange(0, 16)
    kk = split * CHUNK + tl.arange(0, CHUNK)
    w = i % 8
    v = i // 8
    n0 = b * 32 + v * 8 + w
    n1 = n0 + 16

    c = kk // 32
    x = (kk // 16) % 2
    yy = (kk // 4) % 4
    t = kk % 4
    addr = (b * (K * 16) + c[None, :] * 512
            + w[:, None] * 64 + yy[None, :] * 16
            + x[None, :] * 8 + v[:, None] * 4 + t[None, :])
    p = tl.load(Q + addr, kk[None, :] < K, other=0).to(tl.int32)
    q0 = p & 15
    q1 = (p >> 4) & 15

    meta0 = (kk[None, :] // 128) * N + b * 32 + 4 * w[:, None] + v[:, None]
    meta1 = meta0 + 2
    mask = kk[None, :] < K
    s0 = tl.load(S + meta0, mask, other=0).to(tl.int32) & 255
    s1 = tl.load(S + meta1, mask, other=0).to(tl.int32) & 255
    z0 = tl.load(Z + meta0, mask, other=0).to(tl.int32)
    z1 = tl.load(Z + meta1, mask, other=0).to(tl.int32)
    w0 = (q0 * s0 + z0).to(tl.int8).to(tl.int32)
    w1 = (q1 * s1 + z1).to(tl.int8).to(tl.int32)
    av = tl.load(A + m * K + kk, kk < K, other=0).to(tl.int32)
    d0 = tl.sum(w0 * av[None, :], axis=1)
    d1 = tl.sum(w1 * av[None, :], axis=1)

    if NS == 1:
        a_scale = tl.load(AS + m).to(tl.float32)
        g0 = a_scale * tl.load(S1 + n0).to(tl.float32)
        g1 = a_scale * tl.load(S1 + n1).to(tl.float32)
        tl.store(Y + m * N + n0, d0.to(tl.float32) * g0)
        tl.store(Y + m * N + n1, d1.to(tl.float32) * g1)
    else:
        base = split * M * N + m * N
        tl.store(T + base + n0, d0)
        tl.store(T + base + n1, d1)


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
        result = acc.to(tl.float32) * gain
        tl.store(Y + rm[:, None] * N + rn[None, :], result, mask)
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
        chunk = 512
        splits = tr.cdiv(k, chunk)
        tmp = (torch.empty((splits, m, n), device=A.device, dtype=torch.int32)
               if splits > 1 else Y)
        _gemv[(n // 32, splits, m)](
            A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y, tmp,
            m, n, k, chunk, splits, num_warps=4)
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
