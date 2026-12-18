import torch
import triton
import triton.language as tl


@triton.jit
def _qserve_kernel(
    A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    C = K // 32
    Groups = K // 128

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nl = offs_n & 31
    b_n = offs_n >> 5
    u_n = (nl >> 4) & 1
    v_n = (nl >> 3) & 1
    w_n = nl & 7
    meta_col = b_n * 32 + 4 * w_n + 2 * u_n + v_n
    shift = 4 * u_n

    kk = tl.arange(0, 128)
    c_k = kk >> 5
    x_k = (kk >> 4) & 1
    y_k = (kk >> 2) & 3
    t_k = kk & 3

    # Byte offset inside one (b, k-group) 2048-byte payload.
    inner = (c_k[None, :] * 512
             + y_k[None, :] * 16
             + x_k[None, :] * 8
             + t_k[None, :]
             + w_n[:, None] * 64
             + v_n[:, None] * 4)
    base = b_n[:, None] * (C * 512)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    a_ptrs = A + offs_m[:, None] * K + kk[None, :]

    for g in range(Groups):
        byt = tl.load(qweight + base + g * 2048 + inner).to(tl.int32) & 255
        q = (byt >> shift[:, None]) & 15

        meta = g * N + meta_col
        sc = tl.load(s2_scales + meta).to(tl.int32) & 255
        of = tl.load(s2_zeros + meta).to(tl.int32)

        raw = q * sc[:, None] + of[:, None]
        w8 = (((raw + 128) & 255) - 128).to(tl.int8)
        wt = tl.trans(w8)

        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0).to(tl.int8)
        acc = tl.dot(a, wt, acc, out_dtype=tl.int32)

        a_ptrs += 128

    a_scale = tl.load(ascales + offs_m, mask=m_mask, other=0.0).to(tl.float32)
    n_scale = tl.load(s1_scales + offs_n).to(tl.float32)
    out = acc.to(tl.float32) * (a_scale[:, None] * n_scale[None, :])

    tl.store(
        Y + offs_m[:, None] * N + offs_n[None, :],
        out.to(tl.float16),
        mask=m_mask[:, None],
    )


def _config(M):
    if M <= 16:
        return 16, 32, 4, 4
    if M <= 32:
        return 32, 32, 4, 4
    if M <= 64:
        return 64, 32, 4, 4
    return 64, 64, 8, 4


def run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y):
    M, K = A.shape
    N = qweight.shape[0]

    bm, bn, nw, ns = _config(M)
    grid = (triton.cdiv(M, bm), N // bn)

    _qserve_kernel[grid](
        A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
        M, N, K,
        BLOCK_M=bm,
        BLOCK_N=bn,
        num_warps=nw,
        num_stages=ns,
    )
    return Y
