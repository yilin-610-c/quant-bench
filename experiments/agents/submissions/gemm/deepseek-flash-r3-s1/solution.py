import torch
import triton
import triton.language as tl


@triton.jit
def _qserve_w4a8_g128_gemm(
    A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program computes a BLOCK_M x BLOCK_N output tile.
    # BLOCK_N is a multiple of 32, i.e. a whole number of 32-channel
    # QServe b-groups.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    NB: tl.constexpr = BLOCK_N // 32
    C = K // 32
    Groups = K // 128

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    # Logical output n indices in this tile.
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Metadata is addressed by [group, 32*b + 4*w + 2*u + v].
    b_n = n_offs >> 5
    n_loc = n_offs & 31
    u_n = (n_loc >> 4) & 1
    v_n = (n_loc >> 3) & 1
    w_n = n_loc & 7
    meta_col = b_n * 32 + 4 * w_n + 2 * u_n + v_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    # Per-b-group packed-byte bases for this tile.
    b_idx = pid_n * NB + tl.arange(0, NB)

    u_axis = tl.arange(0, 2)
    byte_offs = tl.arange(0, 2048)

    for g in range(0, Groups):
        # Load the contiguous 2048-byte payload for each 32-channel b-group
        # and this 128-channel k-group.
        # Physical order inside the group: [c(4), w(8), y(4), x(2), v(2), t(4)].
        qptrs = (
            qweight
            + b_idx[:, None] * (C * 512)
            + g * 2048
            + byte_offs[None, :]
        )
        bvec = tl.load(qptrs).to(tl.int32)
        bvec = tl.reshape(bvec, (NB, 4, 8, 4, 2, 2, 4))

        # Add the nibble selector u and decode q = (byte >> (4*u)) & 15.
        q = (
            bvec[:, None, :, :, :, :, :, :]
            >> (u_axis[None, :, None, None, None, None, None, None] * 4)
        ) & 15
        # Current dims: [b, u, c, w, y, x, v, t]
        # Want:         [c, x, y, t, b, u, v, w]
        q = tl.trans(q, 2, 5, 4, 7, 0, 1, 6, 3)
        wt_raw = tl.reshape(q, (128, BLOCK_N))

        # Group scale and offset for each output channel in the tile.
        meta = g * N + meta_col
        scale = tl.load(s2_scales + meta).to(tl.int32) & 255
        offset = tl.load(s2_zeros + meta).to(tl.int32)

        raw = wt_raw * scale[None, :] + offset[None, :]
        w8 = (((raw + 128) & 255) - 128).to(tl.int8)

        k_offs = g * 128 + tl.arange(0, 128)
        a = tl.load(
            A + m_offs[:, None] * K + k_offs[None, :],
            mask=m_mask[:, None],
            other=0,
        ).to(tl.int8)

        acc = tl.dot(a, w8, acc, out_dtype=tl.int32)

    a_scale = tl.load(ascales + m_offs, mask=m_mask, other=0).to(tl.float32)
    n_scale = tl.load(s1_scales + n_offs).to(tl.float32)
    gain = a_scale[:, None] * n_scale[None, :]

    out = acc.to(tl.float32) * gain
    tl.store(
        Y + m_offs[:, None] * N + n_offs[None, :],
        out.to(tl.float16),
        mask=m_mask[:, None],
    )


def _pick_config(M, N):
    if M <= 16:
        return 16, 32, 4, 4
    if M <= 32:
        return 32, 32, 4, 4
    if M <= 64:
        if N % 64 == 0:
            return 64, 64, 8, 3
        return 64, 32, 4, 3
    if N % 64 == 0:
        return 128, 64, 8, 3
    return 128, 32, 8, 3


def run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y):
    M, K = A.shape
    N = qweight.shape[0]

    block_m, block_n, num_warps, num_stages = _pick_config(M, N)

    num_m = triton.cdiv(M, block_m)
    num_n = N // block_n

    _qserve_w4a8_g128_gemm[(num_m, num_n)](
        A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
        M, N, K,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return Y
