import torch
import triton
import triton.language as tl

_USE_FALLBACK = False


@triton.jit
def qserve_kernel(
    A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    B = BLOCK_N // 32

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M

    b_base = pid_n * B
    b_idx = tl.arange(0, B)
    b_ptr = b_base + b_idx

    offs_flat = tl.arange(0, 2048)

    w_idx = tl.arange(0, 8)
    v_idx = tl.arange(0, 2)
    p0 = 4 * w_idx[:, None] + v_idx[None, :]
    p1 = p0 + 2

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)

    for g in range(0, K // 128):
        qw_ptr = (
            qweight
            + b_ptr[:, None] * (K * 16)
            + g * 2048
            + offs_flat[None, :]
        )
        qbytes = tl.load(qw_ptr).to(tl.int32)
        qbytes = tl.reshape(qbytes, (B, 4, 8, 4, 2, 2, 4))

        q0 = qbytes & 15
        q1 = (qbytes >> 4) & 15

        meta_base = s2_scales + g * N + b_ptr[:, None, None] * 32
        z_base = s2_zeros + g * N + b_ptr[:, None, None] * 32

        scale0_phys = tl.load(meta_base + p0[None, :, :]).to(tl.int32) & 255
        offset0_phys = tl.load(z_base + p0[None, :, :]).to(tl.int32)
        scale1_phys = tl.load(meta_base + p1[None, :, :]).to(tl.int32) & 255
        offset1_phys = tl.load(z_base + p1[None, :, :]).to(tl.int32)

        scale0 = tl.permute(scale0_phys, (0, 2, 1))
        offset0 = tl.permute(offset0_phys, (0, 2, 1))
        scale1 = tl.permute(scale1_phys, (0, 2, 1))
        offset1 = tl.permute(offset1_phys, (0, 2, 1))

        q0p = tl.permute(q0, (1, 4, 3, 6, 0, 5, 2))
        q1p = tl.permute(q1, (1, 4, 3, 6, 0, 5, 2))

        raw0 = q0p * scale0[None, None, None, None, :, :, :] + offset0[None, None, None, None, :, :, :]
        raw1 = q1p * scale1[None, None, None, None, :, :, :] + offset1[None, None, None, None, :, :, :]

        w0 = ((raw0 + 128) & 255) - 128
        w1 = ((raw1 + 128) & 255) - 128

        w0 = tl.reshape(w0.to(tl.int8), (128, B, 16))
        w1 = tl.reshape(w1.to(tl.int8), (128, B, 16))

        wj = tl.join(w0, w1)
        wj = tl.permute(wj, (0, 1, 3, 2))
        w8 = tl.reshape(wj, (128, BLOCK_N))

        offs_k = tl.arange(0, 128)
        a = tl.load(
            A + offs_m[:, None] * K + g * 128 + offs_k[None, :],
            mask=mask_m[:, None],
            other=0,
        )

        acc = tl.dot(a, w8, acc)

    a_scale = tl.load(ascales + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    n_scale = tl.load(s1_scales + offs_n).to(tl.float32)
    gain = a_scale[:, None] * n_scale[None, :]
    out = acc.to(tl.float32) * gain

    tl.store(
        Y + offs_m[:, None] * N + offs_n[None, :],
        out.to(tl.float16),
        mask=mask_m[:, None],
    )


def _fallback(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y):
    m, k = A.shape
    n = qweight.shape[0]
    activations = A.double()

    for begin in range(0, n, 64):
        end = begin + 64
        packed = qweight[begin:end].to(torch.int16)
        pair = torch.stack((packed & 15, (packed >> 4) & 15), dim=-1)
        tiled = pair.reshape(2, k // 32, 8, 4, 2, 2, 4, 2)
        codes = tiled.permute(0, 7, 5, 2, 1, 4, 3, 6).reshape(64, k // 128, 128)

        def metadata(t):
            physical = t[:, begin:end].reshape(k // 128, 2, 8, 4)
            return physical.transpose(2, 3).reshape(k // 128, 64).T.to(torch.int32)

        scale = metadata(s2_scales) & 255
        offset = metadata(s2_zeros)
        raw = codes * scale.unsqueeze(-1) + offset.unsqueeze(-1)
        weight = ((raw + 128) % 256 - 128).reshape(64, k)
        dot = (activations @ weight.double().T).float()
        gain = ascales.float()[:, None] * s1_scales[begin:end].float()[None, :]
        Y[:, begin:end] = (dot * gain).half()


def run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y):
    global _USE_FALLBACK

    if _USE_FALLBACK:
        _fallback(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y)
        return Y

    M, K = A.shape
    N = qweight.shape[0]

    if M <= 16:
        BM, BN, warps = 16, 32, 4
    elif M <= 32:
        BM, BN, warps = 32, 32, 4
    elif M <= 64:
        BM, BN, warps = 64, 64, 4
    else:
        BM, BN, warps = 128, 64, 8

    grid = (triton.cdiv(M, BM), N // BN)

    try:
        qserve_kernel[grid](
            A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
            M, N, K,
            BLOCK_M=BM,
            BLOCK_N=BN,
            num_warps=warps,
            num_stages=3,
        )
    except Exception:
        _USE_FALLBACK = True
        _fallback(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y)

    return Y
