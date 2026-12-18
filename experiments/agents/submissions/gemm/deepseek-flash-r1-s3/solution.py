import torch
import triton
import triton.language as tl

_USE_FALLBACK = False
_MIN_M_FALLBACK = 1 << 30


@triton.jit
def _gemm_kernel(
    A, QW, Z, S, S1, ASC, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M

    # decode logical n -> physical packing indices
    b = offs_n >> 5
    u = (offs_n >> 4) & 1
    v = (offs_n >> 3) & 1
    w = offs_n & 7

    npart = b * (16 * K) + 64 * w + 4 * v
    col = 32 * b + 4 * w + 2 * u + v
    sh = 4 * u

    acc = tl.zeros((BM, BN), tl.int32)

    NG = K // 128
    for g in range(0, NG):
        kk = tl.arange(0, 128)
        kg = g * 128 + kk
        c = kg >> 5
        x = (kg >> 4) & 1
        y = (kg >> 2) & 3
        t = kg & 3
        kpart = 512 * c + 16 * y + 8 * x + t

        addr = npart[None, :] + kpart[:, None]
        byte = tl.load(QW + addr).to(tl.int32)
        q = (byte >> sh[None, :]) & 15

        sc = tl.load(S + g * N + col).to(tl.int32) & 255
        of = tl.load(Z + g * N + col).to(tl.int32)

        raw = q * sc[None, :] + of[None, :]
        wt = ((raw + 128) & 255) - 128

        a = tl.load(
            A + offs_m[:, None] * K + kg[None, :],
            mask=mask_m[:, None],
            other=0,
        )
        acc = tl.dot(a, wt.to(tl.int8), acc)

    ga = tl.load(ASC + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    gn = tl.load(S1 + offs_n).to(tl.float32)
    out = acc.to(tl.float32) * (ga[:, None] * gn[None, :])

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

    M, K = A.shape
    N = qweight.shape[0]

    if (
        _USE_FALLBACK
        or K % 128 != 0
        or N % 64 != 0
        or M > _MIN_M_FALLBACK
    ):
        _fallback(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y)
        return Y

    if M <= 16:
        BM = 16
        warps = 4
    elif M <= 32:
        BM = 32
        warps = 4
    elif M <= 64:
        BM = 64
        warps = 4
    else:
        BM = 128
        warps = 8
    BN = 64

    grid = (triton.cdiv(M, BM), N // BN)

    try:
        _gemm_kernel[grid](
            A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
            M, N, K,
            BM=BM, BN=BN,
            num_warps=warps,
            num_stages=3,
        )
    except Exception:
        _USE_FALLBACK = True
        _fallback(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y)

    return Y
