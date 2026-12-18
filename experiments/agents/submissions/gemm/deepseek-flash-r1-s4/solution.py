import torch
import triton
import triton.language as tl

_ERR = [False]


@triton.jit
def _kern(A, QW, Z, S, S1, ASC, Y, M, N, K,
          BM: tl.constexpr, BN: tl.constexpr, NC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M

    b = offs_n >> 5
    u = (offs_n >> 4) & 1
    v = (offs_n >> 3) & 1
    w = offs_n & 7

    col = 32 * b + 4 * w + 2 * u + v
    base = b * (4 * K) + 16 * w + v
    sh = 4 * u

    pc = (base[:, None, None]
          + 2 * tl.arange(0, 2)[None, :, None]
          + 4 * tl.arange(0, 4)[None, None, :])

    acc = tl.zeros((BM, BN), tl.int32)
    KK: tl.constexpr = 32 * NC

    for c0 in range(0, K // KK):
        idx = c0 * NC + tl.arange(0, NC)
        g = idx >> 2

        sco = tl.load(S + g[None, :] * N + col[:, None]).to(tl.int32) & 255
        ofo = tl.load(Z + g[None, :] * N + col[:, None]).to(tl.int32)

        wo = pc[:, None, :, :] + (128 * idx)[None, :, None, None]
        word = tl.load(QW + wo)

        ws = word >> sh[:, None, None, None]
        q0 = ws & 15
        q1 = (ws >> 8) & 15
        q2 = (ws >> 16) & 15
        q3 = (ws >> 24) & 15
        q = tl.join(tl.join(q0, q1), tl.join(q2, q3))

        c6 = sco[:, :, None, None, None, None]
        o6 = ofo[:, :, None, None, None, None]
        wt = ((q * c6 + o6 + 128) & 255) - 128
        wt = tl.reshape(wt, (BN, KK)).to(tl.int8)

        a = tl.load(
            A + offs_m[:, None] * K + (c0 * KK + tl.arange(0, KK))[None, :],
            mask=mask_m[:, None],
            other=0,
        )
        acc = tl.dot(a, tl.trans(wt), acc)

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
    M, K = A.shape
    N = qweight.shape[0]

    if _ERR[0] or N % 64 != 0 or K % 128 != 0:
        _fallback(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y)
        return Y

    try:
        qw32 = qweight.view(torch.int32)

        if M <= 16:
            BM, BN, nw = 16, 32, 4
        elif M <= 32:
            BM, BN, nw = 32, 32, 4
        elif M <= 64:
            BM, BN, nw = 64, 64, 8
        else:
            BM, BN, nw = 128, 64, 8

        grid = (triton.cdiv(M, BM), N // BN)

        _kern[grid](
            A, qw32, s2_zeros, s2_scales, s1_scales, ascales, Y,
            M, N, K,
            BM=BM, BN=BN, NC=2,
            num_warps=nw,
            num_stages=3,
        )
    except Exception:
        _ERR[0] = True
        _fallback(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y)

    return Y
