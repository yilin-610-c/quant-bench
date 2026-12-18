import torch
import triton as tr
import triton.language as tl


@tr.jit
def _gemm(
    A, Q, Z, S, S1, AS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    mi = pid_m * BM + tl.arange(0, BM)
    ni = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.full((BM, BN), 0, tl.int32)

    for block in range(tl.cdiv(K, BK)):
        ki = block * BK + rk

        # Logical output channel -> packed-weight and metadata coordinates.
        b = ni // 32
        rem = ni % 32
        u = rem // 16
        v = (rem % 16) // 8
        w = rem % 8

        c = ki // 32
        krem = ki % 32
        x = krem // 16
        y = (krem % 16) // 4
        t = krem % 4

        # qweight is laid out as [b,c,w,y,x,v,t].
        qoff = ((((((b[None, :] * (K // 32) + c[:, None]) * 8
                    + w[None, :]) * 4 + y[:, None]) * 2
                  + x[:, None]) * 2 + v[None, :]) * 4 + t[:, None])
        packed = tl.load(
            Q + qoff,
            mask=(ki[:, None] < K) & (ni[None, :] < N),
            other=0,
        ).to(tl.int32) & 255
        code = tl.where(u[None, :] == 0, packed & 15, (packed >> 4) & 15)

        group = ki // 128
        phys = (b * 32 + w * 4 + u * 2 + v)
        moff = group[:, None] * N + phys[None, :]

        scale = tl.load(
            S + moff,
            mask=(ki[:, None] < K) & (ni[None, :] < N),
            other=0,
        ).to(tl.int32) & 255
        offset = tl.load(
            Z + moff,
            mask=(ki[:, None] < K) & (ni[None, :] < N),
            other=0,
        ).to(tl.int32)

        raw = code * scale + offset
        weight = (((raw + 128) & 255) - 128).to(tl.int8)

        a = tl.load(
            A + mi[:, None] * K + ki[None, :],
            mask=(mi[:, None] < M) & (ki[None, :] < K),
            other=0,
        )
        acc += tl.dot(a, weight, out_dtype=tl.int32)

    ascale = tl.load(AS + mi, mask=mi < M, other=0).to(tl.float32)
    s1 = tl.load(S1 + ni, mask=ni < N, other=0).to(tl.float32)
    gain = ascale[:, None] * s1[None, :]
    result = acc.to(tl.float32) * gain
    tl.store(Y + mi[:, None] * N + ni[None, :], result, mask=(mi[:, None] < M) & (ni[None, :] < N))


def run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y):
    M, K = A.shape
    N = qweight.shape[0]
    BM = 16 if M < 32 else 32
    BN, BK = 64, 64

    _gemm[(tr.cdiv(N, BN), tr.cdiv(M, BM))](
        A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y,
        M, N, K, BM, BN, BK,
        num_warps=4,
    )
    return Y
