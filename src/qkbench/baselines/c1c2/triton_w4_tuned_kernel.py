"""Exact A8 quantizer and group-aligned split-K W4 consumer."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def quantize(X, A, S, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row*K + col, col < K, other=0).to(tl.float32)
    maximum = tl.max(tl.abs(x), 0)
    scale = tl.where(maximum == 0, 1., tl.div_rn(maximum, 127.))
    a = libdevice.nearbyint(tl.div_rn(x, scale))
    tl.store(A + row*K + col, tl.minimum(127., tl.maximum(-127., a)).to(tl.int8), col < K)
    tl.store(S + row, scale)


@triton.jit
def dot(Q, B, Z, A, P, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
    rows = tl.program_id(0)*BM + tl.arange(0, BM)
    cols = tl.program_id(1)*BN + tl.arange(0, BN)
    split = tl.program_id(2)
    group_count: tl.constexpr = triton.cdiv(K//128, SPLIT)
    acc = tl.full((BM, BN), 0, tl.int32)
    for i in range(group_count):
        g = split*group_count + i
        ks = g*128 + tl.arange(0, 128)
        a = tl.load(A + rows[:, None]*K + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0)
        packed = tl.load(Q + cols[:, None]*(K//2) + ks[None, :]//2,
                         (cols[:, None] < N) & (ks[None, :] < K), other=0).to(tl.int32)
        q = (packed >> ((ks[None, :] % 2)*4)) & 15
        b = tl.load(B + cols*(K//128) + g, (cols < N) & (g < K//128), other=0).to(tl.int32)
        z = tl.load(Z + cols*(K//128) + g, (cols < N) & (g < K//128), other=0).to(tl.int32)
        r = (b[:, None]*(q-z[:, None])).to(tl.int8)
        acc = tl.dot(a, tl.trans(r), acc, out_dtype=tl.int32)
    tl.store(P + split*M*N + rows[:, None]*N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def finish(P, SA, SW, Y, M: tl.constexpr, N: tl.constexpr, SPLIT: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0)*B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.int32)
    for split in range(SPLIT):
        acc += tl.load(P + split*M*N + index, index < M*N, other=0)
    sa = tl.load(SA + index//N, index < M*N, other=1).to(tl.float64)
    sw = tl.load(SW + index%N, index < M*N, other=1).to(tl.float64)
    y = (acc.to(tl.float64)*sa)*sw
    tl.store(Y + index, y.to(tl.float32), index < M*N)


def tuner(m, k):
    # Small, bounded search. Group masks permit non-power-of-two group counts.
    splits = (1, 4, 8) if m <= 16 and k >= 512 else (1,)
    configs = [triton.Config({'BM': 16 if m <= 16 else 32, 'BN': bn, 'SPLIT': split},
                            num_warps=warps, num_stages=4)
               for split in splits for bn, warps in ((16, 2), (32, 4))]
    return triton.autotune(configs=configs, key=['M', 'N', 'K'])(dot)


@triton.jit
def gemv(Q, B, Z, SW, X, A, SA, Y, N: tl.constexpr, K: tl.constexpr,
         C2: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    """One row: reuse its quantization within each CTA, avoid padded tensor-core rows."""
    # Consume both nibbles of each byte together: halve the reduction width and
    # apply each group's multiplier once per pair, reducing live integer values.
    pairs = tl.arange(0, BK//2)
    cols = tl.program_id(0)*BN + tl.arange(0, BN)
    if C2:
        x0 = tl.load(X + 2*pairs, 2*pairs < K, other=0).to(tl.float32)
        x1 = tl.load(X + 2*pairs+1, 2*pairs+1 < K, other=0).to(tl.float32)
        maximum = tl.maximum(tl.max(tl.abs(x0), 0), tl.max(tl.abs(x1), 0))
        sa = tl.where(maximum == 0, 1., tl.div_rn(maximum, 127.))
        a0 = tl.minimum(127., tl.maximum(-127., libdevice.nearbyint(tl.div_rn(x0, sa)))).to(tl.int32)
        a1 = tl.minimum(127., tl.maximum(-127., libdevice.nearbyint(tl.div_rn(x1, sa)))).to(tl.int32)
    else:
        a0 = tl.load(A + 2*pairs, 2*pairs < K, other=0).to(tl.int32)
        a1 = tl.load(A + 2*pairs+1, 2*pairs+1 < K, other=0).to(tl.int32)
        sa = tl.load(SA)
    valid = (cols[:, None] < N) & (pairs[None, :] < K//2)
    packed = tl.load(Q + cols[:, None]*(K//2) + pairs[None, :], valid, other=0).to(tl.int32)
    offsets = cols[:, None]*(K//128) + pairs[None, :]//64
    b = tl.load(B + offsets, valid, other=0).to(tl.int32)
    z = tl.load(Z + offsets, valid, other=0).to(tl.int32)
    products = b*(((packed & 15)-z)*a0[None, :] + ((packed >> 4)-z)*a1[None, :])
    acc = tl.sum(products, 1)
    sw = tl.load(SW + cols, cols < N, other=1).to(tl.float64)
    y = (acc.to(tl.float64)*sa.to(tl.float64))*sw
    tl.store(Y + cols, y.to(tl.float32), cols < N)


def gemv_tuner():
    configs = [triton.Config({'BN': bn}, num_warps=warps)
               for bn in (1, 2, 4, 8) for warps in (4, 8)]
    return triton.autotune(configs=configs, key=['N', 'K', 'C2'])(gemv)
