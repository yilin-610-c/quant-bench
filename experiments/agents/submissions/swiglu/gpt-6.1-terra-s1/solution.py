import torch
import triton as tr
import triton.language as tl


@tr.jit
def _middle(g, u):
    g = g.to(tl.float32)
    u = u.to(tl.float32)
    h = (g / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    return (h * u).to(tl.float16).to(tl.float32)


@tr.jit
def _quantize(v, peak):
    d = tl.div_rn(127.0, peak)
    z = v * d
    q = tl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;",
        constraints="=r,f",
        args=[z],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return tl.minimum(tl.maximum(q, -128), 127).to(tl.int8)


@tr.jit
def _one_row(X, C, S, I: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    base = row.to(tl.int64) * (2 * I)
    g = tl.load(X + base + col, col < I, other=0)
    u = tl.load(X + base + I + col, col < I, other=0)
    v = _middle(g, u)
    peak = tl.max(tl.abs(v), 0)
    tl.store(S + row, (peak * (1.0 / 127.0)).to(tl.float16))
    q = _quantize(v, peak)
    tl.store(C + row.to(tl.int64) * I + col, q, col < I)


@tr.jit
def _partials(X, P, I: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = part * B + tl.arange(0, B)
    base = row.to(tl.int64) * (2 * I)
    g = tl.load(X + base + col, col < I, other=0)
    u = tl.load(X + base + I + col, col < I, other=0)
    v = _middle(g, u)
    peak = tl.max(tl.abs(v), 0)
    tl.store(P + row.to(tl.int64) * N + part, peak)


@tr.jit
def _reduce_partials(P, R, S, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for start in range(0, tl.cdiv(N, B)):
        idx = start * B + offs
        p = tl.load(P + row.to(tl.int64) * N + idx, idx < N, other=0)
        acc = tl.maximum(acc, p)
    peak = tl.max(acc, 0)
    tl.store(R + row, peak)
    tl.store(S + row, (peak * (1.0 / 127.0)).to(tl.float16))


@tr.jit
def _finish(X, R, C, I: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = part * B + tl.arange(0, B)
    base = row.to(tl.int64) * (2 * I)
    g = tl.load(X + base + col, col < I, other=0)
    u = tl.load(X + base + I + col, col < I, other=0)
    v = _middle(g, u)
    peak = tl.load(R + row)
    q = _quantize(v, peak)
    tl.store(C + row.to(tl.int64) * I + col, q, col < I)


def run(X, codes, scales):
    m = X.shape[0]
    i = X.shape[1] // 2
    if i <= 16384:
        b = tr.next_power_of_2(i)
        warps = 4 if b <= 4096 else 8
        _one_row[(m,)](X, codes, scales, i, b, num_warps=warps)
    else:
        b = 4096
        n = tr.cdiv(i, b)
        partials = torch.empty((m, n), device=X.device, dtype=torch.float32)
        peaks = torch.empty((m,), device=X.device, dtype=torch.float32)
        _partials[(m, n)](X, partials, i, n, b, num_warps=4)
        rb = min(4096, tr.next_power_of_2(n))
        _reduce_partials[(m,)](partials, peaks, scales, n, rb, num_warps=4)
        _finish[(m, n)](X, peaks, codes, i, b, num_warps=4)
