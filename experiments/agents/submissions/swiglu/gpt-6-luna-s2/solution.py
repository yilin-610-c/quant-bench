import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _compute_middle(
    X,
    Middle,
    PartialMax,
    I: tl.constexpr,
    NTILES: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    i = tile * TILE + tl.arange(0, TILE)
    mask = i < I

    g = tl.load(X + row * (2 * I) + i, mask, other=0).to(tl.float32)
    up = tl.load(X + row * (2 * I) + I + i, mask, other=0).to(tl.float32)

    silu = (g / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    middle = (silu * up).to(tl.float16).to(tl.float32)

    tl.store(Middle + row * I + i, middle, mask)
    peak = tl.max(tl.where(mask, tl.abs(middle), 0.0), axis=0)
    tl.store(PartialMax + row * NTILES + tile, peak)


@triton.jit
def _quantize_tiles(
    Middle,
    PartialMax,
    Codes,
    Scales,
    I: tl.constexpr,
    NTILES: tl.constexpr,
    TILE: tl.constexpr,
    BP: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)

    p = tl.arange(0, BP)
    peaks = tl.load(
        PartialMax + row * NTILES + p,
        p < NTILES,
        other=0.0,
    )
    peak = tl.max(peaks, axis=0)

    if tile == 0:
        tl.store(Scales + row, (peak / 127.0).to(tl.float16))

    i = tile * TILE + tl.arange(0, TILE)
    mask = i < I
    middle = tl.load(Middle + row * I + i, mask, other=0).to(tl.float32)
    inv_scale = 127.0 / peak
    rounded = libdevice.rint(middle * inv_scale)
    codes = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
    tl.store(Codes + row * I + i, codes, mask)


def run(X, codes, scales):
    m, two_i = X.shape
    i = two_i // 2

    tile = 1024
    ntiles = triton.cdiv(i, tile)
    middle = torch.empty((m, i), device=X.device, dtype=torch.float16)
    partial_max = torch.empty((m, ntiles), device=X.device, dtype=torch.float32)

    _compute_middle[(m, ntiles)](
        X, middle, partial_max, i, ntiles, tile,
        num_warps=4,
    )
    _quantize_tiles[(m, ntiles)](
        middle, partial_max, codes, scales, i, ntiles, tile,
        triton.next_power_of_2(ntiles),
        num_warps=4,
    )
    return codes, scales
