import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _swiglu_quant_kernel(
    X,
    Codes,
    Scales,
    I: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, B)
    mask = i < I

    g = tl.load(X + row * (2 * I) + i, mask, other=0).to(tl.float32)
    up = tl.load(X + row * (2 * I) + I + i, mask, other=0).to(tl.float32)

    silu = (g / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    middle = (silu * up).to(tl.float16).to(tl.float32)
    peak = tl.max(tl.where(mask, tl.abs(middle), 0.0), axis=0)

    scale = (peak / 127.0).to(tl.float16)
    tl.store(Scales + row, scale)

    inv_scale = 127.0 / peak
    g2 = tl.load(X + row * (2 * I) + i, mask, other=0).to(tl.float32)
    up2 = tl.load(X + row * (2 * I) + I + i, mask, other=0).to(tl.float32)
    silu2 = (g2 / (1.0 + tl.exp(-g2))).to(tl.float16).to(tl.float32)
    middle2 = (silu2 * up2).to(tl.float16).to(tl.float32)

    rounded = libdevice.rint(middle2 * inv_scale)
    codes = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
    tl.store(Codes + row * I + i, codes, mask)


def run(X, codes, scales):
    m, two_i = X.shape
    i = two_i // 2
    block = triton.next_power_of_2(i)
    warps = 4 if block <= 4096 else 8
    _swiglu_quant_kernel[(m,)](
        X, codes, scales, i, block,
        num_warps=warps,
    )
    return codes, scales
