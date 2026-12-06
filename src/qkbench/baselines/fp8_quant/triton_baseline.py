"""FP8 v0.1 correctness baseline: one program per row and 128-element group.

E4M3FN bytes are rounded explicitly with integer guard/remainder bits. There is
no float8 cast (and hence no implicit saturation policy), CPU arithmetic on
tensor values, prepared tensor state, or output cache.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _encode(magnitude, sign):
    bits = magnitude.to(tl.uint32, bitcast=True)
    # Normal E4M3 values retain three fraction bits: discard 20 FP32 bits.
    # Adding half-minus-one plus the retained LSB implements ties-to-even,
    # including a carry into the next exponent. Bias adjustment: (127-7)*8.
    normal = ((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - 960

    # Subnormal E4M3 values use a fixed 2^-9 step. For FP32 exponent E,
    # q / 2^-9 = significand / 2^(141-E). Only E=117..120 can round nonzero.
    # Clamp the shift because both tl.where arms are evaluated, even at q=0.
    exponent = (bits >> 23).to(tl.int32)
    shift = tl.minimum(tl.maximum(141 - exponent, 21), 24)
    significand = (bits & 0x7fffff) | 0x800000
    subnormal = (significand + (1 << (shift - 1)) - 1
                 + ((significand >> shift) & 1)) >> shift
    subnormal = tl.where(bits < 0x3a800000, 0, subnormal)  # |q| < 2^-10
    code = tl.where(bits < 0x3c800000, subnormal, normal)  # |q| < 2^-6
    return (code | sign).to(tl.uint8)


@triton.jit
def _quantize(X, Codes, Scales, K: tl.constexpr, G: tl.constexpr):
    row, group = tl.program_id(0), tl.program_id(1)
    col = group * 128 + tl.arange(0, 128)
    raw = tl.load(X + row * K + col, mask=col < K, other=0)
    # Preserve the input sign separately, including -0 and underflow to zero.
    sign = ((raw.to(tl.uint16, bitcast=True) >> 8) & 128).to(tl.uint32)
    x = raw.to(tl.float32)
    clamp = tl.full((), 0x38d1b717, tl.uint32).to(tl.float32, bitcast=True)
    a = tl.maximum(tl.max(tl.abs(x), axis=0), clamp)
    bits = a.to(tl.uint32, bitcast=True)
    exponent = (bits >> 23).to(tl.int32) - 127
    # a = mantissa * 2^exponent, with 1 <= mantissa < 2.
    # 448*2^(exponent-8) = 1.75*2^exponent: exact threshold, no log/ceil.
    k = exponent - 8 + ((bits & 0x7fffff) > 0x600000).to(tl.int32)
    scale = ((k + 127).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    inverse = ((127 - k).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    q = x * inverse
    # Finite BF16 and the threshold rule give |q| <= 448, magnitude code <= 0x7e.
    # Any FP32 underflow is far below the E4M3 zero midpoint; sign stays intact.
    codes = _encode(tl.abs(q), sign)
    tl.store(Codes + row * K + col, codes, mask=col < K)
    tl.store(Scales + row * G + group, scale)


def prepare(weights, static_spec):
    return None


def run(ctx, inputs, out):
    x = inputs['X']
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    m, k = x.shape
    groups = triton.cdiv(k, 128)
    _quantize[(m, groups)](x, out['codes'], out['scales'], k, groups,
                           num_warps=4, enable_fp_fusion=False)


def release(ctx):
    pass
