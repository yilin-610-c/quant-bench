"""Independent formula decode table and integer midpoint comparisons."""
import numpy as np
from .spec import CLAMP, GROUP, validate

_codes = np.arange(127)
_exp, _frac = _codes >> 3, _codes & 7
TABLE = np.where(_exp == 0, _frac*2.**-9, (8+_frac)*np.exp2(_exp-10))
_MID_BITS = ((TABLE[:-1]+TABLE[1:])/2).view(np.uint64)


def encode(values):
    # Positive IEEE bits are ordered integers. Exact dyadic midpoints avoid
    # floating distance subtraction; the low code bit decides ties.
    bits = np.asarray(values, np.float64).view(np.uint64)
    magnitude = bits & np.uint64(0x7fffffffffffffff)
    low = np.searchsorted(_MID_BITS, magnitude)
    tie = magnitude == _MID_BITS[np.minimum(low, 125)]
    return ((low + (tie & ((low & 1) != 0))).astype(np.uint8)
            | ((bits >> 56) & 128).astype(np.uint8))


def quantize(x):
    validate(x)
    codes = np.empty(x.shape, np.uint8)
    scales = np.empty((x.shape[0], (x.shape[1]+GROUP-1)//GROUP), np.float32)
    for g, start in enumerate(range(0, x.shape[1], GROUP)):
        block = x[:, start:start+GROUP].astype(np.float64)
        a = np.maximum(np.max(np.abs(block), axis=1), float(CLAMP))
        k = np.maximum(np.frexp(a)[1]-9, -22)
        k += np.ldexp(np.full(a.shape, 448.), k) < a
        s = np.ldexp(np.ones(a.shape), k)
        # BF16 / power of two is exact in binary64 throughout the legal domain;
        # contract §9 proves FP32 underflow cannot change the final FP8 code.
        codes[:, start:start+GROUP] = encode(block/s[:, None])
        scales[:, g] = s
    return dict(codes=codes, scales=scales)
