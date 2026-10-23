"""Readable NumPy math reference, with exact integer/dyadic epilogue."""
import numpy as np
from .spec import GROUP, InvalidInput, Weight, validate_inputs


def unpack(w):
    q = np.empty((w.n, w.k), dtype=np.int64)
    q[:, 0::2] = w.qW & 15
    q[:, 1::2] = w.qW >> 4
    return q


def reconstruct(w):
    q = unpack(w)
    g = np.arange(w.k) // GROUP
    return w.b[:, g].astype(np.int64) * (q - w.z[:, g].astype(np.int64))


def quantize(x):
    x32 = x.astype(np.float32)
    amax = np.max(np.abs(x32), axis=1)
    scale = np.divide(amax, np.float32(127), dtype=np.float32)
    scale[amax == 0] = np.float32(1)
    quotient = np.divide(x32, scale[:, None], dtype=np.float32)
    codes = np.clip(np.rint(quotient), -127, 127).astype(np.int8)
    return codes, scale


def safe_integer_dot(a, r):
    """Exact dot, including fallback when the INT64 bound is insufficient."""
    aa = max(abs(int(a.min())), abs(int(a.max())))
    rr = max(abs(int(r.min())), abs(int(r.max())))
    bound = a.shape[1] * aa * rr
    if bound <= np.iinfo(np.int64).max:
        return a.astype(np.int64) @ r.astype(np.int64).T
    return a.astype(object) @ r.astype(object).T


def _scale_parts(value):
    bits = int(np.asarray(value, dtype=np.float32).view(np.uint32))
    exponent = (bits >> 23) & 255
    fraction = bits & 0x7fffff
    return (fraction, -149) if exponent == 0 else (fraction | (1 << 23), exponent - 150)


def _round_shift(n, shift):
    if shift <= 0:
        return n << -shift
    integer, remainder = divmod(n, 1 << shift)
    half = 1 << (shift - 1)
    return integer + int(remainder > half or (remainder == half and integer & 1))


def round_dyadic_bits(integer, exponent):
    """RN32 of integer * 2**exponent, without an intermediate FP64 round."""
    if integer == 0:
        return 0
    sign = 0x80000000 if integer < 0 else 0
    integer = abs(integer)
    top_exponent = integer.bit_length() - 1 + exponent
    if top_exponent < -126:
        return sign | _round_shift(integer, -exponent - 149)
    shift = integer.bit_length() - 24
    significand = _round_shift(integer, shift)
    if significand == 1 << 24:
        significand >>= 1
        shift += 1
    biased = exponent + shift + 150
    if biased >= 255:
        return sign | 0x7f800000
    return sign | (biased << 23) | (significand - (1 << 23))


def _within_f32_domain(n, exponent):
    n = abs(n)
    max_significand = (1 << 24) - 1
    if exponent >= 104:
        return (n << (exponent - 104)) <= max_significand
    return n <= (max_significand << (104 - exponent))


def exact_epilogue(dot, sA, sW):
    bits = np.empty(dot.shape, dtype=np.uint32)
    row_parts = [_scale_parts(x) for x in sA]
    col_parts = [_scale_parts(x) for x in sW]
    for m in range(dot.shape[0]):
        for n in range(dot.shape[1]):
            am, ae = row_parts[m]
            wm, we = col_parts[n]
            integer = int(dot[m, n]) * am * wm
            exponent = ae + we
            if not _within_f32_domain(integer, exponent):
                raise InvalidInput("exact output T exceeds F32_MAX")
            bits[m, n] = round_dyadic_bits(integer, exponent)
    return bits.view(np.float32)


def c1(w, a, sA):
    validate_inputs("C1", w, {"A": a, "sA": sA})
    return exact_epilogue(safe_integer_dot(a, reconstruct(w)), sA, w.sW)


def c2(w, x):
    validate_inputs("C2", w, {"X": x})
    a, scale = quantize(x)
    return c1(w, a, scale)


def evaluate(task, w, inputs):
    return c1(w, inputs["A"], inputs["sA"]) if task == "C1" else c2(w, inputs["X"])
