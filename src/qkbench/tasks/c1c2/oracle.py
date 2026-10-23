"""Independent scalar oracle: no reference, decoder or quantizer imports.

Fractions and ordered FP32 bit patterns determine exact rounding. Python
integers implement the dot. NumPy is only used for external array storage.
"""
from fractions import Fraction
from functools import lru_cache
import struct
import numpy as np


@lru_cache(maxsize=100000)
def _positive_value(bits):
    value = struct.unpack("!f", struct.pack("!I", bits))[0]
    return Fraction.from_float(value)


def round_fraction_bits(value):
    if value == 0:
        return 0
    sign = 0x80000000 if value < 0 else 0
    value = abs(value)
    maximum = _positive_value(0x7f7fffff)
    if value > maximum:
        raise ValueError("scalar oracle: exact value exceeds finite FP32 domain")
    low, high = 0, 0x7f7fffff
    # Find the largest nonnegative FP32 value <= the exact rational.
    while low < high:
        mid = (low + high + 1) // 2
        if _positive_value(mid) <= value:
            low = mid
        else:
            high = mid - 1
    if _positive_value(low) == value or low == 0x7f7fffff:
        return sign | low
    upper = low + 1
    dl = value - _positive_value(low)
    du = _positive_value(upper) - value
    chosen = low if dl < du or (dl == du and low % 2 == 0) else upper
    return sign | chosen


def _rn(value):
    bits = round_fraction_bits(value)
    rounded = struct.unpack("!f", struct.pack("!I", bits))[0]
    return Fraction.from_float(rounded)


def _integer_nearest_even(value):
    lo = value.numerator // value.denominator
    remainder = value - lo
    return lo + int(remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and lo % 2))


def quantize_scalar(x):
    m, k = x.shape
    a = np.empty((m, k), dtype=np.int8)
    scale = np.empty(m, dtype=np.float32)
    for row in range(m):
        values = [Fraction.from_float(float(x[row, col])) for col in range(k)]
        maximum = max(abs(v) for v in values)
        s = _rn(maximum / 127) if maximum else Fraction(1)
        scale[row] = float(s)
        for col, value in enumerate(values):
            a[row, col] = max(-127, min(127, _integer_nearest_even(_rn(value / s))))
    return a, scale


def reconstruction_scalar(w):
    out = np.empty((w.n, w.k), dtype=np.int64)
    for n in range(w.n):
        for k in range(w.k):
            byte = int(w.qW[n, k // 2])
            code = (byte >> (4 if k % 2 else 0)) & 15
            h = k // 128
            out[n, k] = int(w.b[n, h]) * (code - int(w.z[n, h]))
    return out


def evaluate(task, w, inputs):
    if task == "C2":
        a, scale = quantize_scalar(inputs["X"])
    else:
        a, scale = inputs["A"], inputs["sA"]
    bits = np.empty((a.shape[0], w.n), dtype=np.uint32)
    for m in range(a.shape[0]):
        for n in range(w.n):
            dot = 0
            for k in range(w.k):
                byte = int(w.qW[n, k // 2])
                code = (byte >> (4 if k % 2 else 0)) & 15
                h = k // 128
                weight = int(w.b[n, h]) * (code - int(w.z[n, h]))
                dot += int(a[m, k]) * weight
            target = Fraction.from_float(float(scale[m])) * Fraction.from_float(float(w.sW[n])) * dot
            bits[m, n] = round_fraction_bits(target)
    return bits.view(np.float32)
