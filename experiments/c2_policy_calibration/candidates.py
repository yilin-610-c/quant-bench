"""CPU arithmetic models, not submission ABI implementations or GPU emulators."""
import numpy as np
from qkbench.tasks.c1c2 import reference as ref


CANDIDATES = {
    "exact": ("control", "Canonical quantizer, exact integer dot and dyadic epilogue"),
    "fp64": ("mapping_preserving", "Canonical quantizer; exact dot then FP64 left-associated scaling"),
    "fp32_epilogue": ("mapping_preserving", "Canonical quantizer; RN32(RN32(RN32(D)*sA)*sW)"),
    "fp32_split2": ("mapping_preserving", "Canonical quantizer; two exact integer partials cast to FP32, FP32 sum, FP64 scaling"),
    "reciprocal_scale": ("boundary_sensitive", "sA=RN32(amax*RN32(1/127)), then canonical FP32 quotient and RNE"),
    "reciprocal_quotient": ("boundary_sensitive", "Canonical sA; quotient=RN32(X*RN32(1/sA)), then RNE"),
    "round_away": ("semantic_fault", "Canonical quotient but integer ties away from zero"),
    "wrong_group": ("semantic_fault", "Use k//256 rather than k//128 for b and z"),
    "missing_zero": ("semantic_fault", "Reconstruct b*q instead of b*(q-z)"),
    "swapped_nibbles": ("semantic_fault", "Exchange low/even and high/odd nibble codes"),
}


def calculate(name, w, x):
    """Internals returned only for researcher diagnosis, never for acceptance."""
    a, scale = ref.quantize(x)
    r = ref.reconstruct(w)
    x32 = x.astype(np.float32)
    if name == "reciprocal_scale":
        maximum = np.abs(x32).max(axis=1)
        scale = maximum * np.float32(1 / 127)
        scale[maximum == 0] = 1
        a = np.clip(np.rint(x32 / scale[:, None]), -127, 127).astype(np.int8)
    elif name == "reciprocal_quotient":
        quotient = x32 * (np.float32(1) / scale[:, None])
        a = np.clip(np.rint(quotient), -127, 127).astype(np.int8)
    elif name == "round_away":
        quotient = x32 / scale[:, None]
        # FP64 addition avoids accidentally rounding a just-below-half FP32 up.
        a = np.clip(np.sign(quotient) * np.floor(np.abs(quotient.astype(np.float64)) + .5),
                    -127, 127).astype(np.int8)
    elif name in ("wrong_group", "missing_zero", "swapped_nibbles"):
        q = ref.unpack(w)
        g = np.arange(w.k) // (256 if name == "wrong_group" else 128)
        if name == "swapped_nibbles":
            q = q.reshape(w.n, -1, 2)[:, :, ::-1].reshape(w.n, w.k)
        zero = 0 if name == "missing_zero" else w.z[:, g].astype(np.int64)
        r = w.b[:, g].astype(np.int64) * (q - zero)
    dot = ref.safe_integer_dot(a, r)
    if name == "exact":
        y = ref.exact_epilogue(dot, scale, w.sW)
    elif name == "fp32_epilogue":
        y = (dot.astype(np.float32) * scale[:, None]) * w.sW[None, :]
    else:
        if name == "fp32_split2":
            half = w.k // 2
            left = ref.safe_integer_dot(a[:, :half], r[:, :half]).astype(np.float32)
            right = ref.safe_integer_dot(a[:, half:], r[:, half:]).astype(np.float32)
            dot = left + right
        y = ((dot.astype(np.float64) * scale.astype(np.float64)[:, None])
             * w.sW.astype(np.float64)[None, :]).astype(np.float32)
    return y, {"A": a, "sA": scale, "R": r}
