"""Canonical data and explicit experimental policy (S1--S5, unchanged)."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[3]
CONTRACT = ROOT / "contracts/c1_c2_semantic_contract_v0.1.md"
GROUP = 128
POLICY = json.loads((ROOT / "configs/exploratory_policy.json").read_text())
MEASUREMENT_PROFILE = json.loads((ROOT / "configs/measurement_profile.json").read_text())


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_json(value):
    return digest_bytes(json.dumps(value, sort_keys=True, allow_nan=False).encode())


@dataclass
class Weight:
    qW: np.ndarray
    b: np.ndarray
    z: np.ndarray
    sW: np.ndarray

    @property
    def n(self):
        return self.qW.shape[0]

    @property
    def k(self):
        return self.qW.shape[1] * 2

    def arrays(self):
        return {name: getattr(self, name) for name in ("qW", "b", "z", "sW")}


class InvalidInput(ValueError):
    pass


class UnsupportedBackend(RuntimeError):
    """A legal task input may exceed a particular candidate backend's support."""


def _array(value, dtype, shape, name):
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(dtype):
        raise InvalidInput(f"{name}: expected {np.dtype(dtype)} NumPy array")
    if value.shape != shape or not value.flags.c_contiguous:
        raise InvalidInput(f"{name}: expected contiguous shape {shape}, got {value.shape}")
    if value.ctypes.data % value.dtype.alignment:
        raise InvalidInput(f"{name}: insufficient natural alignment")


def _positive_scale(a, name):
    if not np.all(np.isfinite(a)) or not np.all(a > 0):
        raise InvalidInput(f"{name}: scales must be finite and positive")


def validate_weight(w):
    if not isinstance(w.qW, np.ndarray) or w.qW.ndim != 2:
        raise InvalidInput("qW: expected rank 2")
    n, k = w.n, w.k
    if n <= 0 or k <= 0 or k % GROUP:
        raise InvalidInput("N,K positive; K must be divisible by 128")
    _array(w.qW, np.uint8, (n, k // 2), "qW")
    _array(w.b, np.uint8, (n, k // GROUP), "b")
    _array(w.z, np.uint8, (n, k // GROUP), "z")
    _array(w.sW, np.float32, (n,), "sW")
    if np.any(w.b == 0) or np.any(w.z > 15):
        raise InvalidInput("b in [1,255], z in [0,15]")
    _positive_scale(w.sW, "sW")
    # Validation uses widened integers, never signed-byte wrapping.
    even = w.qW.astype(np.int32) & 15
    odd = w.qW.astype(np.int32) >> 4
    for parity, q in enumerate((even, odd)):
        groups = (2 * np.arange(k // 2) + parity) // GROUP
        r = w.b[:, groups].astype(np.int32) * (q - w.z[:, groups].astype(np.int32))
        if np.any(r < -128) or np.any(r > 127):
            raise InvalidInput("actual reconstructed weight outside signed INT8")
    arrays = list(w.arrays().values())
    if any(np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[i + 1:]):
        raise InvalidInput("canonical weight inputs overlap")


def validate_inputs(task, w, inputs):
    validate_weight(w)
    required = {"A", "sA"} if task == "C1" else {"X"} if task == "C2" else None
    if required is None or set(inputs) != required:
        raise InvalidInput("unknown task or incorrect input names")
    a = inputs["A" if task == "C1" else "X"]
    if not isinstance(a, np.ndarray) or a.ndim != 2 or a.shape[0] <= 0:
        raise InvalidInput("activation must have positive M and rank 2")
    m = a.shape[0]
    _array(a, np.int8 if task == "C1" else np.float16, (m, w.k), "activation")
    if task == "C1":
        if np.any(a == -128):
            raise InvalidInput("A code -128 excluded")
        _array(inputs["sA"], np.float32, (m,), "sA")
        _positive_scale(inputs["sA"], "sA")
    elif not np.all(np.isfinite(a)):
        raise InvalidInput("X must be finite")
    arrays = list(w.arrays().values()) + list(inputs.values())
    if any(np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[i + 1:]):
        raise InvalidInput("external inputs overlap")


def metric(value=None, unit="ms", status="not_measured", reason="not requested", method=None, evidence=None):
    return {"status": status, "value": value, "unit": unit, "reason": reason,
            "method": method, "evidence": evidence}


def measured(value, unit, method, evidence=None):
    return metric(value, unit, "measured", None, method, evidence)


def buffer_hash(a):
    return digest_bytes(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
