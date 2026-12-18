"""Materialize public and private fixtures on CPU. Only the inputs reach the worker."""

import hashlib
import json

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .weights import synthetic_weights
from .catalog import CATALOG, KV4, SWIGLU

FIELDS = ("qweight", "s2_zeros", "s2_scales", "s1_scales")
DISTRIBUTIONS = {
    "kv4-pages": {"type": "pre-RoPE FP16 projections, synthetic history, permuted pages"},
    "fixed-channel": {"type": "normal; shared amplified channels across rows", "fraction": 0.002, "multiplier": 32},
    "integer": {"type": "uniform codes", "min": -127, "max": 127},
    "gaussian": {"type": "normal", "mean": 0, "std": 1},
    "heavy-tailed": {"type": "student-t", "df": 3},
    "outlier-rich": {"type": "normal mixture", "outlier_probability": 0.01, "outlier_multiplier": 32},
}


def tensor_hash(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def prepare_checkpoint(layer_path, destination):
    """Verify the R1 slice before emitting portable runtime weights, without any oracle."""
    manifest = json.loads((CATALOG / "qserve_gemm/checkpoint.json").read_text())
    state = torch.load(layer_path, map_location="cpu", weights_only=True)
    for entry in manifest:
        v = state[entry["key"]]
        if list(v.shape) != entry["shape"] or tensor_hash(v) != entry["sha256"]:
            raise ValueError(f"checkpoint mismatch: {entry['key']}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, parts in {
        "o_proj": ["self_attn.o_proj"],
        "qkv_proj": [f"self_attn.{s}_proj" for s in "qkv"],
        "down_proj": ["mlp.down_proj"],
    }.items():
        tensors = {
            f: torch.cat([state[f"model.layers.0.{p}.{f}"] for p in parts], dim=int(f.startswith("s2_")))
            for f in FIELDS
        }
        save_file(tensors, str(destination / f"{name}.safetensors"))


def floats(rng, shape, distribution):
    if distribution == "heavy-tailed":
        x = rng.standard_t(3, shape)
    else:
        x = rng.standard_normal(shape)
        if distribution == "fixed-channel":
            columns = rng.choice(shape[1], max(1, round(shape[1] * .002)), replace=False)
            x[:, columns] *= 32
        if distribution == "outlier-rich":
            x *= np.where(rng.random(shape) < 0.01, 32, 1)
    return torch.from_numpy(x.astype(np.float16))


def a8(x):
    x = x.float()
    peak = x.abs().amax(-1)
    if not torch.isfinite(peak).all() or (peak == 0).any():
        raise ValueError("nonfinite or all-zero floating activation")
    return (x * torch.div(torch.full_like(peak, 127.0), peak)[:, None]).round().clamp(-128, 127).to(
        torch.int8
    ), (peak / 127.0).half()


def decode(qweight, offsets, scales):
    """Independent scalar index formula, vectorized one output tile at a time."""
    n, cols = qweight.shape
    k = cols * 2
    p = qweight.numpy().view(np.uint8).ravel()
    w = np.empty((n, k), np.int8)
    col = np.arange(k)
    for start in range(0, n, 64):
        row = np.arange(start, start + 64)[:, None]
        high, quarter, lane = row % 32 // 16, row % 16 // 8, row % 8
        addr = (
            (row // 32 * (k // 32) + col // 32) * 512
            + 64 * lane
            + 16 * (col % 16 // 4)
            + 8 * (col % 32 // 16)
            + 4 * quarter
            + col % 4
        )
        codes = ((p[addr] >> (4 * high)) & 15).astype(np.int16).reshape(64, -1, 128)
        index = (row // 32 * 32 + lane * 4 + high * 2 + quarter).ravel()
        scale = scales.numpy().view(np.uint8)[:, index].T.astype(np.int32)
        offset = offsets.numpy().view(np.uint8)[:, index].T.astype(np.int32)
        lo, hi = codes.min(-1), codes.max(-1)
        exists = np.zeros(scale.shape, bool)
        for z in range(16):
            exists |= ((-z * scale % 256) == offset) & ((lo - z) * scale >= -128) & ((hi - z) * scale <= 127)
        if not exists.all() or (scale == 0).any() or (hi * scale > 255).any():
            raise ValueError("invalid G128 metadata/code combination")
        w[start : start + 64] = (
            ((codes * scale[:, :, None] + offset[:, :, None]) % 256)
            .astype(np.uint8)
            .view(np.int8)
            .reshape(64, k)
        )
    return torch.from_numpy(w)


class Fixtures:
    def __init__(self, blob_root):
        self.root = blob_root
        self.weights = {}

    def real(self, case):
        if case.projection not in self.weights:
            path = self.root / f"{case.projection}.safetensors"
            tensors = load_file(str(path))
            expected = json.loads((CATALOG / "qserve_gemm/runtime_hashes.json").read_text())[case.projection]
            if {k: tensor_hash(v) for k, v in tensors.items()} != expected:
                raise ValueError("runtime tensor digest mismatch")
            # Safetensors guarantees packed file storage, not a 16-byte aligned
            # start for each CPU mmap view. Normalize at load, before timing.
            packed = [v.clone() if v.data_ptr() % 16 else v for v in (tensors[k] for k in FIELDS)]
            self.weights[case.projection] = packed, decode(*packed[:3])
        return self.weights[case.projection]

    def make(self, definition, case, seed):
        if definition.name == KV4:
            from .kv4 import fixture
            return fixture(case, seed)
        rng = np.random.default_rng(seed)
        m = case.axes["M"]
        if definition.name == SWIGLU:
            x = floats(rng, (m, 2 * case.axes["I"]), case.distribution)
            return self.swiglu(x)
        n, k = case.axes["N"], case.axes["K"]
        if case.projection:
            for name in FIELDS:
                spec = case.inputs[name]
                if spec.path != f"{case.projection}.safetensors" or spec.tensor_key != name:
                    raise ValueError("invalid checkpoint descriptor")
            packed, w = self.real(case)
        elif case.weight_profile:
            packed = synthetic_weights(rng, n, k, case.weight_profile)
            w = decode(*packed[:3])
        else:
            scale = torch.from_numpy(rng.integers(1, 9, (k // 128, n), dtype=np.int8))
            z = torch.from_numpy(rng.integers(0, 16, scale.shape, dtype=np.int8))
            q = torch.from_numpy(rng.integers(-128, 128, (n, k // 2), dtype=np.int8))
            packed = [q, -z * scale, scale, torch.from_numpy(rng.uniform(0.001, 0.01, n).astype(np.float16))]
            w = decode(*packed[:3])
        if w.shape != (n, k):
            raise ValueError("model projection disagrees with workload")
        if case.distribution == "integer":
            a = torch.from_numpy(rng.integers(-127, 128, (m, k), dtype=np.int8))
            t = torch.from_numpy(rng.uniform(0.001, 0.01, m).astype(np.float16))
        else:
            a, t = a8(floats(rng, (m, k), case.distribution))
        return self.gemm(a, t, packed, w)

    @staticmethod
    def swiglu(x):
        gate, up = np.split(x.numpy(), 2, axis=1)
        g = gate.astype(np.float32)
        with np.errstate(over="ignore"):
            middle = ((g / (1 + np.exp(-g))).astype(np.float16) * up).astype(np.float32)
        peak = np.max(abs(middle), axis=1)
        scales = (peak / 127).astype(np.float16)
        if not x.isfinite().all() or not np.isfinite(peak).all() or not np.isfinite(scales).all() or (scales == 0).any():
            raise ValueError("outside activation domain")
        codes = np.rint(middle * (127 / peak[:, None])).clip(-128, 127).astype(np.int8)
        return [x], [torch.from_numpy(codes), torch.from_numpy(scales)]

    @staticmethod
    def gemm(a, t, packed, w):
        # binary64 is exact for every partial integer sum in the admitted K range.
        dot = torch.cat([a.double() @ part.double().T for part in w.split(256)], dim=1)
        y = (dot.float() * (packed[-1].float() * t[:, None].float())).half()
        if not y.isfinite().all() or not (packed[-1] >= 0).all():
            raise ValueError("outside finite GEMM output / nonnegative scales domain")
        return [a, *packed, t], [y]


def validate(values, shapes, specs, device):
    if len(values) != len(specs):
        raise ValueError("incorrect tensor count")
    for x, (name, spec) in zip(values, specs.items(), strict=True):
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != shapes[name]
            or x.dtype != getattr(torch, spec.dtype.value)
        ):
            raise ValueError(f"wrong shape/dtype: {name}")
        if x.device != torch.device(device) or not x.is_contiguous() or x.data_ptr() % 16:
            raise ValueError(f"wrong device/layout/alignment: {name}")
