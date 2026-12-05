"""Fixed development/validation families; no official hidden fixtures changed."""
from dataclasses import dataclass
import numpy as np
from qkbench.tasks.c1c2.fixtures import random_pair, weight_from_codes, group_witness, zero_witness, a8_witness
from qkbench.tasks.c1c2.numerics import load_case
from qkbench.tasks.c1c2.spec import ROOT, Weight


@dataclass
class Case:
    name: str
    family: str
    w: Weight
    x: np.ndarray
    seed: int | None = None
    witness: bool = False
    observed: np.ndarray | None = None


def semantic_cases(split):
    held = split == "validation"
    # Convert existing C1 witnesses to C2 with a weight-zero amax anchor.
    for kind, f in (("group", group_witness()), ("zero", zero_witness())):
        w, x = f.weight, f.calls[0]["A"].astype(np.float16)
        x[0, 2] = 127  # r[2]=0, fixes sA=1 without changing intended dot.
        if held:
            w.b[:] *= 2
            x[:, :2] *= 2
        yield kind, w, x
    q = np.full((1, 128), 8, np.uint8)
    q[0, :2] = [9, 11] if not held else [12, 9]
    w = weight_from_codes(q, [[1]], [[8]], [1])
    x = np.zeros((1, 128), np.float16)
    x[0, :3] = [1, 2, 127] if not held else [-2, 1, 127]
    yield "nibble", w, x
    f = a8_witness(tie=True)
    if held:
        f.calls[0]["X"][0, 1] = -.5
    yield "rounding", f.weight, f.calls[0]["X"]


def cancellation(split, near_zero):
    held = split == "validation"
    k, count = (8192, 2221) if held else (4096, 1111)
    q = np.full((1, k), 15, np.uint8)
    b, z = np.full((1, k // 128), 17, np.uint8), np.full((1, k // 128), 8, np.uint8)
    x = np.zeros((1, k), np.float16)
    x[0, :count] = 127
    x[0, k // 2:k // 2 + count - (not near_zero)] = -127
    if near_zero:
        b[0, -1], q[0, -128:], x[0, -1] = 1, 9, 1
    return weight_from_codes(q, b, z, [1]), x


def build_cases(split):
    held = split == "validation"
    seeds = (2101, 2102) if held else (1101, 1102)
    for shape, seed in zip(((2, 3, 256), (3, 4, 512)), seeds):
        f = random_pair(shape, seed)[1]
        yield Case(f"random_{seed}", "random", f.weight, f.calls[0]["X"], seed)
    for kind, w, x in semantic_cases(split):
        for tiny in (False, True):
            # Same mathematical fault, different observable output amplitude.
            wc = Weight(*(a.copy() for a in w.arrays().values()))
            if tiny:
                wc.sW *= np.float32(2.0 ** (-32 if held else -30))
            yield Case(f"{kind}_{'tiny' if tiny else 'unit'}", "tiny_witness" if tiny else "unit_witness",
                       wc, x.copy(), witness=not tiny)
    rng = np.random.default_rng(seeds[0])
    k = 512 if held else 256
    maxima = np.array([1.0029296875, 1.013671875] * 2, np.float32)
    maxima *= 2.0 ** (2 if held else 0)
    signs = np.array([1, 1, -1, -1], np.float32)
    x = np.repeat((signs * maxima / 2)[:, None], k, axis=1).astype(np.float16)
    x[np.arange(4), rng.integers(0, k, 4)] = signs * maxima
    w = weight_from_codes(rng.integers(9, 16, (2, k), dtype=np.uint8),
                          rng.integers(1, 9, (2, k // 128), dtype=np.uint8),
                          np.full((2, k // 128), 8, np.uint8), [0.75, 1.25])
    yield Case("dense_boundary", "dense_boundary", w, x, seeds[0])
    for near_zero in (False, True):
        w, x = cancellation(split, near_zero)
        yield Case("cancellation_" + ("near_zero" if near_zero else "residual"), "cancellation", w, x)
    x = np.zeros((2, 128), np.float16)
    x[0, 0] = np.float16(2.0 ** (-23 if held else -24))
    w = weight_from_codes(np.full((1, 128), 9), [[1]], [[8]], [2.0 ** -120])
    yield Case("subnormal_zero", "subnormal_zero", w, x)
    if not held:
        _, w, x, _, observed = load_case(ROOT / "tests/fixtures/h100_c2_row2.json")
        yield Case("historical_h100_row2", "historical", w, x, observed=observed)
