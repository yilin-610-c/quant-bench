"""Small, reproducible exploratory fixtures; no official workload selection."""
from dataclasses import dataclass
import numpy as np
from .spec import Weight, validate_inputs
from . import reference

SHAPES = [(1, 1, 128), (1, 1, 256), (2, 3, 256), (3, 5, 512), (16, 8, 512)]
SEEDS = [0, 1, 2]


@dataclass
class Fixture:
    name: str
    task: str
    weight: Weight
    calls: list[dict]
    seed: int | None = None
    pair_id: str | None = None
    hardcoded: list[np.ndarray] | None = None


def weight_from_codes(q, b, z, sW):
    q = np.asarray(q, dtype=np.uint8)
    return Weight(np.ascontiguousarray(q[:, 0::2] | (q[:, 1::2] << 4)),
                  np.array(b, dtype=np.uint8, copy=True),
                  np.array(z, dtype=np.uint8, copy=True),
                  np.array(sW, dtype=np.float32, copy=True))


def random_pair(shape, seed):
    m, n, k = shape
    rng = np.random.Generator(np.random.PCG64(seed))
    b = rng.integers(1, 18, (n, k // 128), dtype=np.uint8)
    z = rng.integers(0, 16, b.shape, dtype=np.uint8)
    q = np.empty((n, k), dtype=np.uint8)
    for row in range(n):
        for h in range(k // 128):
            scale, zero = int(b[row, h]), int(z[row, h])
            lo = max(0, zero - 128 // scale)
            hi = min(15, zero + 127 // scale)
            q[row, h * 128:(h + 1) * 128] = rng.integers(lo, hi + 1, 128, dtype=np.uint8)
    w = weight_from_codes(q, b, z, rng.uniform(0.05, 1.5, n).astype(np.float32))
    x = rng.normal(0, 2, (m, k)).astype(np.float16)
    if m > 1:
        x[-1] = 0
    a, scale = reference.quantize(x)
    key = f"random-m{m}-n{n}-k{k}-seed{seed}"
    return (Fixture(key + "-C1", "C1", w, [{"A": a, "sA": scale}], seed, key),
            Fixture(key + "-C2", "C2", w, [{"X": x}], seed, key))


def group_witness(sequence=False):
    q = np.empty((1, 256), dtype=np.uint8)
    q[0, :128], q[0, 128:] = 1, 3
    q[0, 0], q[0, 128] = 2, 4
    w = weight_from_codes(q, [[1, 2]], [[1, 3]], [1])
    a = np.zeros((1, 256), np.int8)
    a[0, 0] = a[0, 128] = 1
    calls = [{"A": a, "sA": np.ones(1, np.float32)}]
    expected = [np.array([[3]], np.float32)]
    if sequence:
        calls.append({"A": a * np.int8(2), "sA": np.ones(1, np.float32)})
        expected.append(np.array([[6]], np.float32))
    return Fixture("stale-sequence" if sequence else "wrong-group-witness", "C1", w, calls,
                   hardcoded=expected)


def zero_witness():
    q = np.full((1, 128), 5, np.uint8)
    q[0, 0] = 7
    w = weight_from_codes(q, [[3]], [[5]], [2])
    a = np.zeros((1, 128), np.int8)
    a[0, 0] = 2
    return Fixture("missing-zero-witness", "C1", w,
                   [{"A": a, "sA": np.array([0.5], np.float32)}],
                   hardcoded=[np.array([[12]], np.float32)])


def a8_witness(tie=False):
    q = np.full((1, 128), 8, np.uint8)
    q[0, 1] = 9
    w = weight_from_codes(q, [[1]], [[8]], [1])
    x = np.zeros((1, 128), np.float16)
    x[0, 0], x[0, 1] = 127, 0.5 if tie else 0.75
    return Fixture("rounding-tie-witness" if tie else "bypass-a8-witness", "C2", w, [{"X": x}],
                   hardcoded=[np.array([[0 if tie else 1]], np.float32)])


def a8_tie_stress(split, seed):
    """Many signed FP16 half-maxima straddle A8's FP32 63.5 rounding boundary."""
    rng = np.random.default_rng([seed, int(split == 'hidden')])
    m, n, k = 64, 64, 4096
    # Both are exactly representable in FP16. RN32(max/127) followed by
    # RN32((max/2)/sA) lands just below 63.5 or exactly on it, respectively.
    # Power-of-two scaling preserves those boundary positions.
    maxima = np.resize(np.array([1.0029296875, 1.013671875], np.float32), m)
    maxima *= np.exp2(rng.integers(-3, 4, m)).astype(np.float32)
    signs = np.resize(np.array([1, 1, -1, -1], np.float32), m)
    order = rng.permutation(m)
    maxima, signs = maxima[order], signs[order]
    x = np.repeat((signs*maxima/2)[:, None], k, axis=1).astype(np.float16)
    x[np.arange(m), rng.integers(0, k, m)] = (signs*maxima).astype(np.float16)
    # Positive reconstructed weights prevent cancellation of the repeated
    # one-code quantization error; seeded b/q/scales keep dev/hidden distinct.
    w = weight_from_codes(rng.integers(9, 16, (n, k), dtype=np.uint8),
                          rng.integers(1, 17, (n, k//128), dtype=np.uint8),
                          np.full((n, k//128), 8, np.uint8),
                          rng.uniform(.5, 1.5, n).astype(np.float32))
    return Fixture(f'a8-tie-stress-{split}', 'C2', w, [{'X': x}], seed=seed)


def boundary_witness(b=128, z=1, q0=0, expected=-128):
    q = np.full((1, 128), z, np.uint8)
    q[0, 0] = q0
    w = weight_from_codes(q, [[b]], [[z]], [1])
    a = np.zeros((1, 128), np.int8)
    a[0, 0] = 1
    return Fixture(f"reconstruction-b{b}-z{z}-q{q0}", "C1", w,
                   [{"A": a, "sA": np.ones(1, np.float32)}],
                   hardcoded=[np.array([[expected]], np.float32)])


def insensitive_control(task="C1", sequence=False):
    w = weight_from_codes(np.zeros((1, 256), np.uint8), [[1, 1]], [[0, 0]], [1])
    inputs = ({"A": np.zeros((1, 256), np.int8), "sA": np.ones(1, np.float32)}
              if task == "C1" else {"X": np.zeros((1, 256), np.float16)})
    calls = [inputs]
    if sequence:
        calls.append({k: v.copy() for k, v in inputs.items()})
    return Fixture(f"insensitive-{task}-{'sequence' if sequence else 'single'}", task, w, calls,
                   hardcoded=[np.zeros((1, 1), np.float32) for _ in calls])


def diagnostic_fixtures():
    random = [f for shape in SHAPES for seed in SEEDS for f in random_pair(shape, seed)]
    witnesses = [group_witness(), zero_witness(), a8_witness(), a8_witness(True),
                 boundary_witness(), boundary_witness(16, 8, 15, 112), insensitive_control("C2")]
    return random + witnesses


def fault_fixtures():
    return [
        ("wrong_group", group_witness(), False),
        ("missing_zero", zero_witness(), False),
        ("swapped_nibbles", zero_witness(), False),
        ("bypass_a8", a8_witness(), False),
        ("stale_activation", group_witness(True), False),
        ("mutate_input", zero_witness(), False),
        *[(name, insensitive_control("C2" if name == "bypass_a8" else "C1",
                                      name == "stale_activation"), True)
          for name in ("wrong_group", "missing_zero", "swapped_nibbles", "bypass_a8", "stale_activation")],
    ]


def validate_fixture(fixture):
    for inputs in fixture.calls:
        validate_inputs(fixture.task, fixture.weight, inputs)


def save_fixture(path, f, expected):
    data = {"w_" + k: v for k, v in f.weight.arrays().items()}
    for i, inputs in enumerate(f.calls):
        data.update({f"call_{i}_{name}": value for name, value in inputs.items()})
        if expected is not None:
            data[f"expected_{i}"] = expected[i]
    np.savez(path, **data)


def load_fixture(path, metadata):
    with np.load(path, allow_pickle=False) as data:
        w = Weight(*(data["w_" + name].copy() for name in ("qW", "b", "z", "sW")))
        calls, expected = [], []
        names = ("A", "sA") if metadata["task"] == "C1" else ("X",)
        for i in range(metadata["calls"]):
            calls.append({name: data[f"call_{i}_{name}"].copy() for name in names})
            expected.append(data[f"expected_{i}"].copy())
    return Fixture(metadata["name"], metadata["task"], w, calls, metadata.get("seed"),
                   metadata.get("pair_id")), expected
