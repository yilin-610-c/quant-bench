"""Paired workload pilot. No model, GPU, new benchmark policy or candidate scoring."""
from common import (np, torch, fixtures, gemm_cases, swiglu, swiglu_cases, policy, reference,
                    output_bounds, check, save)

M, I, K = 32, 14336, 143
seeds = [1207] + list(range(21001, 21008))
case = next(c for c in swiglu_cases if c.axes == dict(M=M, I=I))
down = next(c for c in gemm_cases if c.axes["M"] == M and c.projection == "down_proj"
            and c.purpose == "performance")
packed, weights = fixtures.real(down)
swi_ref, gemm_ref = reference("swiglu"), reference("gemm")
swi_policy, gemm_policy = policy("swiglu"), policy("gemm")


def inputs(seed):
    # Preserve both R4 generators. New paired conditions fix each row's two multisets.
    for mode in ("gaussian", "outlier-rich"):
        (x,), expected = fixtures.make(swiglu, case.model_copy(update={"distribution": mode}), seed)
        yield mode, x, expected
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((M, 2 * I))
    for row in base:
        idx = rng.choice(I, K, replace=False)
        row[idx] *= 32
        row[I + idx] *= 32
    joint = base.astype(np.float16)
    # Same amplified indices for both halves. Move only the up half by one column.
    shifted = joint.copy()
    shifted[:, I:] = np.roll(joint[:, I:], 1, axis=1)
    assert np.array_equal(np.sort(joint[:, I:]), np.sort(shifted[:, I:]))
    yield "shifted", torch.from_numpy(shifted), None
    yield "aligned", torch.from_numpy(joint), None


def oracle(x):
    gate, up = np.split(x.numpy(), 2, axis=1)
    g = gate.astype(np.float32)
    with np.errstate(over="ignore"):
        h = (g / (1 + np.exp(-g))).astype(np.float16)
    mid = (h * up).astype(np.float32)
    peak = abs(mid).max(axis=1)
    scale = (peak / 127).astype(np.float16)
    assert np.all(np.isfinite(scale) & (scale > 0))
    codes = np.rint(mid * (127 / peak[:, None])).clip(-128, 127).astype(np.int8)
    # A single deliberate change. Read back the rounded FP16 scale to form codes.
    probe = np.rint(mid / scale[:, None].astype(np.float32)).clip(-128, 127).astype(np.int8)
    return tuple(map(torch.from_numpy, (codes, scale, probe)))


def consume(q, s, wd):
    # R4's independent decoded-weight dot product, now with producer outputs.
    return ((q.double() @ wd.T).float() * (packed[-1].float() * s[:, None].float())).half()


def trial(seed, mode, x, expected, first, wd):
    q, s, probe = oracle(x)
    if expected is not None:
        assert torch.equal(expected[0], q) and torch.equal(expected[1], s)
    bounds = output_bounds(x)
    ref_q, ref_s = swi_ref(x)
    for name, a, b in (("codes", ref_q, q), ("scales", ref_s, s)):
        assert check(a, b, swi_policy, bounds[name])["passed"]
    direct = check(probe, q, swi_policy, bounds["codes"])
    y, changed = consume(q, s, wd), consume(probe, s, wd)
    assert y.isfinite().all() and changed.isfinite().all()
    if first:
        assert torch.equal(gemm_ref(q, *packed, s), y)
    # Deliberately compare the two paths to measure propagation. A correct consumer
    # must be evaluated against the oracle for its own input in a scored run.
    downstream = check(changed, y, gemm_policy)
    return dict(seed=seed, mode=mode, zero_pct=100 * (q == 0).double().mean().item(),
                median_scale=float(s.double().quantile(.5)), n_codes=q.numel(),
                ambiguous=direct["ambiguous"], probe_changed=direct["different"],
                probe_outside=direct["outside"], probe_rejected=int(not direct["passed"]),
                n_down=y.numel(), down_changed=downstream["different"],
                down_max_abs=downstream["max_abs"], down_rejected=int(not downstream["passed"]),
                consumer_ref_crosscheck=int(first))


if __name__ == "__main__":
    wd = weights.double()
    rows = [trial(seed, *args, first=seed == seeds[0], wd=wd) for seed in seeds for args in inputs(seed)]
    save("paired", rows)
    for mode in dict.fromkeys(r["mode"] for r in rows):
        part = [r for r in rows if r["mode"] == mode]
        print(mode, {k: round(float(np.mean([r[k] for r in part])), 5) for k in part[0]
                     if k not in ("mode", "seed")})
