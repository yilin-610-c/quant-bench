"""E2: prototype a quantization-boundary-aware error budget (output-only check).

|Y - Y*| <= s*sW_n * sum_{k in T_m} |r_nk|  +  rho*|Y*|  +  c*ulp(Y*)
T_m = positions whose exact quotient x/s lies within delta_k of a rounding boundary
(half-integer). The integer core D is still required to be exact (no accumulation term).
tie_strict=True removes *exact* ties from T_m so ties-to-even stays enforced.
Uses only X, W and the spec scale -> needs no candidate internals.
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, "/home/lyl610/year4courses/fyp/kernel-agent-bench/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qkbench.tasks.c1c2 import reference as ref
from qkbench.harness.check import ulp_distance
import flip_study as fs

U = 2.0 ** -24


def ulp32(y):
    y = np.abs(y.astype(np.float32)).astype(np.float64)
    e = np.floor(np.log2(np.maximum(y, 2.0 ** -126)))
    return 2.0 ** (e - 23)


def budget(w, x, kappa=8, rho=4 * U, c=2, tie_strict=False):
    x64 = x.astype(np.float64)
    _, s = ref.quantize(x)
    s64 = s.astype(np.float64)[:, None]
    u = x64 / s64
    frac = np.abs(u) - np.floor(np.abs(u))
    delta = kappa * U * (np.abs(u) + 1)
    amb = np.abs(frac - 0.5) <= delta
    if tie_strict:
        j = np.rint(2 * x64 / s64)
        exact_tie = (np.mod(j, 2) == 1) & (j * s64 == 2 * x64)
        amb &= ~exact_tie
    amb &= (x64 != 0)
    r = np.abs(ref.reconstruct(w)).astype(np.float64)
    code_term = (amb.astype(np.float64) @ r.T) * s64 * w.sW.astype(np.float64)[None, :]
    y_star = ref.c2(w, x)
    return code_term + rho * np.abs(y_star.astype(np.float64)) + c * ulp32(y_star), y_star, int(amb.sum())


def check(y, y_star, bound):
    err = np.abs(y.astype(np.float64) - y_star.astype(np.float64))
    return bool(np.all(err <= bound)), float(np.max(err / bound))


TIERS = {
    "2ULP": None,
    "A_tieagnostic": dict(tie_strict=False),
    "A_tiestrict": dict(tie_strict=True),
    "A_fp16scale": dict(tie_strict=False, rho=2.0 ** -11),
}


def evaluate(w, x, y, ystar_cache={}):
    out = {}
    for t, kw in TIERS.items():
        if kw is None:
            y_star = ref.c2(w, x)
            out[t] = bool(np.all(ulp_distance(y, y_star) <= 2))
        else:
            b, y_star, _ = budget(w, x, **kw)
            out[t] = check(y, y_star, b)[0]
    return out


def calibration_inputs():
    root = "/home/lyl610/year4courses/fyp/kernel-agent-bench/experiments/c2_policy_calibration/runs/cpu_v1"
    for split in ["dev", "validation"]:
        for f in sorted(glob.glob(f"{root}/{split}/*.npz")):
            d = np.load(f)
            w = ref.Weight(d["w_qW"], d["w_b"], d["w_z"], d["w_sW"])
            cands = {k[3:]: d[k] for k in d.files if k.startswith("Y__")}
            yield f"{split}/{os.path.basename(f)[:-4]}", w, d["X"], cands


def main():
    tiers = list(TIERS)
    tally = {}
    fails = {}
    n_inputs = {"dev": 0, "validation": 0}
    for name, w, x, cands in calibration_inputs():
        if "historical" in name:
            continue
        n_inputs[name.split("/")[0]] += 1
        for cand, y in cands.items():
            res = evaluate(w, x, y)
            for t in tiers:
                key = (cand, t)
                tally[key] = tally.get(key, 0) + res[t]
                if not res[t]:
                    fails.setdefault(key, []).append(name.split("/")[1])
    print(f"Calibration inputs (historical excluded): {n_inputs}; cells = #inputs passed out of {sum(n_inputs.values())}")
    cands = ["exact", "fp64", "fp32_epilogue", "fp32_split2", "reciprocal_scale", "reciprocal_quotient",
             "round_away", "wrong_group", "missing_zero", "swapped_nibbles"]
    print(f"{'candidate':22s}" + "".join(f"{t:>15s}" for t in tiers))
    for c in cands:
        print(f"{c:22s}" + "".join(f"{tally[(c, t)]:>15d}" for t in tiers))
    print("\nFailing inputs under A_tieagnostic / A_tiestrict:")
    for c in cands:
        print(f"  {c:20s} agn={sorted(set(fails.get((c,'A_tieagnostic'),[])))}  strict={sorted(set(fails.get((c,'A_tiestrict'),[])))}")

    # realistic inputs: production-style arithmetic and mutants
    print("\nRealistic inputs (M=64,N=256,K=4096), pass under each tier:")
    for kind in ["gaussian", "laplace", "outlier"]:
        rng = np.random.default_rng(7)
        w, x = fs.make_weight(rng, 256, 4096), fs.make_x(rng, 64, 4096, kind)
        r = ref.reconstruct(w)
        _, _, namb = budget(w, x)
        rows = {}
        for v in ["recip_quotient", "inv127_codes", "fp16_scale", "qserve_like"]:
            a, s = fs.quant(x, v)
            rows[v] = ref.exact_epilogue(ref.safe_integer_dot(a, r), s, w.sW)
        a0, s0 = ref.quantize(x)
        d0 = ref.safe_integer_dot(a0, r)
        rows["fp32_epilogue"] = (d0.astype(np.float32) * s0[:, None]) * w.sW[None, :]
        # semantic mutants via the calibration implementation
        sys.path.insert(0, "/home/lyl610/year4courses/fyp/kernel-agent-bench/experiments/c2_policy_calibration")
        import candidates as cal
        for m in ["round_away", "wrong_group", "missing_zero", "swapped_nibbles"]:
            rows[m] = cal.calculate(m, w, x)[0]
        print(f"  [{kind}] ambiguous positions={namb}/{x.size}")
        for v, y in rows.items():
            res = evaluate(w, x, y)
            print(f"    {v:16s} " + "  ".join(f"{t}={'P' if res[t] else 'F'}" for t in tiers))


if __name__ == "__main__":
    main()
