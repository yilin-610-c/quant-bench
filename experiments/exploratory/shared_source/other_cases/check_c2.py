"""Audit real C2 submissions. Reads archive files as data, never imports or runs them."""
import argparse
import os
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

RUN = "20261104T165244-fa5ed157"
COMMIT = "f06316e6e6a5caf395c2677f60c03a495bfe890e"
ROOT = Path(os.environ.get("QBENCH_C2_ARCHIVE", "artifacts/pilot_v2"))
SOURCE = {2: "39043f9ad331", 3: "b4bed3995a49", 4: "5bea28d98da3"}


def archive(root):
    folder = root / "run3-diagnostics" / RUN
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["commit"] == COMMIT and summary["valid_for_analysis"] and not summary["dirty"]
    assert summary["formal"] and summary["task"] == "c2" and summary["config"]["model"] == "deepseek-flash"
    rounds = [json.loads(line) for line in (folder / "trajectory.jsonl").read_bytes().splitlines()]
    assert len(rounds) == summary["rounds"] == 8
    assert len({item["code"] for item in rounds}) == 8
    print("DeepSeek C2", RUN, COMMIT, "rounds=8 distinct_sources=8")
    for i, prefix in SOURCE.items():
        entry = rounds[i - 1]
        raw = (folder / f"round-{i}.py").read_bytes()
        assert entry["round"] == i and raw.decode() == entry["code"]
        assert sha256(raw).hexdigest().startswith(prefix)
        key = Path(entry["evaluation"]["result_path"]).parent.name
        result = json.loads((root / "h100" / RUN / "evaluations" / key / "result.json").read_bytes())
        env = result["environment"]
        assert env["commit"] == COMMIT and env["versions"]["torch"] == "2.8.0"
        assert result["split"] == "dev" and not result["audit_flags"] and not result["requires_manual_review"]
        assert len(result["cases"]) == 25 and all(t["passed"] for t in result["cases"])
        assert result["failure_source"] == ("candidate" if i in (2, 3) else None)
        print(f"round={i} sha256={prefix} evaluation={key} dev=25/25")
        for w in result["workloads"]:
            v = w["verification"]
            assert v["seed"] == 0 and v["calls"] == len(w["checks"]) == 66
            assert v["shape"][1:] == [4096, 4096] and v["fast_max_ulps"] == 4
            failed = {j: c for j, c in enumerate(w["checks"]) if not c["passed"]}
            assert all(c["failure_category"] == "numerical_mismatch" for c in failed.values())
            assert all(c.get("exact_check", {}).get("passed", c["passed"]) == c["passed"]
                       for c in w["checks"])
            print(f"  M={v['shape'][0]} passes={66-len(failed)}/66 errors={len(failed)}")
            if i == 2 and v["shape"][0] == 64:
                for j in (8, 9):
                    check = w["checks"][j]
                    assert j not in v["exact_indices"] and "exact_check" not in check
                    print(f"    call={j} bad_outputs={check['error_locations']['count']}")
            if i in (2, 3):
                yield v["shape"][0], failed


def weights():
    # Reproduce f06316e fixtures.random_pair in logical order. No packed-code dependency.
    rng = np.random.Generator(np.random.PCG64(0))
    b = rng.integers(1, 18, (4096, 32), dtype=np.uint8)
    z = rng.integers(0, 16, b.shape, dtype=np.uint8)
    r = np.empty((4096, 32, 128), dtype=np.int8)
    for (n, g), v in np.ndenumerate(b):
        scale, zero = int(v), int(z[n, g])
        lo, hi = max(0, zero - 128 // scale), min(15, zero + 127 // scale)
        q = rng.integers(lo, hi + 1, 128, dtype=np.uint8)
        r[n, g] = (q.astype(np.int16) - zero) * scale
    return r.reshape(4096, 4096).astype(np.float64), rng.uniform(.05, 1.5, 4096).astype(np.float32)


def ordered(x):
    bits = x.view(np.uint32).astype(np.int64)
    return np.where(bits >> 31, -(bits & 0x7fffffff), bits)


def diagnose(m, weight, sw):
    # Match build_answers seed+1. Test the documented PyTorch v2.8 scalar division path.
    rng = np.random.default_rng(1)
    predictions = {}
    code_count = 0
    for i in range(66):
        x = rng.normal(0, 2, (m, 4096)).astype(np.float16).astype(np.float32)
        peak = np.abs(x).max(axis=1)
        assert np.all(peak > 0)
        s = peak / np.float32(127)
        p = peak * np.float32(1/127)
        a = np.rint(x / s[:, None])
        b = np.rint(x / p[:, None])
        delta = np.argwhere(a != b)
        if not len(delta):
            continue
        if not code_count:
            r, k = delta[0]
            print(f"  first (0-based) call={i} row={r} k={k} x={float(x[r,k])} peak={float(peak[r])}")
            for name, value in [("division", s[r]), ("scalar_path", p[r])]:
                u = x[r,k] / value
                print(f"  {name} scale=0x{value.view(np.uint32):08x} u={float(u)} A8={int(np.rint(u))}")
        code_count += len(delta)
        rows = np.unique(delta[:, 0])
        # Recompute the affected rows only. Integer dot products are exact in binary64.
        def output(codes, scales):
            d = codes[rows].astype(np.float64) @ weight.T
            return (d * scales[rows, None].astype(np.float64) * sw).astype(np.float32)
        y, pred = output(a, s), output(b, p)
        distance = np.abs(ordered(y) - ordered(pred))
        bad = distance > 4
        predictions[i] = (rows[bad.any(axis=1)].tolist(), int(bad.sum()),
                          float(np.abs(y.astype(np.float64)-pred).max()), int(distance.max()))
    print(f"  M={m} calls_with_code_changes={len(predictions)} changed_A8_codes={code_count}")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    observations = list(archive(parser.parse_args().root))
    assert [m for m, _ in observations] == [1, 64, 1, 64]
    weight, sw = weights()
    for m in (1, 64):
        predicted = diagnose(m, weight, sw)
        for _, failures in (t for t in observations if t[0] == m):
            observed = {i: (c["error_locations"]["rows"], c["error_locations"]["count"],
                            c["max_absolute_error"], c["max_ulps"]) for i, c in failures.items()}
            assert predicted == observed, "The numerical explanation does not match the archived summaries."
        print("  both submissions match all 66 verdicts and failure summaries",
              "call_rows=", sum(len(t[0]) for t in predicted.values()),
              "bad_outputs=", sum(t[1] for t in predicted.values()))


if __name__ == "__main__":
    main()
