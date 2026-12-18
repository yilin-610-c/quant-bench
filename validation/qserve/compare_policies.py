"""Replay saved R1 inputs on CPU. No fitting on the R1 hold split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numerical import FAMILIES, SPLITS, fixture, epilogue, interval_fail
from qkbench.bench.catalog import CATALOG
from qkbench.bench.checker import Policy, check

SCOPE = {"nibbles", "row_major", "group_roll", "zero_sign", "early_half_gain", "int16_acc", "short_write"}


def compare_split(root, split, p):
    ref = {}
    exec(json.loads((CATALOG / "qserve_gemm/definition.json").read_text())["reference"], ref)
    original = json.loads((root / split / "scores.json").read_text())
    rows = []
    for i in range(len(FAMILIES)):
        saved = torch.load(root / split / f"{i}.pt", weights_only=True)
        a, b, o, sc, c, t = saved["args"]
        y = saved["gold"]
        _, q, z, s, aa, cc, tt = fixture(i, SPLITS[split])
        assert all(torch.equal(x, v) for x, v in [(a, aa), (c, cc), (t, tt)])
        w = ((q - z) * s).reshape(b.shape[0], a.shape[1])
        d = a.long() @ w.T
        real = d.double() * (c.double() * t[:, None].double())
        assert torch.equal(epilogue(d, c, t), y) and torch.equal(ref["run"](*saved["args"]), y)

        def decoded(packed=b, offset=o, scale=sc):
            return ref["run"](a, packed, offset, scale, c, t)

        early = (d.float() * (c[None, :] * t[:, None]).float()).half()
        miss = y.clone()
        miss[:, -1] = float("nan")
        cases = {
            "int32_tiled": epilogue(
                sum(x.int() @ v.int().T for x, v in zip(a.split(128, 1), w.split(128, 1))), c, t
            ),
            "float64_single_round": torch.from_numpy(real.numpy().astype(np.float16)),
            "float32_reassociate": ((d.float() * c.float()) * t[:, None].float()).half(),
            "float32_token_first": ((d.float() * t[:, None].float()) * c.float()).half(),
            "nibbles": decoded((b << 4) | ((b >> 4) & 15)),
            "group_roll": decoded(offset=o.roll(1, 0), scale=sc.roll(1, 0)),
            "zero_sign": decoded(offset=-o),
            "early_half_gain": early,
            "int16_acc": epilogue(d.short(), c, t),
            "short_write": miss,
            "row_major": epilogue(
                a.long()
                @ (((torch.stack((b & 15, (b >> 4) & 15), -1).reshape(q.shape) - z) * s).reshape(w.shape).T),
                c,
                t,
            ),
        }
        for name, x in cases.items():
            valid = name not in SCOPE
            prior = original[i]["valid" if valid else "mutants"][name]
            assert prior["different"] == int((x != y).sum())
            metrics = check(x, y, p)
            four = not bool(interval_fail(x, real).any())
            assert four == (prior["interval_fail"] == 0)
            rows.append(
                dict(
                    sample=i,
                    implementation=name,
                    valid=valid,
                    metrics=metrics,
                    exact=prior["different"] == 0,
                    ulp=prior["nonfinite"] == 0 and prior["max_ulp"] <= 1,
                    four_u=four,
                    sol=metrics["passed"],
                )
            )
    return rows


def summarize(rows, bounds):
    for r in rows:
        v = r["metrics"]
        r["aggregate"] = (
            "cosine" in v
            and v["cosine"] >= bounds["min_cosine"]
            and v["relative_l1"] <= bounds["max_relative_l1"]
            and v["rmse"] <= bounds["max_rmse"]
        )
    summary = {}
    for method in ("exact", "ulp", "four_u", "sol", "aggregate"):
        wrong = [r for r in rows if not r["valid"]]
        summary[method] = dict(
            false_rejections=sum(not r[method] for r in rows if r["valid"]),
            correct_trials=sum(r["valid"] for r in rows),
            detected={
                name: sum(not r[method] for r in wrong if r["implementation"] == name)
                for name in sorted(SCOPE)
            },
            changed_trials=sum(not r["exact"] for r in wrong),
        )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("r1", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    policy = Policy.model_validate_json((CATALOG / "qserve_gemm/policy.json").read_text())
    rows = {s: compare_split(args.r1, s, policy) for s in ("dev", "cal")}
    valid = [r["metrics"] for split in rows.values() for r in split if r["valid"]]
    bounds = dict(
        min_cosine=min(v["cosine"] for v in valid),
        max_rmse=max(v["rmse"] for v in valid),
        max_relative_l1=max(v["relative_l1"] for v in valid),
    )
    rows["hold"] = compare_split(args.r1, "hold", policy)
    summary = {s: summarize(r, bounds) for s, r in rows.items()}
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "summary.json").write_text(
        json.dumps(dict(sol=policy.model_dump(), aggregate=bounds, splits=summary), indent=2)
    )
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2))
