"""Explain a real KV4 write disagreement with an independent rounding calculation."""

from pathlib import Path
import argparse
import json

import numpy as np

from qkbench.bench.catalog import CATALOG, read_task
from qkbench.bench.kv4 import compare
from qkbench.bench.kv4_oracle import encode, fields, rotate
from qkbench.bench.suite import select_suite


def replay(args, gold):
    # Input and recorded implementation stay untouched. Re-evaluate both conversion paths.
    import torch

    x, ids, lengths, pages = [a.numpy() for a in args]
    cache = pages.view(np.uint8).copy()
    differences = []
    for i, n in enumerate(lengths):
        k = x[i, 4096:5120].reshape(8, 128)
        angle = n * np.power(500000.0, -np.arange(64) / 64)
        a, b = np.split(k.astype(np.float64), 2, -1)
        rotated = np.concatenate(
            (a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)), -1
        )
        direct = rotate(k, n)
        indirect = rotated.astype(np.float32).astype(np.float16)
        assert np.array_equal(direct, rotated.astype(np.float16))
        for head, ch in zip(*np.where(direct != indirect)):
            import mpmath as mp

            with mp.workdps(60):
                theta = int(n) * mp.power(500000, -mp.mpf(int(ch % 64)) / 64)
                ka, kb = [mp.mpf(float(k[head, ch % 64 + j])) for j in (0, 64)]
                exact = (
                    ka * mp.cos(theta) - kb * mp.sin(theta)
                    if ch < 64
                    else ka * mp.sin(theta) + kb * mp.cos(theta)
                )
                u, v = float(direct[head, ch]), float(indirect[head, ch])
                assert abs(exact - u) < abs(exact - v)
                differences.append(
                    dict(
                        row=i,
                        position=int(n),
                        head=int(head),
                        channel=int(ch),
                        accurate=str(exact),
                        via_fp32=float(np.float32(rotated[head, ch])),
                        direct_fp16=u,
                        via_fp32_fp16=v,
                    )
                )
        for g, vec in enumerate((indirect, x[i, 5120:].reshape(8, 128))):
            for dst, val in zip(fields(cache[ids[i, g, n // 64]]), encode(vec), strict=True):
                dst[:, n % 64] = val
    ids_changed = np.argwhere(cache != gold.pages)
    writes = [
        dict(page=int(p), offset=int(t), direct=int(gold.pages[p, t]), via_fp32=int(cache[p, t]))
        for p, t in ids_changed
    ]
    report = compare(
        args, gold, torch.tensor(gold.y, dtype=torch.float16), torch.from_numpy(cache.view(np.int8))
    )
    return dict(rounding=differences, bytes=writes, codes=report["codes"], readback=report["readback"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--confirm", action="store_true", help="replay archived S2 under the original H100 worker"
    )
    opts = parser.parse_args()
    d, templates = read_task(CATALOG / "qserve_kv4")
    cases, suite = select_suite(opts.root / "data", d.name, "holdout", templates)
    path = opts.root / "kv4-replay/private/records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row, case in zip(rows, cases, strict=True):
        if not hasattr(case, "records") or row["checks"][0].get("cache_equal"):
            continue
        assert row["suite"] == suite and row["workload"]["histories"] == case.histories
        args, gold = case.make(None)
        result = replay(args, gold)
        if opts.confirm:
            from qkbench.bench.catalog import digest
            from qkbench.bench.solution import Solution, Runner
            from safetensors.torch import load_file, save_file

            sol = Solution.model_validate_json((opts.root / "solutions/kv4-s2.json").read_text())
            key = digest(sol.model_dump(mode="json"))
            assert key == row["solution_digest"]
            with Runner(sol, "cuda") as runner:
                env = runner.rpc("build", spec=sol.spec.model_dump(mode="json"), key=key, stateful=True)
                save_file(dict(zip(d.inputs, args)), str(runner.directory / "inputs.safetensors"))
                runner.rpc("stage", inputs=list(d.inputs), outputs=[(list(gold.y.shape), "float16")])
                runner.rpc("verify_decode")
                result.update(observed=[], gpu=env["gpu"], torch=env["torch"], cuda=env["cuda"])
                for idx in range(2):
                    actual = (
                        load_file(str(runner.directory / f"state{idx}.safetensors"))["Cache"]
                        .numpy()
                        .view(np.uint8)
                    )
                    changed = [
                        dict(
                            page=int(p),
                            offset=int(t),
                            direct=int(gold.pages[p, t]),
                            via_fp32=int(actual[p, t]),
                        )
                        for p, t in np.argwhere(actual != gold.pages)
                    ]
                    result["observed"].append(changed)
                    assert changed == result["bytes"]
        check = row["checks"][0]
        result.update(
            observed_codes=check["codes"],
            observed_readback=check["readback"],
            source=row["solution_digest"],
            histories=case.histories,
        )
        print(json.dumps(result, indent=2))
