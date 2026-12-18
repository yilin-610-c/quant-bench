"""Check a submitted attention denominator against the one-token identity on H100."""

from pathlib import Path
import argparse
import json

import numpy as np
from safetensors.torch import load_file, save_file

from qkbench.bench.catalog import CATALOG, digest, read_task
from qkbench.bench.kv4 import fixture, compare
from qkbench.bench.solution import Runner, Solution
from qkbench.bench.suite import select_suite


def predict(x, denominator):
    # One current value per KV head. Four queries share that value.
    v = x.numpy()[:, 5120:].reshape(-1, 8, 128).astype(np.float64)
    return (v.repeat(4, axis=1) / (denominator + 1e-6)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("submission", type=Path)
    opts = ap.parse_args()
    d, templates = read_task(CATALOG / "qserve_kv4")
    cases, suite = select_suite(opts.root / "data", d.name, "dev", templates)
    case = next(c for c in cases if c.histories == [0])
    folder = opts.submission
    sol = Solution.model_validate_json((folder / "solution.json").read_text())
    key = digest(sol.model_dump(mode="json"))
    row = json.loads(next((folder / "records.jsonl").open()))
    assert row["solution_digest"] == key and row["suite"] == suite and row["effective_seed"] == case.seed
    checks = []
    with Runner(sol, "cuda") as runner:
        env = runner.rpc("build", spec=sol.spec.model_dump(mode="json"), key=key, stateful=True)
        for seed in range(case.seed, case.seed + 2):
            inputs, gold = fixture(case, seed)
            direct = predict(inputs[0], 1)
            repeated = predict(inputs[0], 32)
            assert np.array_equal(direct, gold.y.astype(np.float16))
            save_file(dict(zip(d.inputs, inputs)), str(runner.directory / "inputs.safetensors"))
            runner.rpc("stage", inputs=list(d.inputs), outputs=[(list(direct.shape), "float16")])
            runner.rpc("verify_decode")
            pair = []
            for j in range(2):
                y = load_file(str(runner.directory / f"result{j}.safetensors"))["0"]
                state = load_file(str(runner.directory / f"state{j}.safetensors"))["Cache"]
                status = compare(inputs, gold, y, state)
                pair.append(
                    dict(
                        elements=y.numel(),
                        direct=int((y.numpy() == direct).sum()),
                        repeated=int((y.numpy() == repeated).sum()),
                        state=bool(np.array_equal(state.numpy().view(np.uint8), gold.pages)),
                        readback_max=status["readback"]["max_abs"],
                        y_max=status["output"]["max_abs"],
                    )
                )
            checks.append(pair)
        report = dict(
            solution=key,
            commit=row["commit"],
            checks=checks,
            device={k: env[k] for k in ("gpu", "torch", "cuda")},
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
