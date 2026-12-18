"""Replay an unmodified G128 agent submission, then check the observed arithmetic."""

from pathlib import Path
import argparse
import json

import torch
from safetensors.torch import load_file, save_file
from qkbench.bench.catalog import CATALOG, digest, read_task
from qkbench.bench.inputs import Fixtures
from qkbench.bench.solution import Runner, Solution
from qkbench.bench.suite import select_suite


def compare_codes(inputs, weight):
    # In this submission the stored byte offset gains 128 before the int8 cast.
    # This is a prediction of its dot product, never a replacement oracle or a mutated submission.
    a, _, _, _, sw, sa = inputs
    gain = sa.float()[:, None] * sw.float()[None, :]
    variants = []
    for shift in (0, 128):
        blocks = []
        for part in weight.split(128):
            expected = (part.short() + shift).to(torch.int8)
            blocks.append(a.double() @ expected.double().T)
        variants.append((torch.cat(blocks, 1).float() * gain).half())
    return variants


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("weights", type=Path)
    args = ap.parse_args()
    data = args.root
    sol = Solution.model_validate_json((data / "sessions/gemm-run2/s2-0/solution.json").read_text())
    if "sOff[tid]   = (int)s2_zeros[off] + 128;" not in sol.sources[0].content:
        raise ValueError("wrong candidate")
    key = digest(sol.model_dump(mode="json"))
    definition, templates = read_task(CATALOG / "qserve_gemm")
    cases, suite = select_suite(data / "data", definition.name, "dev", templates)
    old = [json.loads(x) for x in (data / "sessions/gemm-run2/s2-0/records.jsonl").read_text().splitlines()]
    result = dict(solution=key, commit=old[0]["commit"], cases=[])
    fixtures = Fixtures(args.weights)
    with Runner(sol, "cuda") as runner:
        env = runner.rpc("build", spec=sol.spec.model_dump(mode="json"), key=key, settle=True)
        result["device"] = {k: env[k] for k in ("torch", "cuda", "gpu")}
        for i in (0, 7):
            case = cases[i]
            assert old[i]["solution_digest"] == key and old[i]["suite"] == suite
            if case.projection:
                inputs, gold = case.make(fixtures)
                _, w = fixtures.real(case)
            else:
                inputs, gold = fixtures.make(definition, case, case.seed)
                # This workload has synthetic, unpermuted metadata after explicit layout inversion.
                from qkbench.bench.inputs import decode

                w = decode(*inputs[1:4])
            save_file(dict(zip(definition.inputs, inputs)), str(runner.directory / "inputs.safetensors"))
            runner.rpc("stage", inputs=list(definition.inputs), outputs=[(list(gold[0].shape), "float16")])
            runner.rpc("verify")
            direct, shifted = compare_codes(inputs, w)
            assert torch.equal(direct, gold[0])
            runs = []
            for k in (0, 1):
                y = load_file(str(runner.directory / f"result{k}.safetensors"))["0"]
                runs.append(
                    dict(
                        contract_matches=int((y == direct).sum()),
                        predicted_matches=int((y == shifted).sum()),
                        elements=y.numel(),
                    )
                )
            result["cases"].append(dict(axes=case.axes, origin=old[i]["origin"], runs=runs))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
