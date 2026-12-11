"""Replay Gemini's 128-token experiment through R2's actual checker on CPU."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from numerical import interval_fail
from qkbench.bench.catalog import CATALOG, read_task
from qkbench.bench.checker import Policy, check
from qkbench.bench.inputs import Fixtures, a8
from qkbench.bench.weights import synthetic_weights


def main(weights):
    torch.set_num_threads(4)
    task = CATALOG / "qserve_gemm"
    _, cases = read_task(task)
    fixtures = Fixtures(weights)
    result = {}
    for proj in ("o_proj", "down_proj", "qkv_proj"):
        buffers, w = fixtures.real(next(c for c in cases if c.projection == proj))
        _, _, physical, s1 = buffers
        groups, n = physical.shape
        logical = (
            physical.view(torch.uint8)
            .reshape(groups, n // 32, 8, 4)
            .transpose(2, 3)
            .reshape(groups, n)
            .double()
        )
        result[proj] = dict(
            corr_log_s1_mean_s2=float(
                torch.corrcoef(torch.stack((s1.double().log(), logical.mean(0))))[0, 1]
            ),
            first_last_mean_s2=logical.mean(1)[[0, -1]].tolist(),
        )
    s1 = s1.float()
    rng = random.Random(20260101)
    rows = []
    for _ in range(128):
        rs = 0.5 * math.exp(rng.gauss(0, 0.25))
        rows.append(
            np.array(
                [rs * rng.gauss(0, 1) / math.sqrt(rng.gammavariate(2.5, 2.0) / 5.0) for _ in range(4096)],
                dtype=np.float32,
            ).astype(np.float16)
        )
    a, t = a8(torch.from_numpy(np.stack(rows)))
    dot = a.double() @ w.double().T
    gain = t[:, None].float() * s1
    ref = (dot.float() * gain).half()
    buggy_gain = gain.half()
    bad = (dot.float() * buggy_gain.float()).half()
    real = dot * t.double()[:, None] * s1.double()
    policy = Policy.model_validate_json((task / "policy.json").read_text())
    result["activation_scale_range"] = [t.min().item(), t.max().item()]
    result["policy"] = policy.model_dump(exclude_none=True)
    result["slices"] = {}
    for name, sl in dict(
        Q=slice(0, 4096), K=slice(4096, 5120), V=slice(5120, 6144), all=slice(None)
    ).items():
        b, y, channel = bad[:, sl], ref[:, sl], s1[sl]
        score = check(b, y, policy)
        delta = (b.double() - y.double()).abs()
        result["slices"][name] = dict(
            r2=score,
            r2_outside=int((delta > policy.atol + policy.rtol * y.double().abs()).sum()),
            loose_outside=int((delta > 0.01 + 0.01 * y.double().abs()).sum()),
            r1_4u_outside=int(interval_fail(b, real[:, sl]).sum()),
            zero_gain=int((buggy_gain[:, sl] == 0).sum()),
            subnormal_channels=int(((channel > 0) & (channel < 2**-14)).sum()),
            decoded_std=float((w[sl].float() * channel[:, None]).std(correction=0)),
            s1_range=[channel.min().item(), channel.max().item()],
        )
    result["synthetic_small_shape"] = {}
    for profile in ("progressive", "qkv-multiscale"):
        *_, scales = synthetic_weights(np.random.default_rng(20260101), 192, 512, profile)
        result["synthetic_small_shape"][profile] = dict(
            n=192,
            k=512,
            subnormal_channels=int((scales < 2**-14).sum()),
            scale_range=[scales.min().item(), scales.max().item()],
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("weights", type=Path)
    print(json.dumps(main(cli.parse_args().weights), indent=2))
