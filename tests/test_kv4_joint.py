"""Contract tests. Synthetic boundary checks here are not counted as Agent mistakes."""

import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from qkbench.bench import kv4_joint as joint
from qkbench.bench.catalog import CATALOG, KV4, digest, read_task
from qkbench.bench.checker import Policy, check
from qkbench.bench.suite import PAGE_BOUNDARY, HISTORIES, stress_specs
from qkbench.bench.kv4 import fixture
from validation.qserve.experiment import feedback, safe_error
from validation.qserve.study import eligible, public_bundle, summarize

TASK = CATALOG / "qserve_kv4"
POLICY = Policy.model_validate_json((TASK / "policy.json").read_text())
POLICY_JSON = POLICY.model_dump(exclude_none=True)


def test_policy_is_pinned_and_matches_the_public_package(tmp_path):
    messages = public_bundle("kv4", tmp_path)
    bundle = json.loads(messages[1]["content"])
    assert Policy.model_validate_json(bundle["policy.json"]) == POLICY
    assert "0.002" in bundle["problem.md"] and "0.001" in bundle["problem.md"]
    assert "diagnostic only" not in messages[0]["content"]
    assert "rope_sm90.safetensors" not in bundle
    for kwargs in [{"atol": 0.01}, {"matched_ratio": 0.99}, {"version": 2}]:
        with pytest.raises(ValueError):
            Policy.model_validate(POLICY_JSON | kwargs)
    with pytest.raises(ValueError):
        check(None, None, POLICY)


def test_output_bound_full_head_and_structural_errors():
    assert joint.outside(np.array([0.002, 1.003, 0.0021]), np.array([0.0, 1.0, 0.0]), 0.002, 0.001) == 1
    c = read_task(TASK)[1][0]
    args, gold = fixture(c, 3)
    y = torch.from_numpy(gold.y.astype(np.float16))
    pages = torch.from_numpy(gold.pages.view(np.int8)).clone()

    def verdict():
        return joint.judge(args, gold, y, pages, POLICY)

    assert verdict()["status"] == "matched"
    scaled = joint.judge(args, gold, y / 32, pages, POLICY)
    assert scaled["status"] == "failed" and scaled["output_violations"] > 0 and scaled["state_ok"]
    assert joint.judge(args, gold, torch.full_like(y, float("nan")), pages, POLICY)["status"] == "failed"
    # Unexplained one-code changes do not qualify solely on the size of the difference.
    pages[args[1][0, 0, 0], 0] ^= 1
    assert verdict()["status"] == "review" and verdict()["unknown_heads"] == 1
    assert joint.judge(args, gold, y / 32, pages, POLICY)["status"] == "failed"
    pages[-1, 0] ^= 1
    assert verdict()["status"] == "failed" and verdict()["other_bytes"] == 1


def test_verified_h100_rounding_on_cpu():
    c = read_task(TASK)[1][1].model_copy(update={"histories": [18]})
    xs = np.random.default_rng(5).standard_normal((20, 6144)).astype(np.float16)
    k = np.random.default_rng(4).standard_normal((18, 8, 128)).astype(np.float16)[17]
    xs[18, 4096:5120] = k.reshape(-1)
    args, gold = fixture(c, 1, [xs])
    fast = joint.fast_rotation(k[None], np.array([18]))
    state = joint.pack(gold.pages, fast, args)
    r = joint.judge(
        args, gold, torch.from_numpy(gold.y.astype(np.float16)), torch.from_numpy(state.view("i1")), POLICY
    )
    assert r["fast_heads"] > 0 and r["status"] == "accepted" and r["state_ok"] and not r["cache_equal"]


def test_short_public_diagnostics_never_expose_the_trace():
    def error(text):
        return safe_error({"error": "hidden/file\n" + text + "\n", "split": "dev", "private": False})

    line = "AttributeError: module 'triton.language' has no attribute 'round'"
    assert error(line) == line
    assert "rint" not in error(line)
    assert error("AttributeError: module 'private' has no attribute 'data'") == "execution error"
    assert error("AttributeError: module 'torch' has no attribute 'secret/path'") == "execution error"
    assert error('/tmp/user/solution.cu(192): error: identifier "CUDART_INF" is undefined') == (
        "compiler error at line 192: undefined identifier CUDART_INF"
    )
    assert error("nvcc fatal   : no argument expected after '--use_fast_math'").startswith("nvcc:")
    with pytest.raises(ValueError):
        safe_error(dict(private=True, error=line))


def _record(i):
    role = "performance" if i >= 5 else "correctness"
    if i < 4:
        workload = dict(stress_specs(KV4)[i], seed=i)
    else:
        h = (PAGE_BOUNDARY, *HISTORIES)[i-4]
        data = dict(histories=list(h), axes={"M": len(h), "P": 1+(max(h)+1)//64},
                    projection_sources=[dict(split="holdout") for _ in h])
        workload = dict(data, purpose=role, alternate=deepcopy(data))
    return dict(
        task=KV4,
        split="holdout",
        private=True,
        status="accepted",
        version=1,
        effective_seed=i,
        case_digest=digest([workload, i]),
        suite={"version": "corpus-2", "split": "holdout", "corpus": "data", "protocol": "plan"},
        definition_digest=digest(read_task(TASK)[0].model_dump(mode="json")),
        role=role,
        dirty=False,
        commit="rev",
        environment={},
        timer_version="kv4-reset-v1",
        policy=POLICY_JSON,
        workload=workload,
        performance=dict(latency={"cold_l2": {"median_us": 2}}) if i >= 5 else None,
        checks=[
            dict(
                status="accepted",
                state_ok=True,
                output_violations=0,
                unknown_heads=0,
                output={"max_abs": 0.001},
                replay=x % 2,
                seed=x // 2,
                codes=0,
                scales=0,
                zeros=0,
                other_bytes=0,
                invalid_metadata=0,
                missing_heads=0,
            )
            for x in range(4)
        ],
    )


def test_private_review_and_nonmatching_anchors():
    from validation.qserve.study import BASES

    anchors = [dict(_record(i), solution_digest=BASES[KV4]) for i in range(10)]
    rows = [dict(_record(i), solution_digest="candidate") for i in range(10)]

    def result():
        return summarize("kv4", rows, anchors, "holdout")

    assert result()["formal"] and result()["eligible"]
    with pytest.raises(ValueError):
        feedback(rows, anchors)
    with pytest.raises(ValueError):
        summarize("kv4", rows[1:], anchors[1:], "holdout")
    rows[0]["checks"][3]["status"] = "review"
    assert not result()["eligible"] and result()["ratio"] is None
    rows[0]["policy"] = {"method": "kv4-diagnostic-v1"}
    with pytest.raises(ValueError):
        result()


def test_cache_and_current_output_are_separate_in_agent_feedback():
    good = dict(_record(0), private=False, split="dev")
    assert eligible(good)
    bad = deepcopy(good)
    bad["checks"][2].update(output_violations=2, status="failed")
    bad["status"] = "failed"
    item = feedback([bad], [good])[0]
    assert item["cache_and_readback_ok"] and not item["Y_ok"] and not eligible(bad)
    bad = deepcopy(good)
    bad["status"] = "review"
    bad["checks"][3].update(status="review", state_ok=False, unknown_heads=1)
    item = feedback([bad], [good])[0]
    assert not item["cache_and_readback_ok"] and item["Y_ok"] and item["unexplained_heads"] == 1
    assert not eligible(bad)
    assert not eligible(dict(good, checks=good["checks"][:2] * 2))


def test_kv4_anchor_versions_cannot_be_mixed():
    from qkbench.agent.qserve.study import ARCHIVE_BASES, BASES, summarize_archive

    rows = [dict(_record(i), solution_digest="candidate") for i in range(10)]
    original = [dict(r, solution_digest=ARCHIVE_BASES[KV4]) for r in rows]
    updated = [dict(r, solution_digest=BASES[KV4]) for r in rows]
    assert summarize("kv4", rows, updated, "holdout")["baseline_adapter"] == "gpu-v1"
    assert summarize_archive("kv4", rows, original, "holdout")["eligible"]
    for anchors in (original, original[:1] + updated[1:]):
        with pytest.raises(ValueError, match="gpu-v1"):
            summarize("kv4", rows, anchors, "holdout")
    updated[2]["baseline_adapter"] = "original"
    with pytest.raises(ValueError, match="gpu-v1"):
        summarize("kv4", rows, updated, "holdout")

@pytest.mark.parametrize("field", ["histories", "M", "P"])
def test_jointly_replaced_kv4_workload(field):
    from qkbench.agent.qserve.study import BASES

    rows = [dict(_record(i), solution_digest=BASES[KV4]) for i in range(10)]
    r = rows[6]
    w = r["workload"]
    if field == "histories":
        w[field][0] += 1
    else:
        w["axes"][field] += 1
    r["case_digest"] = digest([w, r["effective_seed"]])
    with pytest.raises(ValueError, match="unexpected"):
        summarize("kv4", rows, rows, "holdout")
