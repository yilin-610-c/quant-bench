"""Mechanical guards on the offline study. No test doubles count as agent evidence."""

import json

import numpy as np
import pytest

from qkbench.bench.kv4 import fixture
from validation.qserve.kv4_replay import T
from validation.qserve.kv4_acceptance import (
    actual_result,
    classify,
    empty_history,
    judge,
    midround,
    outside,
    pack,
    rebuild,
    same_report,
    slots,
    unpack,
)

PLAN = dict(
    primary=0.002, bounds=[0.001, 0.002, 0.003], rtol=0.001, metadata_atol=0.002, metadata_rtol=0.001
)


def variants(args, gold):
    direct = slots(gold.pages, args)
    x, _, ns, _ = [t.numpy() for t in args]
    k = x[:, 4096:5120].reshape(-1, 8, 128)
    other = pack(gold.pages, np.stack([midround(u, n) for u, n in zip(k, ns)]), args)
    return [direct, slots(other, args), direct]


@pytest.mark.parametrize("template", T)
def test_real_layout_roundtrip_and_independent_read(template):
    args, gold = fixture(template, template.seed)
    choices = variants(args, gold)
    assert np.array_equal(rebuild(choices[0], args), gold.pages)
    assert unpack(choices[0])[0].shape == (len(template.histories) * 16, 128)
    obs = judge(args, gold, gold.y.astype(np.float16), gold.pages, choices, PLAN)
    assert set(obs["verdict"].values()) == {"pass"}
    assert obs["report"]["readback"]["max_abs"] == 0
    assert same_report(obs["report"], json.loads(json.dumps(obs["report"])))


def test_whole_groups_cannot_mix_components():
    # Distinct source fixtures provide two different groups. A mix of the two is neither.
    pairs = [fixture(T[0], i) for i in (31, 47)]
    a, b = [slots(gold.pages, args) for args, gold in pairs]
    mixed = np.hstack((a[:, :64], b[:, 64:]))
    assert not classify(mixed, [a, b, a], PLAN)[0]["joint"]
    whole = np.vstack((a[:8], b[8:]))
    scores, path = classify(whole, [a, a, b], PLAN)
    assert scores["joint"] and not scores["joint_fp32"] and not scores["exact"]
    assert list(path) == [0] * 8 + [2] * 8


def test_independent_empty_history():
    args, gold = fixture(T[0], 155)
    y = gold.y.astype(np.float16)
    assert empty_history(args, y)["1"] == 0
    assert empty_history(args, y)["32"] > 4000
    assert outside(y, gold.y, 0.001, 0.001) == 0
    assert outside(np.array([np.inf, np.nan]), np.zeros(2), 0.002, 0.001) == 2
    assert outside(np.array([0.002, 0.00201, 1.0029]), np.array([0.0, 0.0, 1.0]), 0.002, 0.001) == 1
    with pytest.raises(ValueError):
        outside(np.ones(2), np.zeros((1, 2)), 0, 0)


def test_structure_overrides_close_outputs():
    args, gold = fixture(T[1], 160)
    result = judge(
        args, gold, gold.y.astype(np.float16), args[3].numpy().view(np.uint8), variants(args, gold), PLAN
    )
    assert not result["structure"]
    assert result["report"]["missing_heads"] > 0
    assert set(result["verdict"].values()) == {"fail"}
    assert not any(result["cache_checks"].values())


def test_wrong_read_position_or_rounding_is_not_assumed_valid():
    args, gold = fixture(T[1], 516)
    k = args[0].numpy()[:, 4096:5120].reshape(1, 8, 128)
    unrotated = pack(gold.pages, k, args)
    result = judge(args, gold, gold.y.astype(np.float16), unrotated, variants(args, gold), PLAN)
    assert result["report"]["readback"]["max_abs"] > 0
    assert result["unknown_heads"] > 0 and result["verdict"]["joint"] == "review"


def test_compact_replay_reconstruction(tmp_path):
    args, gold = fixture(T[2], 602)
    path = tmp_path / "sample.npz"
    np.savez(path, slots=gold.pages[gold.writable], y=gold.y.astype(np.float16))
    y, cache = actual_result(path, gold)
    assert np.array_equal(cache, gold.pages) and np.array_equal(y, gold.y.astype(np.float16))
    np.savez(path, slots=gold.pages[gold.writable], y=gold.y)
    with pytest.raises(ValueError):
        actual_result(path, gold)


def test_reselection_ignores_unresolved_and_keeps_earliest_tie():
    from validation.qserve.kv4_acceptance import chosen_attempt

    prefix = [dict(attempt=1, cold_us=4, joint_ok=False)]
    assert chosen_attempt(prefix, "joint") is None
    prefix += [dict(attempt=2, cold_us=5, joint_ok=True), dict(attempt=3, cold_us=5, joint_ok=True)]
    assert chosen_attempt(prefix, "joint") == 2
    prefix.append(dict(attempt=4, cold_us=3, joint_ok=True))
    assert chosen_attempt(prefix, "joint") == 4


@pytest.mark.parametrize(
    "limits,metadata",
    [
        ((-13.0390625, 6.94921875), (1.3330078125, 9.78125)),
        ((-13.0390625, 6.9453125), (1.33203125, 9.7890625)),
        ((-3.197265625, 3.453125), (0.443359375, 7.2109375)),
        ((-3.1953125, 3.453125), (0.443115234375, 7.2109375)),
    ],
)
def test_observed_head_extrema(limits, metadata):
    # Only extrema determine these two fields. Values are from the two verified H100 traces.
    from qkbench.bench.kv4_oracle import encode

    _, scale, zero = encode(np.asarray(limits, dtype=np.float16))
    assert (float(scale), float(zero)) == metadata


def test_ambiguous_zero_history_does_not_create_a_label():
    from validation.qserve.kv4_acceptance import empty_counts

    rows = [
        dict(identity={"1": 0, "32": 4096}, misses={"0.002": 0}),
        dict(identity={"1": 4096, "32": 0}, misses={"0.002": 1}),
        dict(identity={"1": 3, "32": 4096}, misses={"0.002": 0}),
        dict(misses={"0.002": 0}),
    ]
    assert empty_counts(rows, PLAN) == dict(
        correct_accept=1, correct_reject=1, false_accept=0, false_reject=0, unlabelled=1
    )
