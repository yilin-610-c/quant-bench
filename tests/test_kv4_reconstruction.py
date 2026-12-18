"""Mechanical tests and observed examples. No tests count as Agent submissions."""

import numpy as np
import pytest

from qkbench.bench.kv4 import fixture
from qkbench.bench.kv4_oracle import rotate
from validation.qserve.kv4_replay import T
from validation.qserve.kv4_acceptance import slots
from validation.qserve.kv4_reconstruction import (
    VISIBLE,
    decide,
    distances,
    fit,
    inspect_heads,
    public_reference,
    readback,
    references,
    recover,
)
from validation.qserve.kv4_reconstruction_verify import cpu_append, verify


@pytest.mark.parametrize("template", T)
def test_full_page_and_public_oracle_roundtrip(template):
    args, gold = fixture(template, template.seed)
    trace, pages = cpu_append(args)
    k = args[0].numpy()[:, 4096:5120].reshape(-1, 8, 128)
    rot = np.stack([rotate(x, n) for x, n in zip(k, template.histories, strict=True)])
    x, known = references(args, gold, rot, public_reference())
    p, s, m, r, detail = inspect_heads(x, known, known[0])
    assert (p & 1).all() and (s[:, :2] == 0).all() and m.all() and r.all() and not detail
    assert readback(args, gold, gold.pages) == (True, 0.0)
    assert verify(args, gold, dict(pages=pages, trace=trace)) == readback(args, gold, pages)
    assert not np.shares_memory(pages, args[-1].numpy())
    assert slots(pages, args).shape == (16 * len(template.histories), 68)


def test_recorded_official_84():
    # One channel of the actual official result, only for the metric identity.
    o, a = -1.0419921875, 0.28125
    x = np.full((1, 128), -0.384521484375)
    d = distances(
        x, np.full_like(x, o), np.full_like(x, a), np.array([1.3330078125]), np.array([1.33203125])
    )
    assert d[0, 84, 0] == pytest.approx(0.99267399267)
    assert d[0, 84, 1] == pytest.approx(0.00830078125 / 1.3330078125)
    assert d[0, 84, 2] == 0


def test_no_excess_if_reconstruction_improves():
    x = np.zeros((1, 128))
    d = distances(x, x + 0.25, x, np.ones(1), np.ones(1))
    assert d.max(1).tolist() == [[0.25, 0, 0]]


def test_ignore_known_heads_and_never_grant_missing_calibration():
    p = np.array([1, 2])
    scores = np.array([[1.0, 2.0, 3.0], [0.5, 0.25, 0.125]])
    limits = [0.75, 0.25, 0.1]
    assert decide(p, scores, True, 5, limits) == ["candidate", "candidate", "review"]
    assert decide(p, scores, False, 5, limits) == ["review"] * 3
    assert decide(p, scores, True, 5, None) == ["uncalibrated"] * 3
    assert decide(p, scores, True, 7, None) == ["known"] * 3


def test_hidden_call_cannot_affect_limits():
    canonical = (np.array([1]), np.array([[0.0, 0.0, 0.001]]))
    fast = (np.array([4]), np.array([[0.99, 0.01, 0.0]]))
    assert fit([canonical, fast], VISIBLE["hide_fast"])["limits"] is None
    assert fit([canonical, fast], VISIBLE["hide_mid"])["limits"] == [0.99, 0.01, 0.001]
    assert fit([canonical, fast], VISIBLE["all"])["changes"] == 1


def test_logical_shapes_checked():
    with pytest.raises(ValueError, match="128"):
        recover(np.empty((1, 64), dtype=np.uint8))
    with pytest.raises(ValueError, match="128"):
        distances(np.zeros((2, 64)), np.ones((2, 64)), np.ones((2, 64)), np.ones(2), np.ones(2))


def test_candidates_do_not_define_the_units():
    # The normalization denominator must remain independent of the candidate.
    x = np.zeros((1, 128))
    a, b, c = distances(x, x, x + 1, np.array([0.25]), np.array([0.5]))[0, 0]
    assert (a, b, c) == (4, 4, 3)
    with pytest.raises(ValueError, match="positive finite"):
        distances(x, x, x, np.zeros(1), np.ones(1))


def test_standalone_does_not_override_known_groups():
    from validation.qserve.kv4_reconstruction import evaluate

    thresholds = {k: {"limits": [0, 0, 0.001]} for k in VISIBLE}
    data = (np.array([1]), np.array([[0.0, 0.0, 0.004]]), np.array([True]), np.array([True]), [])
    row, _ = evaluate({}, data, True, 0.0, thresholds)
    assert row["all_C"] == "known" and row["single_C"] == "review" and row["C_exact"]
