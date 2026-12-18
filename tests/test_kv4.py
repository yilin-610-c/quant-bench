import json
import runpy
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from qkbench.bench.builder import build
from qkbench.bench.catalog import CATALOG, KV4, DecodeCase, read_task
from qkbench.bench.checker import Policy
from qkbench.bench.evaluate import evaluate
from qkbench.bench.kv4 import compare, fixture, projections
from qkbench.bench.kv4_oracle import decode, encode
from qkbench.bench.solution import Solution

TASK = CATALOG / "qserve_kv4"


def test_decode_export(tmp_path):
    d, cases = read_task(TASK)
    build(TASK, tmp_path, d, cases)
    assert read_task(tmp_path) == (d, cases)
    assert set(p.name for p in tmp_path.iterdir()) == {
        "problem.md", "example.py", "definition.json", "reference.py", "solution.py",
        "workload.jsonl", "policy.json", "sample.safetensors",
    }
    assert set(load_file(str(tmp_path / "sample.safetensors"))) == set(d.inputs)
    subprocess.run([sys.executable, "-B", "example.py"], cwd=tmp_path, check=True)
    run = runpy.run_path(str(tmp_path / "reference.py"))["run"]
    for c in cases:
        args, gold = fixture(c, c.seed)
        before = args[-1].clone()
        y = run(*args)
        cache, args[-1] = args[-1], before
        assert compare(args, gold, y, cache)["status"] == "matched"
        assert int(gold.writable.sum()) == len(c.histories)*1088
        assert np.array_equal(gold.pages, cache.numpy().view(np.uint8))


def test_nibbles_and_fractional_zero():
    x = np.tile(np.array([-1.,9.,1.,5.],np.float16),32)[None]
    q,s,z = encode(x)
    assert (int(q[0,0]),s[0],z[0]) == (240,np.float16(2/3),1.5)
    assert decode(q,s,z)[0,:2].tolist() == [-1.,9.]
    with pytest.raises(ValueError):
        encode(np.ones_like(x))


def test_missing_state_and_wrong_page():
    _, cases = read_task(TASK)
    args, gold = fixture(cases[2], 33)
    y = torch.from_numpy(gold.y.astype(np.float16))
    # Same correct output with no append: emulates returning a newly allocated cache.
    missing = compare(args, gold, y, args[-1])
    assert missing["status"] == "failed" and missing["missing_heads"] == 48
    assert missing["output"]["different"] == 0 and missing["readback"]["max_abs"] > 0
    swapped = torch.from_numpy(gold.pages.view(np.int8)).roll(1, 0)
    bad = compare(args, gold, y, swapped)
    assert bad["status"] == "failed" and bad["other_bytes"] > 0


@pytest.mark.parametrize("lengths", [[],[-1],[63],[64],[0,1]])
def test_invalid_length_or_capacity(lengths):
    _, cases = read_task(TASK)
    row = cases[0].model_dump(exclude={"tolerance"})
    with pytest.raises(ValueError):
        DecodeCase.model_validate(dict(row,histories=lengths))


def test_projection_split_leak(tmp_path):
    records = [dict(document_id="x",sha256="a",split="holdout")]*2
    (tmp_path/"manifest.jsonl").write_text("\n".join(map(json.dumps,records)))
    with pytest.raises(ValueError, match="repeated"):
        projections(tmp_path,"dev")


def _run(tmp_path, suffix, body):
    d,cases = read_task(TASK)
    policy = Policy.model_validate_json((TASK/"policy.json").read_text())
    sol = Solution(name="selfcheck", author="test",definition=KV4,
                   spec=dict(languages=["pytorch"],target_hardware=["LOCAL"],entry_point="impl.py::run"),
                   sources=[dict(path="impl.py",content=d.reference.replace("def run(", "def impl(")+body)])
    out = tmp_path / suffix
    evaluate(d, [cases[2]], sol, policy, tmp_path, out, "cpu")
    return json.loads(out.read_text())


def test_reset_and_fresh_data(tmp_path):
    row = _run(tmp_path, "ok", """
def run(x, ids, n, cache, y):
    # This synthetic fixture fills every unassigned slot with 0x35.
    for table, pos in zip(ids,n):
        for p in table[:,int(pos)//64]:
            assert (cache[int(p),:32768].view(8,64,64)[:,int(pos)%64] == 53).all()
    y.copy_(impl(x,ids,n,cache))
""")
    assert row["status"] == "matched" and row["scored"] is False
    assert len(row["checks"]) == 4 and len({r["seed"] for r in row["checks"]}) == 2
    assert row["performance"] is None


def test_readonly_history(tmp_path):
    row = _run(tmp_path, "bad", """
def run(x, ids, n, cache, y):
    y.copy_(impl(x,ids,n,cache))
    n.add_(1)
""")
    assert row["status"] == "failed" and "read-only decode input" in row["error"]


def test_kv4_diagnostics_keep_float_and_state_separate():
    probe = runpy.run_path(str(CATALOG.parent / "validation/qserve/kv4_trial.py"))
    _, cases = read_task(TASK)
    args, gold = fixture(cases[0], cases[0].seed)
    y = torch.from_numpy(gold.y.astype(np.float16))
    pages = torch.from_numpy(gold.pages.view(np.int8))
    result = compare(args, gold, y, pages)
    assert probe["checked_state"](result)
    assert not probe["checked_state"](dict(result, status="failed"))
    assert not probe["checked_state"](dict(result, status="review", codes=1))
    assert not probe["checked_state"](dict(result, readback={"max_abs": 1.0}))
    assert all(v == {"elements": 0, "requests": 0}
               for v in probe["sensitivity"](y, gold.y).values())
