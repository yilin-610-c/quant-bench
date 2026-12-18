import json

import pytest
import torch
from safetensors.torch import load_file

from qkbench.bench.builder import build
from qkbench.bench.catalog import CATALOG, read_task
from qkbench.bench.checker import Policy, check
from qkbench.bench.evaluate import evaluate
from qkbench.bench.inputs import Fixtures, a8, decode
from qkbench.bench.sol.solution import Solution


def submission(d, body, dps=True):
    return Solution(
        name="test",
        definition=d.name,
        author="test",
        spec=dict(
            languages=["pytorch"],
            target_hardware=["LOCAL"],
            entry_point="main.py::run",
            destination_passing_style=dps,
        ),
        sources=[dict(path="main.py", content=body)],
    )


@pytest.mark.parametrize("task", ["qserve_gemm", "qserve_swiglu"])
def test_bundle_and_oracle(task, tmp_path):
    torch.set_num_threads(2)
    directory = CATALOG / task
    definition, cases = read_task(directory)
    build(directory, tmp_path, definition, cases)
    parsed, exported = read_task(tmp_path)
    assert parsed == definition and exported == cases
    public = {
        "definition.json",
        "workload.jsonl",
        "sample.safetensors",
        "reference.py",
        "solution.py",
        "problem.md",
        "example.py",
        "policy.json",
    }
    if task == "qserve_swiglu":
        public.add("rounding.py")
    assert {p.name for p in tmp_path.iterdir()} == public
    # Check the actual review copy alongside a fresh build, including the
    # binary sample: it must contain every input and no expected outputs.
    review = CATALOG.parent / "examples" / "quantbench" / task.removeprefix("qserve_")
    assert {p.name for p in review.iterdir() if p.name != "__pycache__"} == public
    assert all((tmp_path / name).is_file() and not (tmp_path / name).is_symlink() for name in public)
    for name in public - {"sample.safetensors"}:
        assert (tmp_path / name).read_bytes() == (review / name).read_bytes()
    sample = load_file(tmp_path / "sample.safetensors")
    original = load_file(review / "sample.safetensors")
    assert sample.keys() == original.keys() == definition.inputs.keys()
    for key in sample:
        torch.testing.assert_close(sample[key], original[key], rtol=0, atol=0)
    problem = (tmp_path / "problem.md").read_text()
    assert [s for s in problem.splitlines() if s.startswith("## ")] == [
        "## Task Objective", "## Input / Output Specification", "## Computational Semantics",
        "## Workloads", "## Evaluation", "## Submission Requirements",
    ]
    text = "\n".join((tmp_path / name).read_text() for name in public - {"sample.safetensors"})
    for operator_note in ("丢失小通道信号", "abi-witness", "directed synthetic ABI boundary"):
        assert operator_note not in text
    ns = {}
    exec((tmp_path / "reference.py").read_text(), ns)
    for c in cases:
        if c.projection is not None:
            continue
        args, gold = Fixtures(tmp_path).make(definition, c, c.seed)
        result = ns["run"](*args)
        values = result if isinstance(result, tuple) else (result,)
        if task == "qserve_swiglu" and c.purpose == "performance":
            from qkbench.bench.swiglu import output_bounds
            bounds = output_bounds(args[0])
            policy = Policy.model_validate_json((tmp_path / "policy.json").read_text())
            assert all(check(a,b,policy,bounds[name])["passed"]
                       for name,a,b in zip(definition.outputs, values, gold, strict=True))
        else:
            assert len(values) == len(gold) and all(torch.equal(a, b) for a, b in zip(values, gold))


def test_midpoint_and_tiny_activations():
    x = torch.tensor([[1, 0.5, -1, -0.5]], dtype=torch.float16)
    codes, scales = a8(x)
    assert codes.tolist() == [[127, 64, -127, -64]]
    assert scales.item() == torch.tensor(1 / 127, dtype=torch.float16).item()
    with pytest.raises(ValueError):
        a8(torch.zeros_like(x))


def test_bad_group_and_nibble_order():
    q = torch.zeros((64, 128), dtype=torch.int8)
    q[0, 0] = 0x21
    s = torch.ones((2, 64), dtype=torch.int8)
    z = -s
    w = decode(q, z, s)
    assert (w[0, 0].item(), w[16, 0].item()) == (0, 1)
    s.zero_()
    with pytest.raises(ValueError, match="metadata"):
        decode(q, z, s)


def test_policy_cap_and_zero_metrics():
    p = Policy(id="test", version=1, method="sol", atol=0.1, matched_ratio=0.9, max_error_cap=1)
    ref = torch.zeros(32, dtype=torch.float16)
    assert check(ref, ref, p)["cosine"] == 1
    bad = ref.clone()
    bad[-1] = 2
    result = check(bad, ref, p)
    assert result["matched_ratio"] > 0.9 and not result["passed"]
    bad[-1] = float("nan")
    assert check(bad, ref, p)["reason"] == "nonfinite output"


@pytest.mark.parametrize(
    ("body", "dps", "stage"),
    [
        ("def run(X,codes,scales):\n    pass", True, "correctness"),
        ("def run(X):\n    return X", False, "correctness"),
        ("def run(:\n", True, "build"),
    ],
)
def test_worker_failure_record(tmp_path, body, dps, stage):
    d, cs = read_task(CATALOG / "qserve_swiglu")
    p = Policy(id="test", version=1, method="exact")
    out = tmp_path / "results.jsonl"
    assert not evaluate(d, cs[:1], submission(d, body, dps), p, tmp_path, out, "cpu")
    record = json.loads(out.read_text())
    assert record["stage"] == stage and record["performance"] is None
    assert record["solution_digest"] and record["policy"]["id"] == "test"


def test_return_style_and_fresh_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr("qkbench.bench.evaluate.secrets.randbits", lambda bits: 12345)
    d, cs = read_task(CATALOG / "qserve_swiglu")
    body = (
        (CATALOG / "solutions/swiglu.py")
        .read_text()
        .replace(
            "def run(X,codes,scales):",
            "def run(X):\n    codes=torch.empty_like(X[:,:X.shape[1]//2],dtype=torch.int8).contiguous()\n    scales=X.new_empty(X.shape[0])",
        )
    )
    out = tmp_path / "fresh.jsonl"
    assert evaluate(
        d,
        cs[:1],
        submission(d, body + "\n    return codes,scales\n", False),
        Policy(id="test", version=1, method="exact"),
        tmp_path,
        out,
        "cpu",
        private=True,
    )
    r = json.loads(out.read_text())
    assert r["private"] and r["effective_seed"] != cs[0].seed and r["status"] == "passed"


def test_shape_rejection(tmp_path):
    d, cs = read_task(CATALOG / "qserve_gemm")
    (tmp_path / "definition.json").write_text(d.model_dump_json())
    row = cs[0].model_dump(exclude={"tolerance"})
    row["axes"]["K"] = 128
    (tmp_path / "workload.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="shape"):
        read_task(tmp_path)


def test_native_build_error_record(tmp_path):
    d, cases = read_task(CATALOG / "qserve_gemm")
    sol = Solution(
        name="bad_native",
        definition=d.name,
        author="test",
        spec=dict(
            languages=["cuda_cpp"], target_hardware=["LOCAL"], entry_point="main.cpp::run", binding="torch"
        ),
        sources=[dict(path="main.cpp", content="int missing_initializer = ;")],
    )
    out = tmp_path / "native.jsonl"
    assert not evaluate(
        d, cases[:1], sol, Policy(id="exact", version=1, method="exact"), tmp_path, out, "cpu"
    )
    record = json.loads(out.read_text())
    assert record["stage"] == "build" and "error" in record["error"].lower()


def test_swiglu_interval_includes_both_denominator_extrema():
    from qkbench.bench.swiglu import output_bounds

    # Ambiguous FP16 SiLU at gate=3.392578125 changes the peak. Other channels
    # straddle a code boundary on both signs solely through normalization.
    x = torch.tensor([[3.392578125, 46.28125, 46.28125, 41.5, .9150390625, -.9150390625]], dtype=torch.float16)
    bounds = output_bounds(x)
    lo, hi = bounds["codes"]
    assert lo[0, 1] == 39 and hi[0, 1] == 40
    assert lo[0, 2] == -40 and hi[0, 2] == -39
    policy = Policy(id="pilot", version=1, method="swiglu-envelope-v1")
    for key, corrupt in [("codes", hi + 1), ("scales", torch.zeros(1, dtype=torch.float16))]:
        assert not check(corrupt, bounds[key][0], policy, bounds[key])["passed"]


def test_synthetic_weight_profiles_roundtrip():
    import numpy as np
    from qkbench.bench.weights import pack, synthetic_weights

    rng = np.random.default_rng(43)
    q = torch.from_numpy(rng.integers(0, 16, (192, 512)))
    s = torch.from_numpy(rng.integers(1, 9, (192, 4)))
    z = torch.from_numpy(rng.integers(0, 16, (192, 4)))
    gold = ((q.reshape(192,4,128) - z[:,:,None]) * s[:,:,None]).reshape_as(q)
    assert torch.equal(decode(*pack(q,s,z)), gold)
    for profile in ("abi-witness", "qkv-multiscale"):
        q, offsets, scales, s1 = synthetic_weights(rng,192,512,profile)
        w = decode(q,offsets,scales)
        if profile == "abi-witness":
            assert w.min() == -128 and offsets.max() > 0
        else:
            assert ((s1>0) & (s1<2.**-14)).any()
