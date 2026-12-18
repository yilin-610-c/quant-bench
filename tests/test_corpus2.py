from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from qkbench.bench.catalog import CATALOG, GEMM, KV4, SWIGLU, read_task
from qkbench.bench.captured import CaptureCase, LinearInput, Source
from qkbench.bench.collect import requests
from qkbench.bench.inputs import a8, tensor_hash
from qkbench.bench.suite import _paired, _decode, COUNT, HISTORIES, freeze, LAYERS
from qkbench.bench.workloads import build_workloads, read_sources, Projection
from validation.qserve.study import choose, package, public_bundle, eligible, compatible
from validation.qserve.experiment import feedback


def mock_source(i, width, layer, m, role="ffn_output_projection_input"):
    cls = Source if role.startswith("ffn") else LinearInput
    return cls(
        source_id=f"x{i}",
        sha256=str(i) * 64,
        text_sha256=str(i) * 64,
        model_id="local/llama-3-8B",
        model_revision="model",
        request_id=f"r{i}",
        document_id=str(i),
        layer=layer,
        role=role,
        split="dev",
        version="paired-ffn-v1" if cls == Source else "linear-input-v1",
        width=width,
        phase="decode" if m == 1 else "prefill",
        teacher_forced=m == 1,
        positions=[32] if m == 1 else list(range(m)),
    )


def test_shapes_and_shared_down(tmp_path):
    records = [
        mock_source(i, width, layer, m)
        for i in (1, 2)
        for width in LAYERS
        for layer in LAYERS[width]
        for m in (1, 32, 256)
    ]
    records += [
        mock_source(i, 4096, 0, m, p + "_proj_input")
        for i in (1, 2)
        for m in (1, 32, 256)
        for p in ("qkv", "o")
    ]
    a, b = [list(_paired(tmp_path, records, t)) for t in (GEMM, SWIGLU)]
    assert len(a) == len(b) == 9 and sum(COUNT.values()) == 23
    assert all(c.meta.document_id != c.alternate.meta.document_id for c in a + b)
    assert [c.axes["N"] for c in a] == [6144] * 3 + [4096] * 6
    assert a[6].meta is b[6].meta
    assert {c.meta.layer for c in b} == {0, 12, 23, 18, 35, 16, 31}
    with pytest.raises(ValueError, match="missing model pair"):
        list(_paired(tmp_path, records[:-1], GEMM))


def test_linear_validation(tmp_path):
    r = mock_source(1, 4096, 0, 1, "o_proj_input").model_dump()
    x = torch.arange(4096, dtype=torch.float32)[None] / 123
    np.save(tmp_path / "input.npy", x.numpy())
    r.update(shape=list(x.shape), tensor_file="input.npy", sha256=tensor_hash(x))
    for key in ["version", "width"]:
        r.pop(key)
    (tmp_path / "manifest.jsonl").write_text(json.dumps(r))
    data = tmp_path / "data"
    build_workloads([tmp_path], data)
    freeze(data)
    with pytest.raises(FileExistsError):
        freeze(data)
    source = read_sources(data)[0]
    assert isinstance(source, LinearInput)
    case = CaptureCase(data, source, 0, 1, GEMM)
    fixture = SimpleNamespace(
        real=lambda c: ("parameters", SimpleNamespace(shape=(4096, 4096))),
        gemm=lambda codes, scales, w, m: (codes, scales),
    )
    for a, b in zip(case.make(fixture), a8(x.half())):
        assert torch.equal(a, b)


def test_decode_pages(tmp_path):
    rows = [
        Projection(
            source_id=("%024x" % i),
            sha256=str(i) * 64,
            model_id="A",
            model_revision="x",
            request_id=str(i),
            document_id=str(i),
            layer=0,
            role="pre_rope_qkv",
            split="dev",
            kind="qserve-native",
            backend="q",
            tokens=131,
        )
        for i in range(8)
    ]
    _, templates = read_task(CATALOG / "qserve_kv4")
    args = (tmp_path, rows, templates[0], 13, "qserve-native")
    cases = list(_decode(*args))
    assert tuple(tuple(c.histories) for c in cases[:-1]) == HISTORIES
    assert [c.axes["P"] for c in cases] == [1, 2, 3, 3, 2, 3]
    assert cases[-1].purpose == "correctness"
    assert all(c.alternate.records[0] != c.records[0] and c.alternate.seed != c.seed for c in cases)
    rows[0].tokens = 130
    with pytest.raises(ValueError):
        list(_decode(*args))


def test_cross_split_first_32(tmp_path):
    path = tmp_path / "r"
    path.write_text(
        "\n".join(
            json.dumps(dict(document_id=k, request_id=k, text=k, split=k))
            for k in ("calibration", "validation")
        )
    )
    with pytest.raises(ValueError, match="crosses"):
        requests(path, lambda text, **_: dict(input_ids=[0] * 32 + [len(text)]), 33, 32)


@pytest.mark.parametrize("task", ["gemm", "swiglu", "kv4"])
def test_public_bundle(task, tmp_path):
    messages = public_bundle(task, tmp_path)
    data = json.loads(messages[1]["content"])
    assert "当前阶段不计时" not in data["problem.md"]
    assert len(json.loads(data["scenarios.json"])) == (5 if task == "kv4" else 9)
    assert "document_id" not in messages[1]["content"]
    assert "up to four" in messages[0]["content"]
    assert "ready-made" in messages[0]["content"]


def test_library_and_lock():
    text = "```python\nimport flashinfer\ndef run(*x): return flashinfer.fn(*x)\n```"
    assert "flashinfer" in package("kv4", text).sources[0].content
    with pytest.raises(ValueError):
        package("kv4", text.replace("flashinfer", "omniserve_backend"))
    with pytest.raises(ValueError):
        package("kv4", text.replace("flashinfer", "reference"))
    values = [
        dict(eligible=False, cold_us=1),
        dict(eligible=True, cold_us=3),
        dict(eligible=True, cold_us=3),
    ]
    assert choose(values) == 2 and choose(values[:1]) is None
    with pytest.raises(ValueError):
        feedback([dict(split="holdout", private=True)], [])
    assert not compatible(dict(dirty=True), dict(dirty=False))


def test_review_does_not_turn_into_numerical_pass():
    row = dict(
        task=KV4,
        policy={"method": "kv4-diagnostic-v1"},
        status="review",
        checks=[dict(cache_equal=True, readback=dict(max_abs=0)) for _ in range(4)],
    )
    assert eligible(row) and row["status"] == "review"
    row["checks"][2]["cache_equal"] = False
    assert not eligible(row)


def test_h100_compiler_target_only():
    code = 'import os\nos.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"\ndef run(x): return x\n'
    reply = "```python\n" + code + "```"
    assert package("swiglu", reply).sources[0].content == code
    for invalid in (
        'os.getenv("API_KEY")',
        'os.system("echo")',
        'os.environ["PATH"]="x"',
        "os.environ.clear()",
    ):
        with pytest.raises(ValueError):
            package("swiglu", reply.replace("def run", invalid + "\ndef run"))


def test_evidence_follows_the_program(tmp_path):
    from validation.qserve.study_report import annotate, setup_replay
    from qkbench.bench.catalog import digest

    other = dict(solution="b")
    row = dict(solution="a", eligible=True, formal=False)
    evidence = tmp_path / "normalization-2.json"
    evidence.write_text(json.dumps(dict(solution="a", checks=[])))
    annotate(tmp_path, row)
    assert not row.get("confirmed_error")
    evidence.write_text(json.dumps(dict(solution="a", checks=[[dict(direct=0, repeated=5, elements=5)]])))
    annotate(tmp_path, row)
    annotate(tmp_path, other)
    assert row["confirmed_error"] and not row["formal"] and row["eligible"]
    assert not other.get("confirmed_error")
    reply = "```python\ndef run(x): return x\n```"
    prog = package("swiglu", reply)
    result = tmp_path / "setup-check/audit.json"
    result.parent.mkdir()
    result.write_text(
        json.dumps(dict(solution=digest(prog.model_dump(mode="json")), eligible=True, checked=12, total=12))
    )
    assert setup_replay(tmp_path, "swiglu", reply)
    assert not setup_replay(tmp_path, "swiglu", reply.replace("return x", "return 1"))

def test_workload_inventory_shares_only_actual_pairs(tmp_path, monkeypatch):
    from qkbench.bench import inventory

    data = [mock_source(i, 14336, 0, 1) for i in (1, 2, 3)]
    def pair(task, second):
        case = CaptureCase(tmp_path, data[0], 0, 1, task)
        case.alternate = CaptureCase(tmp_path, data[second], 0, 1, task)
        case.purpose = "performance"
        return case

    cases = {GEMM: [pair(GEMM, 1)], SWIGLU: [pair(SWIGLU, 1)], KV4: []}
    monkeypatch.setattr(inventory, "select_suite", lambda root, task, split, t: (cases[task], {}))
    monkeypatch.setattr(inventory, "read_sources", lambda root: data)
    rows = inventory.inventory(tmp_path, "dev")
    assert [r["shared_with"] for r in rows] == ["T2-00", "T1-00"]
    assert [r["source"] for r in rows] == ["hybrid", "model"]
    cases[SWIGLU] = [pair(SWIGLU, 2)]
    assert all(not r["shared_with"] for r in inventory.inventory(tmp_path, "dev"))
    output = tmp_path / "inventory"
    inventory.export_inventory(tmp_path, output)
    csv = (output / "scenarios.csv").read_text()
    assert all(label not in csv for label in ("seed","sha256","document_id","source_id","request_id"))
    with pytest.raises(FileExistsError):
        inventory.export_inventory(tmp_path, output)
