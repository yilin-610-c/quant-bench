import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qkbench.bench.catalog import CATALOG, KV4, SWIGLU, GEMM, read_task
from qkbench.bench.collect import ffn, requests
from qkbench.bench.inputs import Fixtures, tensor_hash
from qkbench.bench.projection import reconstructed, unpack_channel
from qkbench.bench.workloads import build_workloads, select


def test_unpack_per_channel_and_zero_correction():
    # Forward packing from the documented channel/column grouping, with distinct nibbles.
    codes = torch.randint(16, (64, 64), generator=torch.Generator().manual_seed(28)).byte()
    tmp = codes.reshape(2, 2, 2, 8, 2, 2, 4, 4).permute(0, 4, 3, 6, 5, 2, 7, 1)
    packed = (tmp[..., 0] | tmp[..., 1] << 4).reshape(64, 32).view(torch.int8)
    assert torch.equal(unpack_channel(packed), codes)
    # mean=1, sqrt(E[x^2]+eps)=2. Gamma gives [-.5, 1] and a row sum of 16.
    x = torch.tensor([0., 2.], dtype=torch.float16).repeat(3, 32)
    norm = torch.tensor([1., 2.], dtype=torch.float16).repeat(32)
    w, z = torch.full_like(norm, .25), torch.full_like(norm, .5)
    y = reconstructed(x, norm, 2, packed, w, z)
    dot = 127 * codes[:, 1::2].sum(1) - 64 * codes[:, ::2].sum(1)
    target = (dot.float() * .25 * torch.tensor(1/127).half().float() - 8).half()
    assert torch.equal(y, target.expand_as(y))
    assert not reconstructed(torch.ones_like(x), norm, 0, packed, w, z).any()


def test_capture_hooks_track_the_same_forward_and_are_removed():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="llama", hidden_act="silu")
            self.proj = torch.nn.ModuleDict({p+"_proj": torch.nn.Identity() for p in ("gate", "up", "down")})
            self.layers = [SimpleNamespace(mlp=self.proj)]

        def forward(self, input_ids, past_key_values, **kw):
            x = input_ids.float().unsqueeze(-1)
            self.proj.down_proj(torch.nn.functional.silu(self.proj.gate_proj(x))*self.proj.up_proj(x+3))
            return SimpleNamespace(past_key_values=1)

    model = Model().eval()
    records = list(ffn(model, [0], [2, 3, 4, 5], 2))
    assert [r[1] for r in records] == [[0, 1], [2, 3]]
    assert records[1][2]["up"].tolist() == [[7.], [8.]]
    assert not model.proj.gate_proj._forward_hooks and not model.proj.down_proj._forward_pre_hooks


def test_prefix_leak(tmp_path):
    path = tmp_path / "articles"
    path.write_text('{"document_id":"a","request_id":"a","text":"one","split":"dev"}\n'
                    '{"document_id":"b","request_id":"b","text":"two","split":"holdout"}')
    with pytest.raises(ValueError, match="crosses splits"):
        requests(path, lambda *a, **kw: dict(input_ids=[1, 2, 3]), 3, 2)


def raw(root, num, split="dev", bad_pair=False):
    doc = str(num)
    r = dict(request_id=doc, document_id=doc, model_id="local/Qwen2.5-3B-Instruct",
             model_revision="rev", model_type="qwen2", split=split, text_sha256=doc*64, layer=0,
             phase="prefill", teacher_forced=False, positions=[0, 1], shape=[2, 4], token_ids=[1, num],
             source_id=doc, tensor_file=doc+".npz", role="ffn_output_projection_input")
    g = torch.arange(1, 9).reshape(2, 4).float() + num
    np.savez(root/r["tensor_file"], gate=g.numpy(), up=g.numpy(),
             x=(torch.nn.functional.silu(g)*g + int(bad_pair)).numpy())
    with (root/"manifest.jsonl").open("a") as f:
        print(json.dumps(r), file=f)


def qkv(root, num, split="dev", kind="llama-qkv"):
    x = torch.randn((67, 6144), generator=torch.Generator().manual_seed(num)).half()
    r = dict(document_id=str(num), request_id=str(num), split=split, model="rev2", model_id="llama",
             shape=list(x.shape), sha256=tensor_hash(x), file=f"{num}.npy", layer=0, role="pre_rope_qkv",
             kind=kind, token_sha256=str(num)*64, backend=kind)
    np.save(root/r["file"], x.numpy())
    with (root/"manifest.jsonl").open("a") as f:
        print(json.dumps(r), file=f)


def test_portable_corpus_and_timing_pair(tmp_path):
    out = tmp_path/"data"
    raw(tmp_path, 1)
    raw(tmp_path, 2)
    raw(tmp_path, 3, split="holdout")
    stats = build_workloads([tmp_path], out)
    assert stats["coverage"][0] == {"split":"dev", "swiglu":2}
    assert "token_ids" not in (out/"manifest.jsonl").read_text()
    cases = select(out, SWIGLU, "dev", None, performance=True)
    assert len(cases) == 2 and cases[0].alternate is cases[1]
    assert cases[0].model_dump()["input_change"]["source"]["document_id"] == "2"
    assert cases[0].purpose == "performance" and cases[0].make(Fixtures(out))[0][0].shape == (2, 8)
    with pytest.raises(ValueError, match="second document"):
        select(out, SWIGLU, "holdout", None, performance=True)
    with pytest.raises(ValueError, match="no compatible"):
        select(out, GEMM, "dev", None, hybrid=True)
    with pytest.raises(FileExistsError):
        build_workloads([tmp_path], out)
    (out/"manifest.jsonl").write_text("")
    with pytest.raises(ValueError, match="manifest mismatch"):
        select(out, SWIGLU, "dev", None)


def test_bad_pair_not_published(tmp_path):
    raw(tmp_path, 1, bad_pair=True)
    with pytest.raises(AssertionError):
        build_workloads([tmp_path], tmp_path/"data")
    assert not (tmp_path/"data/manifest.jsonl").exists()


def test_two_projection_sources_same_task(tmp_path):
    qkv(tmp_path, 1)
    qkv(tmp_path, 2, kind="qserve-cpu")
    out = tmp_path/"data"
    build_workloads([tmp_path], out)
    _, cases = read_task(CATALOG/"qserve_kv4")
    splits = select(out, KV4, "dev", cases[0])
    assert len(splits) == 2
    assert splits[1].model_dump()["projection_sources"][0]["kind"] == "qserve-cpu"
    for item in splits:
        args, gold = item.make(Fixtures(out))
        assert args[0].shape == (1, 6144) and gold.y.shape == (1, 32, 128)
    with pytest.raises(ValueError, match="diagnostic"):
        select(out, KV4, "dev", cases[0], performance=True)


def test_reject_cross_task_leak(tmp_path):
    raw(tmp_path, 1)
    qkv(tmp_path, 1, "holdout")
    with pytest.raises(ValueError, match="crosses splits"):
        build_workloads([tmp_path], tmp_path/"data")


def test_cli_reference_and_timing_change(tmp_path, monkeypatch):
    """Exercise staging and post-measurement replay without fabricating GPU measurements."""
    import shutil
    import sys
    from qkbench.bench import evaluate as ev
    from qkbench.bench.__main__ import main
    from qkbench.bench.solution import Runner
    out = tmp_path/"data"
    raw(tmp_path, 1)
    raw(tmp_path, 2)
    build_workloads([tmp_path], out)
    cli = ["bench", "evaluate", "--task", str(CATALOG/"qserve_swiglu"), "--workloads", str(out),
           "--split", "dev", "--check-reference", "--out", str(tmp_path/"smoke")]
    monkeypatch.setattr(sys, "argv", cli)
    main()
    rows = [json.loads(line) for line in (tmp_path/"smoke").read_text().splitlines()]
    assert len(rows) == 2 and all(r["status"] == "passed" and not r["scored"] for r in rows)
    for option in ("--fresh-seeds", "--hybrid-down", "--set=performance"):
        monkeypatch.setattr(sys, "argv", cli+[option])
        with pytest.raises((SystemExit, ValueError)):
            main()

    class CPUStage(Runner):
        def __init__(self, solution, device):
            super().__init__(solution, "cpu")

        def rpc(self, action, **kwargs):
            if action == "build":
                super().rpc(action, **kwargs)
                return {}  # No driver lookup.
            if action == "measure":
                for cache in ("cold_l2", "warm"):
                    shutil.copy(self.directory/"result0.safetensors", self.directory/f"measured-{cache}.safetensors")
                return {"latency": {}}
            return super().rpc(action, **kwargs)
    monkeypatch.setattr(ev, "Runner", CPUStage)
    folder = CATALOG/"qserve_swiglu"
    definition, _ = read_task(folder)
    from qkbench.bench.checker import Policy
    from qkbench.bench.solution import Solution
    policy = Policy.model_validate_json((folder/"policy.json").read_text())
    sol = Solution(name="test", definition=SWIGLU, author="test", sources=[
        dict(path="ref.py", content=definition.reference)], spec=dict(languages=["pytorch"],
        target_hardware=["LOCAL"], entry_point="ref.py::run", destination_passing_style=False))
    cases = select(out, SWIGLU, "dev", None, performance=True)
    assert ev.evaluate(definition, cases, sol, policy, out, tmp_path/"staging", "cuda")
    for line in (tmp_path/"staging").read_text().splitlines():
        row = json.loads(line)
        assert row["activation_digest"] != row["alternate_digest"] and len(row["checks"]) == 6


def test_qserve_fp16_thread_subtotals():
    # One of the 1024 threads sees [1, 2^-12, -1, 0]. Its second addition
    # rounds to FP16 before cancellation. A direct FP32 sum would retain 2^-12.
    x = torch.tensor([1., -1.], dtype=torch.float16).repeat(1, 2048)
    gamma = torch.zeros_like(x[0])
    gamma[0], gamma[1024], gamma[2048] = 1, 2**-12, -1
    packed = torch.zeros(32, 2048, dtype=torch.int8)
    y = reconstructed(x, gamma, 0, packed, torch.ones(32), torch.ones(32))
    assert not y.any()


def test_same_request_separates_qserve_projection_versions(tmp_path):
    versions = ["qserve-cpu", "qserve-cpu-v2", "qserve-native"]
    roots = []
    for kind in versions:
        root = tmp_path / kind
        root.mkdir()
        qkv(root, 1, kind=kind)
        roots.append(root)
    corpus = tmp_path / "corpus"
    build_workloads(roots, corpus)
    _, templates = read_task(CATALOG / "qserve_kv4")
    groups = select(corpus, KV4, "dev", templates[0])
    assert [case.records[0].kind for case in groups] == versions
    assert len({case.records[0].source_id for case in groups}) == len(versions)
