"""Baseline provenance and guardrails for a full three-task evaluation."""
import json
from copy import deepcopy

import pytest

from qkbench.agent.qserve.study import BASES, TASKS, summarize
from qkbench.bench.catalog import KV4, digest
from qkbench.bench.collect import snapshot
from qkbench.bench.kv4_baseline import DIGESTS, HERE, adapt
from qkbench.bench.solution import official_solution


@pytest.mark.parametrize("name,extra", [("gemm", 7), ("swiglu", 3)])
def test_check_every_case_before_ranking(name, extra):
    task = TASKS[name]
    base = dict(task=task, split="holdout", version=1, solution_digest=BASES[task],
                status="passed", suite={"version": "corpus-2", "split": "holdout"}, policy={"method": "test"},
                commit="clean", definition_digest="def", timer_version="default-stream-v1",
                environment={}, dirty=False)
    perf = {"latency": {"cold_l2": {"median_us": 4}}}
    anchors = []
    for i in range(extra + 9):
        role = "correctness" if i < extra else "performance"
        workload = dict(purpose=role)
        anchors.append(dict(base, effective_seed=i, workload=workload, case_digest=digest([workload, i]),
                            role=role, performance=None if i < extra else perf))
    rows = [dict(r, solution_digest="candidate") for r in anchors]
    assert summarize(name, rows, anchors, "holdout")["formal"]
    with pytest.raises(ValueError):
        summarize(name, rows[extra:], anchors[extra:], "holdout")
    for key in ("policy", "definition_digest", "suite", "timer_version", "version",
                "role", "case_digest", "commit", "effective_seed", "workload"):
        broken = deepcopy(rows)
        broken[1][key] = "wrong"
        with pytest.raises(ValueError):
            summarize(name, broken, anchors, "holdout")
    anchors[0]["status"] = "failed"
    with pytest.raises(ValueError):
        summarize(name, rows, anchors, "holdout")


def test_adapter_preserves_original_and_rejects_double_wrapping():
    assert BASES[KV4] == DIGESTS["gpu-v1"] != DIGESTS["original"]
    binding = (HERE.parent / "kv4_binding.inc").read_text()
    text = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + binding
    old = {"sources": [{"path": "fused_attention.cpp", "content": text}],
           "spec": {"destination_passing_style": True}}
    new = adapt(old)
    assert old["sources"][0]["content"] == text and len(old["sources"]) == 1
    assert new["spec"]["destination_passing_style"] is False
    assert new["sources"][-1]["path"] == "prepare_pages.cu"
    assert "launch_prepare_kv4" in new["sources"][0]["content"]
    assert ".item<" not in new["sources"][0]["content"]
    with pytest.raises(ValueError):
        adapt(new)
    with pytest.raises(ValueError):
        official_solution(None, "gemm", adapter="gpu-v1")


def test_logical_input_name_is_independent_of_checkpoint_folder(tmp_path):
    cfg = dict(model_type="llama", hidden_size=4096, intermediate_size=14336,
               num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=32)
    def checkpoint(directory, name=None):
        path = tmp_path / directory
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps(cfg))
        for file in ("tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            (path / file).write_bytes(b"test")
        return snapshot(path, "ffn", name)

    saved = checkpoint("llama-3-8B")
    assert saved == checkpoint("Meta-Llama-3-8B")
    assert saved == checkpoint("models--meta-llama--Meta-Llama-3-8B/snapshots/abc")
    assert saved == checkpoint("download", "meta-llama/Meta-Llama-3-8B")
    assert saved != checkpoint("Meta-Llama-3-8B-Instruct")
    (tmp_path / "download/model.safetensors").write_bytes(b"changed")
    newer = snapshot(tmp_path / "download", "ffn", saved["model_id"])
    assert newer["model_revision"] != saved["model_revision"]
    cfg["hidden_size"] = 128
    with pytest.raises(ValueError):
        checkpoint("incorrect", saved["model_id"])
