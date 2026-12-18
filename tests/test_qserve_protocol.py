"""Baseline provenance and guardrails for a full three-task evaluation."""
import json
from copy import deepcopy

import pytest

from qkbench.agent.qserve.study import BASES, TASKS, eligible, load_anchors, summarize
from qkbench.bench.catalog import CATALOG, read_task
from qkbench.bench.checker import Policy
from qkbench.bench.suite import stress_specs, timed_scenarios
from qkbench.bench.catalog import KV4, digest
from qkbench.bench.collect import snapshot
from qkbench.bench.kv4_baseline import DIGESTS, HERE, adapt
from qkbench.bench.solution import official_solution


def _anchors(name, split="holdout"):
    task = TASKS[name]
    directory = CATALOG / ("qserve_" + name)
    base = dict(task=task, split=split, version=1, solution_digest=BASES[task],
                status="passed", suite=dict(version="corpus-2", split=split, corpus="data", protocol="plan"),
                policy=Policy.model_validate_json((directory / "policy.json").read_text()).model_dump(exclude_none=True),
                commit="clean", definition_digest=digest(read_task(directory)[0].model_dump(mode="json")),
                timer_version="default-stream-v1", environment={}, dirty=False)
    workloads = list(stress_specs(task))
    for spec in timed_scenarios(task):
        axes = {k: v for k, v in spec.items() if k in ("M", "K", "N", "I")}
        proj = spec.get("projection")
        role = proj + "_input" if proj in ("o_proj", "qkv_proj") else "ffn_output_projection_input"
        data = dict(source=dict(layer=spec.get("layer", 0), width=spec.get("I", spec.get("K")),
                                role=role, split=split), positions=list(range(spec["M"])))
        workloads.append(dict(data, purpose="performance", axes=axes, projection=proj, input_change=data))
    anchors = []
    for i, w in enumerate(workloads):
        axes, m = w["axes"], w["axes"]["M"]
        if name == "gemm":
            outputs = dict(Y=dict(elements=m*axes["N"], passed=True, matched_ratio=1., max_abs=0.))
        else:
            outputs = dict(codes=dict(elements=m*axes["I"], passed=True, outside=0),
                           scales=dict(elements=m, passed=True, outside=0))
        timed = w["purpose"] == "performance"
        anchors.append(dict(base, effective_seed=i, workload=deepcopy(w), case_digest=digest([w, i]),
                            role=w["purpose"], checks=[deepcopy(outputs) for _ in range(6 if timed else 4)],
                            performance={"latency": {"cold_l2": {"median_us": 4}}} if timed else None))
    return anchors


@pytest.mark.parametrize("name,extra", [("gemm", 7), ("swiglu", 3)])
def test_check_every_case_before_ranking(name, extra):
    anchors = _anchors(name)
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

@pytest.mark.parametrize("name", ["gemm", "swiglu"])
def test_passed_label_cannot_override_evidence_or_policy(name):
    anchors = _anchors(name)
    for key in anchors[0]["checks"][0]:
        for kind in ("empty", "short", "missing", "failed", "metric"):
            rows = deepcopy(anchors)
            r = rows[0]
            check = r["checks"][0]
            if kind == "empty":
                r["checks"] = []
            elif kind == "short":
                r["checks"].pop()
            elif kind == "missing":
                del check[key]
            elif kind == "failed":
                check[key]["passed"] = False
            else:
                check[key]["max_abs" if name == "gemm" else "outside"] = 1
            assert not eligible(r)
            with pytest.raises(ValueError):
                summarize(name, rows, anchors, "holdout")
    for a in anchors:
        a["policy"] = {"method": "unregistered"}
    with pytest.raises(ValueError, match="policy"):
        summarize(name, anchors, anchors, "holdout")


@pytest.mark.parametrize("name", ["gemm", "swiglu"])
def test_substituted_case_has_correct_count_and_unique_digest(name):
    rows = _anchors(name)
    r = rows[-1]
    r["workload"] = deepcopy(rows[-2]["workload"])
    r["case_digest"] = digest([r["workload"], r["effective_seed"]])
    r["checks"] = rows[-2]["checks"]
    assert len({x["case_digest"] for x in rows}) == len(rows)
    with pytest.raises(ValueError, match="unexpected"):
        summarize(name, rows, rows, "holdout")


def test_wrong_swiglu_layer():
    rows = _anchors("swiglu")
    r = rows[-1]
    r["workload"]["source"]["layer"] = 0
    r["case_digest"] = digest([r["workload"], r["effective_seed"]])
    with pytest.raises(ValueError, match="source"):
        summarize("swiglu", rows, rows, "holdout")


def test_preflight_across_splits(tmp_path):
    folder = tmp_path / "anchors"
    folder.mkdir()

    def write(split, rows):
        path = folder / f"gemm-official-{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    write("dev", _anchors("gemm", "dev"))
    write("holdout", _anchors("gemm"))
    assert len(load_anchors(tmp_path, "gemm")) == 2
    for key in ("commit", "definition_digest", "policy", "timer_version", "corpus", "protocol"):
        rows = _anchors("gemm")
        for r in rows:
            dest = r["suite"] if key in ("corpus", "protocol") else r
            dest[key] = "different"
        write("holdout", rows)
        with pytest.raises(ValueError):
            load_anchors(tmp_path, "gemm")
