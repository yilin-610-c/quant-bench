import json

import pytest
import torch
from safetensors.torch import save_file

from qkbench.bench.captured import read_captures
from qkbench.bench.catalog import GEMM, SWIGLU
from qkbench.bench.inputs import Fixtures, tensor_hash


def record(root, **fields):
    x = torch.arange(1, 33).half().view(4, 8)
    r = dict(version="paired-ffn-v1", source_id="case", text_sha256="b"*64,
             sha256=tensor_hash(x), model_id="tiny", model_revision="abc", layer=0,
             document_id="d", request_id="r", role="ffn_output_projection_input",
             phase="decode", split="dev", teacher_forced=True, positions=list(range(32, 36)), width=4)
    r.update(fields)
    save_file({"X": x}, str(root / (r["source_id"]+".safetensors")))
    with (root / "manifest").open("a") as f:
        print(json.dumps(r), file=f)
    return root / "manifest"


def test_capture_decode(tmp_path):
    cases = read_captures(record(tmp_path), SWIGLU, "dev")
    assert len(cases) == 4 and cases[1].axes == {"M": 1, "I": 4}
    assert cases[1].model_dump()["positions"] == [33]
    fixture = Fixtures(tmp_path)
    actual, target = cases[1].make(fixture)
    assert actual[0].tolist() == [[9, 10, 11, 12, 13, 14, 15, 16]]
    assert target[0].dtype == torch.int8 and target[1].shape == (1,)


def test_capture_prefill_and_explicit_hybrid(tmp_path):
    p = record(tmp_path, phase="prefill", teacher_forced=False, positions=list(range(4)))
    cases = read_captures(p, SWIGLU, "dev")
    assert len(cases) == 1 and cases[0].axes["M"] == 4
    with pytest.raises(ValueError, match="explicit hybrid"):
        read_captures(p, GEMM, "dev")
    with pytest.raises(ValueError, match="no compatible"):
        read_captures(p, GEMM, "dev", True)
    with pytest.raises(ValueError, match="no compatible"):
        read_captures(p, SWIGLU, "holdout")


def test_hybrid_filters_foreign_model_even_at_same_width(tmp_path):
    record(tmp_path, width=14336, model_id="local/llama-3-8B")
    p = record(tmp_path, width=14336, model_id="other", source_id="other")
    cases = read_captures(p, GEMM, "dev", True)
    assert len(cases) == 4 and cases[0].model_dump()["use"] == "hybrid-coverage"


def test_capture_hash(tmp_path):
    cases = read_captures(record(tmp_path,sha256="a"*64), SWIGLU, "dev")
    with pytest.raises(ValueError, match="mismatch"):
        cases[0].make(Fixtures(tmp_path))


def test_capture_split_reuse(tmp_path):
    record(tmp_path)
    p = record(tmp_path, source_id="another", split="holdout")
    with pytest.raises(ValueError, match="crosses splits"):
        read_captures(p, SWIGLU, "dev")


@pytest.mark.parametrize("change", [dict(positions=[4,6,8,10]),dict(teacher_forced=False),
                                    dict(role="attn_input"),dict(token_ids=[2,3])])
def test_bad_source(tmp_path, change):
    with pytest.raises(ValueError):
        read_captures(record(tmp_path, **change), SWIGLU, "dev")
