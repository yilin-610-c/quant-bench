"""Build a portable, input-only corpus. Load it using the normal task evaluator."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
import torch

from .captured import LinearInput, Source, capture_cases, validate_sources
from .catalog import DecodeCase, GEMM, KV4, SWIGLU, digest
from .inputs import Fixtures, tensor_hash


class Projection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal["pre-rope-v1"] = "pre-rope-v1"
    source_id: str = Field(pattern=r"^[a-f0-9]{24}$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    text_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    token_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    layer: Literal[0]
    role: Literal["pre_rope_qkv"]
    split: Literal["dev", "holdout", "calibration", "validation"]
    tokens: int = Field(default=67, ge=67)
    kind: Literal["llama-qkv", "qserve-cpu", "qserve-cpu-v2", "qserve-native"]
    backend: str


def _local(root, name):
    path = (root / name).resolve()
    if path.parent != root.resolve():
        raise ValueError("expected a file inside the source directory")
    return path


def _ffn(path, r):
    if r.get("model_type") not in ("llama", "qwen2") or r["role"] != "ffn_output_projection_input":
        raise ValueError("requires paired SwiGLU projections")
    with np.load(_local(path, r["tensor_file"]), allow_pickle=False) as data:
        if set(data) != {"gate", "up", "x"}:
            raise ValueError("incomplete gate, up or observed down input")
        gate, up, observed = [torch.from_numpy(data[k]) for k in ("gate", "up", "x")]
    for a in (gate, up, observed):
        if list(a.shape) != r["shape"] or a.dtype != torch.float32 or not a.isfinite().all():
            raise ValueError("invalid FP32 capture")
    if gate.ndim != 2 or len(gate) != len(r["positions"]):
        raise ValueError("token count mismatch")
    # Validate the relation in the original model before rounding either input to FP16.
    torch.testing.assert_close(torch.nn.functional.silu(gate) * up, observed)
    x = torch.cat([gate, up], dim=1).half()
    Fixtures.swiglu(x)  # reject out-of-domain rows, never save the answer
    fields = dict(backend=r.get("backend"), version="paired-ffn-v1", sha256=tensor_hash(x), width=x.shape[1] // 2)
    record = Source(**fields, **{k: r[k] for k in Source.model_fields if k not in fields})
    record.validate_phase()
    return record, {"X": x}


def _linear(path, r):
    x = torch.from_numpy(np.load(_local(path, r["tensor_file"]), allow_pickle=False))
    if (x.shape != (len(r["positions"]), 4096) or x.dtype != torch.float32
            or list(x.shape) != r["shape"] or tensor_hash(x) != r["sha256"]):
        raise ValueError("invalid input to linear projection")
    x = x.half()
    if not x.isfinite().all() or (x.abs().amax(-1) == 0).any():
        raise ValueError("invalid A8 input")
    meta = {k:r[k] for k in LinearInput.model_fields if k in r}
    meta.update(version="linear-input-v1", width=4096, sha256=tensor_hash(x))
    return LinearInput(**meta), {"X": x}


def _qkv(path, r):
    data = np.load(_local(path, r["file"]), allow_pickle=False)
    x = torch.from_numpy(data)
    if (list(x.shape) != r["shape"] or x.ndim != 2 or x.shape[1] != 6144 or len(x) < 67 or x.dtype != torch.float16
            or not x.isfinite().all() or tensor_hash(x) != r["sha256"]):
        raise ValueError("projection mismatch")
    if r.get("model_revision", r["model"]) != r["model"]:
        raise ValueError("conflicting projection origin")
    kind = r.get("kind", "llama-qkv")
    if kind != "llama-qkv" and not all(r.get(k) for k in ("model_id", "backend", "token_sha256")):
        raise ValueError("missing QServe projection provenance")
    meta = Projection(tokens=len(x), source_id=digest([r["model"], kind, r["request_id"]])[:24],
                      model_id=r.get("model_id", "local/llama-3-8B"), model_revision=r["model"],
                      kind=kind, backend=r.get("backend", "legacy CPU FP32"),
                      text_sha256=r.get("text_sha256"), token_sha256=r.get("token_sha256"),
                      **{k: r[k] for k in ("document_id", "request_id", "sha256", "layer", "role", "split")})
    return meta, {"QKV": x.contiguous()}


def build_workloads(folders, out):
    """Expose the manifest last. The child process never needs the source directory."""
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows, seen, prefixes = [], set(), {}
    for path in folders:
        lines = (path / "manifest.jsonl").read_text().splitlines()
        if not lines:
            raise ValueError("empty source manifest")
        for line in lines:
            r = json.loads(line)
            if r["role"] == "pre_rope_qkv":
                meta, tensors = _qkv(path, r)
            else:
                meta, tensors = (_linear if r["role"] in ("qkv_proj_input","o_proj_input") else _ffn)(path, r)
                if "token_ids" in r:
                    if len(r["token_ids"]) != meta.positions[-1]+1:
                        raise ValueError("token history length mismatch")
                    key = (meta.model_revision, tuple(r["token_ids"][:32]))
                    if prefixes.setdefault(key, meta.split) != meta.split:
                        raise ValueError("same prefix crosses splits")
            if meta.source_id in seen:
                raise ValueError("duplicate capture")
            seen.add(meta.source_id)
            rows.append(meta)
            save_file(tensors, str(out / (meta.source_id + ".safetensors")))
    validate_sources(rows)
    stats = []
    for split in ("dev", "holdout", "calibration", "validation"):
        counts = Counter()
        for r in rows:
            if r.split != split:
                continue
            if isinstance(r, LinearInput):
                counts[r.role] += r.calls
            elif isinstance(r, Source):
                counts["swiglu"] += r.calls
                if r.compatible_down:
                    counts["hybrid_down"] += r.calls
            else:
                counts[r.kind + "_kv4_requests"] += 1
        if counts or split in ("dev", "holdout"):
            stats.append(dict(split=split, **counts))
    text = "".join(r.model_dump_json()+"\n" for r in rows)
    summary = dict(records=len(rows), manifest_digest=digest(text), coverage=stats)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (out / "manifest.jsonl").write_text(text)
    return summary


class ProjectionCase:
    purpose = "correctness"
    distribution = "kv4-pages"
    projection = None

    def __init__(self, root, records, template, histories=None, seed=None):
        self.root, self.records = root, records
        self.seed = template.seed if seed is None else seed
        # Keep the same request order, histories and page placement as the earlier replay.
        self.histories = list(histories) if histories is not None else [1, 32, 63, 64][:len(records)]
        self.axes = {"M": len(records), "P": 2 if histories is None else 1+(max(histories)+1)//64}
        self.case = DecodeCase.model_validate(dict(
            template.model_dump(exclude={"tolerance"}), uuid="projection-" + digest(
                [r.source_id for r in records])[:16], axes=self.axes, histories=self.histories, seed=self.seed,
            m_source="one sequence per request", weight_source="packed KV4 history",
            activation_source=records[0].kind + " pre-RoPE projections, reconstructed history"))

    def model_dump(self, **kwargs):
        return dict(self.case.model_dump(**kwargs), projection_sources=[r.model_dump() for r in self.records],
                    transform="rotate-history-k-and-pack-kv4", use="reconstructed-history")

    def make(self, fixtures):
        from .kv4 import fixture
        xs = []
        for r in self.records:
            payload = load_file(str(_local(self.root, r.source_id + ".safetensors")))
            x = payload["QKV"]
            if (set(payload) != {"QKV"} or x.shape != (r.tokens, 6144) or x.dtype != torch.float16
                    or not x.isfinite().all() or tensor_hash(x) != r.sha256):
                raise ValueError("projection mismatch")
            xs.append(x.numpy())
        return fixture(self.case, self.seed, xs)


def read_sources(root):
    text = (root / "manifest.jsonl").read_text()
    summary = json.loads((root / "summary.json").read_text())
    if digest(text) != summary["manifest_digest"]:
        raise ValueError("workload manifest mismatch")
    rows = []
    for line in text.splitlines():
        r = json.loads(line)
        cls = {"pre-rope-v1":Projection, "linear-input-v1":LinearInput}.get(r["version"], Source)
        rows.append(cls.model_validate(r))
    validate_sources(rows)
    return rows


def select(root, task, split, template, hybrid=False, performance=False):
    rows = read_sources(root)
    if task in (GEMM, SWIGLU):
        return capture_cases(root.resolve(), [r for r in rows if isinstance(r, Source)],
                             task, split, hybrid, performance)
    if task != KV4 or hybrid or performance:
        raise ValueError("KV4 supports diagnostic replay only")
    groups = defaultdict(list)
    for r in rows:
        if isinstance(r, Projection) and r.split == split:
            groups[r.kind, r.model_id, r.model_revision].append(r)
    cases = [ProjectionCase(root, group[i:i+4], template)
             for group in groups.values() for i in range(0, len(group), 4)]
    if not cases:
        raise ValueError("no compatible projections")
    return cases
