"""Opt-in paired FFN captures for diagnostic replay. No source data in problem bundles."""
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file

from .catalog import GEMM, SWIGLU
from .inputs import a8, tensor_hash


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal["paired-ffn-v1"]
    source_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,110}$")
    text_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    backend: str | None = None
    document_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    layer: int = Field(ge=0)
    role: Literal["ffn_output_projection_input"]
    split: Literal["dev", "holdout"]
    phase: Literal["prefill", "decode"]
    teacher_forced: bool
    positions: list[int] = Field(min_length=1)
    width: int = Field(gt=0)

    @property
    def calls(self):
        return len(self.positions) if self.phase == "decode" else 1

    @property
    def compatible_down(self):
        return self.model_id == "local/llama-3-8B" and self.layer == 0 and self.width == 14336

    def validate_phase(self):
        p = self.positions
        if p[0] < 0 or p != list(range(p[0], p[0]+len(p))) or self.teacher_forced != (self.phase == "decode"):
            raise ValueError("inconsistent positions or capture phase")


class LinearInput(Source):
    version: Literal["linear-input-v1"]
    role: Literal["qkv_proj_input", "o_proj_input"]
    model_id: Literal["local/llama-3-8B"]
    width: Literal[4096]
    layer: Literal[0]


class CaptureCase:
    purpose = "correctness"
    seed = 0  # fixed data; never re-sampled
    distribution = "paired-ffn"
    alternate = None

    def __init__(self, root, meta, begin, end, task):
        self.root, self.meta, self.span = root, meta, slice(begin, end)
        self.projection = "down_proj" if task == GEMM else None
        if isinstance(meta, LinearInput):
            if task != GEMM:
                raise ValueError("linear input requires GEMM")
            self.projection = meta.role.removesuffix("_input")
        n = 6144 if self.projection == "qkv_proj" else 4096
        self.axes = (dict(M=end-begin, K=meta.width, N=n) if self.projection
                     else dict(M=end-begin, I=meta.width))

    def model_dump(self, **_):
        extra = {}
        if self.alternate:
            other = self.alternate
            extra["input_change"] = dict(source=other.meta.model_dump(), positions=other.meta.positions[other.span])
        if isinstance(self.meta, LinearInput):
            extra["transform"] = "fp16-row-a8-to-g128"
        else:
            extra["transform"] = "trusted-swiglu-a8-to-g128" if self.projection else "paired-fp16"
        return dict(**extra, source=self.meta.model_dump(exclude_none=True), axes=self.axes, purpose=self.purpose,
                    positions=self.meta.positions[self.span], projection=self.projection,
                    use="hybrid-coverage" if self.projection else "captured-coverage")

    def make(self, fixtures):
        path = (self.root / (self.meta.source_id + ".safetensors")).resolve()
        if path.parent != self.root:
            raise ValueError("source outside corpus")
        tensors = load_file(str(path))
        x = tensors["X"]
        linear = isinstance(self.meta, LinearInput)
        width = self.meta.width if linear else 2*self.meta.width
        if (set(tensors) != {"X"} or x.dtype != torch.float16
                or list(x.shape) != [len(self.meta.positions), width]
                or tensor_hash(x) != self.meta.sha256):
            raise ValueError("paired capture mismatch")
        if linear:
            args, gold = None, a8(x[self.span])
        else:
            args, gold = fixtures.swiglu(x[self.span].clone())
        if not self.projection:
            return args, gold
        packed, w = fixtures.real(self)
        if w.shape != (self.axes["N"], self.axes["K"]):
            raise ValueError("unexpected layer-0 projection")
        return fixtures.gemm(*gold, packed, w)


def validate_sources(rows):
    seen, groups = set(), {}
    for meta in rows:
        if isinstance(meta, Source):
            meta.validate_phase()
        if meta.source_id in seen:
            raise ValueError("duplicate capture")
        seen.add(meta.source_id)
        for key in ("request_id", "text_sha256", "document_id", "sha256", "token_sha256"):
            v = getattr(meta, key, None)
            if v and groups.setdefault((key, v), meta.split) != meta.split:
                raise ValueError("source crosses splits")


def capture_cases(root, rows, task, split, hybrid=False, performance=False):
    if task not in (GEMM, SWIGLU) or hybrid != (task == GEMM) or split not in ("dev", "holdout"):
        raise ValueError("select one split; GEMM alone requires explicit hybrid pairing")
    result = []
    for meta in rows:
        if isinstance(meta, LinearInput) or meta.split != split or (hybrid and not meta.compatible_down):
            continue
        stride = len(meta.positions) // meta.calls
        result.extend(CaptureCase(root, meta, i, i+stride, task)
                      for i in range(0, len(meta.positions), stride))
    if not result:
        raise ValueError("no compatible captures")
    if performance:
        # Preserve the original post-timing input-change check with a second document.
        groups = {}
        for case in result:
            r = case.meta
            key = (r.model_id, r.model_revision, r.layer, r.width, r.phase, tuple(r.positions[case.span]))
            groups.setdefault(key, []).append(case)
        for group in groups.values():
            for case in group:
                candidates = (c for c in group if c.meta.document_id != case.meta.document_id
                              and c.meta.text_sha256 != case.meta.text_sha256
                              and c.meta.sha256 != case.meta.sha256)
                case.alternate = next(candidates, None)
                if case.alternate is None:
                    raise ValueError("timing requires a distinct second document for each captured shape")
                case.purpose = "performance"
    return result


def read_captures(manifest: Path, task, split, hybrid=False):
    rows = [Source.model_validate_json(line) for line in manifest.read_text().splitlines()]
    validate_sources(rows)
    return capture_cases(manifest.resolve().parent, rows, task, split, hybrid)
