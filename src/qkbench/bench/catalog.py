"""Public problem schema and the small workload extension used by this benchmark."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from .sol.definition import Definition
from .sol.workload import Workload, SafetensorsInput

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "benchmark"
GEMM = "qserve_w4a8_g128_gemm"
SWIGLU = "qserve_swiglu_dynamic_a8"
KV4 = "qserve_kv4_decode"
TASKS = {KV4: "qserve_kv4", GEMM: "qserve_gemm", SWIGLU: "qserve_swiglu"}


class Generated(BaseModel):
    type: Literal["generated"]


class Case(Workload):
    model_config = ConfigDict(extra="forbid")
    inputs: dict[str, Generated | SafetensorsInput]
    purpose: Literal["correctness", "performance"]
    seed: int = Field(ge=0)
    distribution: Literal["integer", "gaussian", "heavy-tailed", "outlier-rich", "fixed-channel"]
    projection: Literal["o_proj", "qkv_proj", "down_proj"] | None = None
    weight_profile: Literal["progressive", "qkv-multiscale", "abi-witness"] | None = None
    shape_source: str
    m_source: str
    weight_source: str
    activation_source: str

    @model_validator(mode="before")
    @classmethod
    def explicit_policy(cls, data):
        if isinstance(data, dict) and "tolerance" in data:
            raise ValueError("select a versioned policy via policy.json or --policy")
        return data


class DecodeCase(Case):
    distribution: Literal["kv4-pages"]
    purpose: Literal["correctness"]
    histories: list[int] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def validate_pages(self):
        p = self.axes.get("P", 0)
        if (not 1 <= p <= 3 or self.axes.get("M") != len(self.histories)
                or any(n < 0 or n+1 >= p*64 for n in self.histories)
                or self.projection or self.weight_profile):
            raise ValueError("invalid KV4 history, batch or page capacity")
        return self


# The public inventory describes the data. Retain the existing generator ID and
# provenance internally so loading an exported workload reproduces the same case.
PUBLIC_CASE_LABELS = {
    "weight_profile": ("abi-witness", "packed-integer"),
    "weight_source": ("directed synthetic ABI boundary", "synthetic packed integers"),
}


def public_case_json(case):
    row = case.model_dump(mode="json", exclude={"tolerance"})
    for field, (internal, public) in PUBLIC_CASE_LABELS.items():
        if row.get(field) == internal:
            row[field] = public
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def _read_case(line):
    row = json.loads(line)
    for field, (internal, public) in PUBLIC_CASE_LABELS.items():
        if row.get(field) == public:
            row[field] = internal
    return Case.model_validate(row)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_task(directory):
    definition = Definition.model_validate_json((directory / "definition.json").read_text())
    cases = [
        DecodeCase.model_validate_json(line) if definition.name == KV4 else _read_case(line)
        for line in (directory / "workload.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if len({case.uuid for case in cases}) != len(cases):
        raise ValueError("duplicate workload ID")
    for case in cases:
        if set(case.axes) != set(definition.var_axes) or set(case.inputs) != set(definition.inputs):
            raise ValueError(f"{case.uuid}: axes or inputs disagree with definition")
        if definition.name == GEMM:
            m, n, k = (case.axes[key] for key in ("M", "N", "K"))
            if not (
                1 <= m <= 4096 and 64 <= n <= 32768 and n % 64 == 0 and 256 <= k <= 32768 and k % 128 == 0
            ):
                raise ValueError("shape outside G128 domain")
        elif definition.name == SWIGLU:
            if min(case.axes.values()) < 1 or case.distribution == "integer":
                raise ValueError("expected positive axes and FP16 activation")
        elif definition.name == KV4:
            if (list(definition.inputs) != ["QKV", "PageIds", "History", "Cache"]
                    or list(definition.outputs) != ["Y"]):
                raise ValueError("unexpected KV4 interface")
        else:
            raise ValueError(f"unregistered task {definition.name}")
        if case.weight_profile and (case.projection or definition.name != GEMM or case.purpose != "correctness"):
            raise ValueError("synthetic weight profile requires a GEMM correctness case")
        tensor_keys = {name for name, spec in case.inputs.items() if spec.type == "safetensors"}
        required = {"qweight", "s2_scales", "s2_zeros", "s1_scales"} if case.projection else set()
        if tensor_keys != required:
            raise ValueError("invalid checkpoint input mapping")
    return definition, cases
