"""Output policies. Metrics are calculated in the evaluator, outside candidate timing."""

from typing import Literal
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    version: int = Field(ge=1)
    method: Literal["exact", "sol", "aggregate", "ulp", "swiglu-envelope-v1", "kv4-joint-v1"]
    atol: float = Field(default=0, ge=0, allow_inf_nan=False)
    rtol: float = Field(default=0, ge=0, allow_inf_nan=False)
    matched_ratio: float = Field(default=1, ge=0, le=1)
    max_error_cap: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    min_cosine: float | None = Field(default=None, ge=-1, le=1)
    max_relative_l1: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_rmse: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def aggregate_bounds(self):
        if self.method == "kv4-joint-v1" and (
            (self.id, self.version, self.atol, self.rtol, self.matched_ratio) != ("kv4-joint", 1, 0.002, 0.001, 1)
            or any(v is not None for v in (self.max_error_cap, self.min_cosine, self.max_relative_l1, self.max_rmse))
        ):
            raise ValueError("KV4 joint v1 requires its fixed per-element tolerances")
        if self.method == "aggregate" and None in (self.min_cosine, self.max_relative_l1, self.max_rmse):
            raise ValueError("aggregate policy requires three explicit bounds")
        return self


def check(x, ref, p, bounds=None):
    if p.method == "kv4-joint-v1":
        raise ValueError("KV4 requires joint output and cache checks")
    if x.shape != ref.shape or x.dtype != ref.dtype:
        return {"passed": False, "reason": "shape/dtype mismatch"}
    if not x.isfinite().all() or not ref.isfinite().all():
        return {"passed": False, "reason": "nonfinite output"}
    a, b = x.double().flatten(), ref.double().flatten()
    delta = (a - b).abs()
    norms = [v.norm().item() for v in (a, b)]
    if min(norms) < 1e-12:
        cosine = float(max(norms) < 1e-12)
    else:
        cosine = max(-1.0, min(1.0, float(torch.dot(a, b) / (norms[0] * norms[1]))))
    ratio = float((delta <= p.atol + p.rtol * b.abs()).double().mean())
    max_abs = float(delta.max())
    l1 = float(delta.sum() / b.abs().sum().clamp_min(1e-12))
    rmse = float(delta.square().mean().sqrt())
    different = int((x != ref).sum())
    ulp = None
    if x.dtype == torch.float16:

        def ordered(t):
            bits = t.contiguous().view(torch.int16).int()
            return torch.where(bits < 0, -32768 - bits, bits)

        ulp = int((ordered(x) - ordered(ref)).abs().max())
    if p.method == "swiglu-envelope-v1":
        if bounds is None:
            raise ValueError("SwiGLU checker requires per-output bounds")
        lo, hi = bounds
        if ((lo > ref) | (hi < ref)).any():
            raise ValueError("reference outside arithmetic envelope")
        outside = int(((x < lo) | (x > hi)).sum())
        return dict(passed=outside == 0, different=different, elements=x.numel(), max_abs=max_abs,
                    max_ulp=ulp, outside=outside, ambiguous=int((lo != hi).sum()))
    if p.method == "sol":
        passed = ratio >= p.matched_ratio and (p.max_error_cap is None or max_abs <= p.max_error_cap)
    elif p.method == "aggregate":
        passed = cosine >= p.min_cosine and l1 <= p.max_relative_l1 and rmse <= p.max_rmse
    elif p.method == "ulp":
        passed = ulp is not None and ulp <= 1
    else:
        passed = different == 0
    return dict(
        passed=passed,
        different=different,
        elements=x.numel(),
        max_abs=max_abs,
        matched_ratio=ratio,
        cosine=cosine,
        relative_l1=l1,
        rmse=rmse,
        max_ulp=ulp,
    )
