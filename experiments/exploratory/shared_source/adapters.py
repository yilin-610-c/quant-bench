"""CPU-only workload adapters. Keep evaluator data out of candidate inputs."""
import os
from pathlib import Path
from functools import lru_cache
import runpy
import sys
import numpy as np
import torch

ROOT = Path(os.environ.get("R4", str(Path(__file__).resolve().parents[3]))).resolve()
sys.path.insert(0, str(ROOT / "src"))
from qkbench.bench.catalog import CATALOG, read_task
from qkbench.bench.inputs import Fixtures, FIELDS
from qkbench.bench.swiglu import output_bounds
from qkbench.bench.checker import check, Policy
from qkbench.tasks.fp8_quant import oracle as fp8_oracle, reference as fp8_ref
from qkbench.tasks.c1c2 import reference as c2_ref, oracle as c2_oracle

if CATALOG.resolve() != ROOT / "benchmark":
    raise RuntimeError("Unexpected qkbench checkout")
FIXTURES = Fixtures(Path(os.environ.get("WEIGHTS", ROOT / "artifacts/weights")))
FUNCTION = {k: runpy.run_path(str(ROOT/"examples"/"quantbench"/k/"reference.py"))["run"]
            for k in ("swiglu", "gemm")}
POLICY = {k: Policy.model_validate_json((CATALOG/("qserve_"+k)/"policy.json").read_text())
          for k in FUNCTION}
PROJECTION = "llama3-8b-qserve-g128-layer0-down"


class Unsupported(ValueError):
    """The source does not carry the data this task needs."""


class OutsideDomain(ValueError):
    """The source has the right role but the conversion is invalid."""


def gated_product(gate, up):
    # Reproduce the two FP16 stores in the pinned R4 definition, on supplied rows.
    g = gate.astype(np.float16).astype(np.float32)
    u = up.astype(np.float16)
    with np.errstate(over="ignore",invalid="ignore"):
        h = (g / (1 + np.exp(-g))).astype(np.float16)
        product = (h * u).astype(np.float32)
    if not all(np.isfinite(t).all() for t in (g,u,h,product)):
        raise OutsideDomain("nonfinite FP16 stage")
    return product


def r4_source(seed=1207, *, rows=32, seed_offset=0):
    """Use one public workload. Its captured role is a synthetic intersection of T2 and T1."""
    task, cases = read_task(CATALOG/"qserve_swiglu")
    case = next(c for c in cases if c.seed == seed and c.axes == {"M":rows,"I":14336})
    if seed_offset not in (0,1):
        raise ValueError("Only the archived base and replacement seeds are supported")
    seed = case.seed + seed_offset
    (x,), expected = FIXTURES.make(task,case,seed)
    g,u = np.split(x.numpy().astype(np.float32),2,axis=1)
    values = {"gate":g,"up":u,"x":gated_product(g,u)}
    info = dict(source_id=f"r4-{case.uuid}-{seed}", request_id=str(case.uuid),
                document_id=f"synthetic-r4-{seed}", split="dev", model_id="R4-synthetic",
                model_revision="e107994df8124ff96b7fcaa34822dff189a7e8e5",
                layer=0, phase="synthetic", positions=list(range(len(g))), shape=list(g.shape),
                role="ffn_output_projection_input", seed=seed,distribution=case.distribution,
                projection=PROJECTION)
    _, actual, _ = task2(info,values)
    if any(not torch.equal(t, torch.from_numpy(actual[k]))
           for k,t in zip(("codes","scales"),expected,strict=True)):
        raise ValueError("The public R4 fixture does not reproduce")
    return info,values


def task2(meta,src):
    if "gate" not in src or "up" not in src:
        raise Unsupported("no paired gate and up")
    X = np.ascontiguousarray(np.concatenate([src["gate"],src["up"]],axis=1),dtype=np.float16)
    v = gated_product(src["gate"],src["up"])
    a = abs(v).max(axis=1)
    s = (a / np.float32(127)).astype(np.float16)
    if not (s > 0).all() or not np.isfinite(s).all():
        raise OutsideDomain("invalid dynamic row scale")
    q = np.rint(v * (np.float32(127)/a[:,None])).clip(-128,127).astype(np.int8)
    x = torch.from_numpy(X)
    bounds = output_bounds(x)
    for k, actual, expected in zip(("codes","scales"),FUNCTION["swiglu"](x),(q,s),strict=True):
        if not check(actual,torch.from_numpy(expected),POLICY["swiglu"],bounds[k])["passed"]:
            raise ValueError("Independent T2 cross-check failed on "+k)
    return {"X":X},{"codes":q,"scales":s},{"zero_codes":int((q==0).sum())}


@lru_cache(maxsize=1)
def down_weights():
    _,cases = read_task(CATALOG/"qserve_gemm")
    down = next(c for c in cases if c.projection=="down_proj" and c.axes["K"]==14336)
    return FIXTURES.real(down)


def task1(meta,src):
    # Width alone cannot identify the checkpoint or projection.
    if meta.get("projection")!=PROJECTION or meta["layer"] != 0 or src["x"].shape[1]!=14336:
        raise Unsupported("requires matching G128 layer-0 down projection, K=14336")
    _, producer, _ = task2(meta,src)
    a,t = [torch.from_numpy(producer[k]) for k in ("codes","scales")]
    packed,w = down_weights()
    dot = torch.cat([a.double() @ part.double().T for part in w.split(256)],dim=1)
    y = (dot.float() * (packed[-1].float()*t[:,None].float())).half()
    if not y.isfinite().all():
        raise OutsideDomain("nonfinite T1 oracle")
    out = FUNCTION["gemm"](a,*packed,t)
    if not check(out,y,POLICY["gemm"])["passed"]:
        raise ValueError("T1 reference and independent decode disagree")
    return {"A":a.numpy(),"ascales":t.numpy()},{"Y":y.numpy()},dict(
        projection=PROJECTION,weight_file="down_proj.safetensors",output_elements=y.numel(),
        reference_differences=int((out!=y).sum()))


def fp8(meta,src):
    # FP8 pilot ABI carries BF16 values in float32. Keep sign bits, including -0.
    x = torch.from_numpy(src["x"]).bfloat16().float().numpy()
    if not np.isfinite(x).all():
        raise OutsideDomain("BF16 overflow")
    actual,expected = fp8_ref.quantize(x),fp8_oracle.quantize(x)
    for k in ("codes","scales"):
        if actual[k].tobytes()!=expected[k].tobytes():
            raise ValueError("FP8 reference and oracle disagree on "+k)
    return {"X":x},expected,dict(groups=expected["scales"].size)


def c2_step(meta,src):
    """CPU attribution probe for a historical submission. No candidate verdict."""
    x = src["x"].astype(np.float16)
    if not np.isfinite(x).all():
        raise OutsideDomain("FP16 overflow")
    if x.shape[1]%128:
        raise Unsupported("C2 requires complete groups of 128")
    q,s = c2_ref.quantize(x)
    a = np.max(abs(x.astype(np.float32)),axis=1)
    # The CUDA scalar division path hypothesized from real rounds 2 and 3.
    approx = a*np.float32(1/127)
    approx[a==0] = 1
    other = np.rint(x.astype(np.float32)/approx[:,None]).clip(-127,127).astype(np.int8)
    delta = q!=other
    # Validate the row peak and the first differing code, or a fixed position.
    # This two-column submatrix has exactly the same per-row peak.
    cols = np.stack([abs(x).argmax(axis=1),delta.argmax(axis=1)],axis=1)
    at = np.arange(len(x))[:,None],cols
    oq,oscale = c2_oracle.quantize_scalar(x[at])
    if not np.array_equal(oq,q[at]) or not np.array_equal(oscale,s):
        raise ValueError("C2 scalar cross-check failed")
    return {"X":x},{"codes":q,"scales":s},dict(
        scale_rows=int((s!=approx).sum()),code_rows=int(delta.any(axis=1).sum()),
        changed_codes=int(delta.sum()))


# Inputs and evaluator-only answers are always distinct, even for diagnostics.
ADAPTERS={"t2":task2,"t1_down":task1,"fp8":fp8,"c2_a8":c2_step}
