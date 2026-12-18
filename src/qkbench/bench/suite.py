"""Versioned scenario selection. Real inputs and stress cases have separate roles."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import secrets

from .captured import CaptureCase, Source, LinearInput
from .catalog import CATALOG, TASKS, GEMM, SWIGLU, KV4, digest, read_task
from .workloads import Projection, ProjectionCase, read_sources

VERSION = "corpus-2"
SPLITS = ("dev", "calibration", "validation", "holdout")
HISTORIES = ((32,), (63, 64, 65), (128,) * 4, (1, 32, 64, 128), (64,) * 8)
LAYERS = {8192: (0, 12, 23), 11008: (0, 18, 35), 14336: (0, 16, 31)}
PROJECTIONS = ("qkv_proj", "o_proj", "down_proj")
MS = (1, 32, 256)
PAGE_BOUNDARY = (1, 127, 128, 129)


def timed_scenarios(task):
    """Shared by input selection, public configuration and record validation."""
    if task == GEMM:
        return [dict(projection=p, M=m, K=14336 if p == "down_proj" else 4096,
                     N=6144 if p == "qkv_proj" else 4096) for p in PROJECTIONS for m in MS]
    if task == SWIGLU:
        return [dict(I=width, M=m, layer=layer) for width, layers in LAYERS.items()
                for m, layer in zip(MS, layers, strict=True)]
    if task == KV4:
        return [dict(histories=list(h), M=len(h), P=1 + (max(h) + 1) // 64) for h in HISTORIES]
    raise ValueError("unknown task")


COUNT = {task: len(timed_scenarios(task)) for task in TASKS}


def _stress(templates):
    # Keep the original template index so archived seeds remain reproducible.
    return ((i, c) for i, c in enumerate(templates) if c.purpose == "correctness" and c.projection is None)


@lru_cache
def stress_specs(task):
    _, templates = read_task(CATALOG / TASKS[task])
    return tuple(c.model_dump(mode="json", exclude={"tolerance", "seed"}) for _, c in _stress(templates))


def validate_roles(task, roles):
    extra = len(stress_specs(task)) + int(task == KV4)
    timed = COUNT[task]
    if list(roles) != ["correctness"] * extra + ["performance"] * timed:
        raise ValueError(f"incomplete or reordered {task} suite, expected {extra} checks and {timed} timed cases")


def validate_scenarios(task, rows):
    """Check the expected cases, even if baseline and candidate share the same omission."""
    stress = stress_specs(task)
    for spec, row in zip(stress, rows[:len(stress)], strict=True):
        w = row["workload"]
        if {k: v for k, v in w.items() if k != "seed"} != spec:
            raise ValueError("unexpected synthetic scenario")
    expected = timed_scenarios(task)
    if task == KV4:
        h = PAGE_BOUNDARY
        expected.insert(0, dict(histories=list(h), M=len(h), P=1 + (max(h) + 1) // 64))
    for spec, row in zip(expected, rows[len(stress):], strict=True):
        w = row["workload"]
        axes = {k: v for k, v in spec.items() if k in ("M", "K", "N", "I", "P")}
        if w.get("axes") != axes or w.get("projection") != spec.get("projection"):
            raise ValueError("unexpected shape or projection")
        if task == KV4:
            for data in (w, w.get("alternate", {})):
                sources = data.get("projection_sources", [])
                if (data.get("histories") != spec["histories"] or data.get("axes") != axes
                        or len(sources) != spec["M"] or any(r.get("split") != row["split"] for r in sources)):
                    raise ValueError("unexpected KV4 history, batch or page configuration")
        else:
            role = (spec["projection"] + "_input" if spec.get("projection") in ("qkv_proj", "o_proj")
                    else "ffn_output_projection_input")
            for data in (w, w.get("input_change", {})):
                source = data.get("source", {})
                if (source.get("layer") != spec.get("layer", 0) or source.get("split") != row["split"]
                        or source.get("role") != role
                        or source.get("width") != spec.get("I", spec.get("K"))
                        or len(data.get("positions", [])) != spec["M"]):
                    raise ValueError("unexpected activation source or token count")


def freeze(root):
    """Create once before any submissions, independent of the candidate or session."""
    read_sources(root)
    settings = dict(
        version=VERSION,
        corpus=json.loads((root / "summary.json").read_text())["manifest_digest"],
        seeds={part: secrets.randbits(63) for part in SPLITS},
    )
    with (root / "suite.json").open("x") as f:
        json.dump(settings, f, indent=2)


def _paired(root, rows, task):
    by_key = defaultdict(list)
    for r in rows:
        if not isinstance(r, Source):
            continue
        m = len(r.positions)
        if (r.phase == "decode" and r.positions != [32]) or (
            r.phase == "prefill" and r.positions not in [list(range(32)), list(range(256))]
        ):
            continue
        if task == GEMM:
            if not (r.compatible_down or isinstance(r, LinearInput)):
                continue
            key = (r.role.removesuffix("_input") if isinstance(r, LinearInput) else "down_proj", m)
        else:
            if isinstance(r, LinearInput) or r.width not in LAYERS or r.layer not in LAYERS[r.width]:
                continue
            key = (r.width, m, r.layer)
        by_key[key].append(r)
    for spec in timed_scenarios(task):
        m = spec["M"]
        key = (spec["projection"], m) if task == GEMM else (spec["I"], m, spec["layer"])
        sources = sorted(by_key[key], key=lambda x: x.request_id)
        if len(sources) < 2:
            raise ValueError(f"missing model pair for {key}")
        a, b = sources[:2]
        if (
            a.document_id == b.document_id
            or a.sha256 == b.sha256
            or a.model_revision != b.model_revision
            or a.backend != b.backend
        ):
            raise ValueError("inconsistent timing pair")
        case = CaptureCase(root, a, 0, m, task)
        case.alternate = CaptureCase(root, b, 0, m, task)
        case.purpose = "performance"
        yield case


def _decode(root, rows, template, seed, kind):
    records = sorted(
        [r for r in rows if isinstance(r, Projection) and r.kind == kind], key=lambda r: r.request_id
    )
    if (
        len({r.document_id for r in records}) < 8
        or any(r.tokens < 131 for r in records)
        or len({(r.model_revision, r.backend) for r in records}) != 1
    ):
        raise ValueError("need eight distinct compatible 131-token sequences")
    for i, lengths in enumerate((*HISTORIES, PAGE_BOUNDARY)):

        def batch(offset):
            block = [records[(i + j + offset) % len(records)] for j in range(len(lengths))]
            return ProjectionCase(root, block, template, lengths, seed + 2 * i + offset)

        case = batch(0)
        case.alternate = batch(1)
        if i < len(HISTORIES):
            case.purpose = "performance"
        yield case


def select_suite(root: Path, task, split, templates, kind="qserve-native"):
    root = root.resolve()
    plan = json.loads((root / "suite.json").read_text())
    if (
        plan["version"] != VERSION
        or task not in COUNT
        or split not in SPLITS
        or plan["corpus"] != json.loads((root / "summary.json").read_text())["manifest_digest"]
        or len(set(plan["seeds"].values())) != len(SPLITS)
    ):
        raise ValueError("wrong suite or reused split seed")
    if split in ("calibration", "validation") and task != KV4:
        raise ValueError("calibration/validation are reserved for KV4 diagnostics")
    if kind != "qserve-native" and (task != KV4 or split not in ("calibration", "validation")):
        raise ValueError("alternate projection sources are only for calibration/validation")
    rows = [r for r in read_sources(root) if r.split == split]
    base = plan["seeds"][split]
    # Small synthetic inputs exercise extremes that frequency-based sampling can miss.
    stress = [
        c.model_copy(update={"seed": base + 1000 + 2 * i})
        for i, c in _stress(templates)
    ]
    timed = list(
        _decode(root, rows, templates[0], base, kind) if task == KV4 else _paired(root, rows, task)
    )
    cases = (
        stress
        + [c for c in timed if c.purpose == "correctness"]
        + [c for c in timed if c.purpose == "performance"]
    )
    validate_roles(task, (c.purpose for c in cases))
    return cases, dict(
        version=VERSION,
        split=split,
        corpus=plan["corpus"],
        protocol=digest(plan),
        visibility="private" if split == "holdout" else "public-feedback" if split == "dev" else "internal",
    )
