"""Versioned scenario selection. Real inputs and stress cases have separate roles."""

from collections import defaultdict
from pathlib import Path
import json
import secrets

from .captured import CaptureCase, Source, LinearInput
from .catalog import GEMM, SWIGLU, KV4, digest
from .workloads import Projection, ProjectionCase, read_sources

VERSION = "corpus-2"
SPLITS = ("dev", "calibration", "validation", "holdout")
HISTORIES = ((32,), (63, 64, 65), (128,) * 4, (1, 32, 64, 128), (64,) * 8)
LAYERS = {8192: (0, 12, 23), 11008: (0, 18, 35), 14336: (0, 16, 31)}
PROJECTIONS = ("qkv_proj", "o_proj", "down_proj")
MS = (1, 32, 256)
# (correctness-only cases, timed cases), in the order the worker receives them.
COVERAGE = {GEMM: (7, 9), SWIGLU: (3, 9), KV4: (5, 5)}
COUNT = {task: timed for task, (_, timed) in COVERAGE.items()}


def validate_roles(task, roles):
    extra, timed = COVERAGE[task]
    if list(roles) != ["correctness"] * extra + ["performance"] * timed:
        raise ValueError(f"incomplete or reordered {task} suite, expected {extra} checks and {timed} timed cases")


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
    for group in PROJECTIONS if task == GEMM else LAYERS:
        for i, m in enumerate(MS):
            key = (group, m) if task == GEMM else (group, m, LAYERS[group][i])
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
    for i, lengths in enumerate((*HISTORIES, (1, 127, 128, 129))):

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
        for i, c in enumerate(templates)
        if c.purpose == "correctness" and (task != GEMM or c.projection is None)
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
