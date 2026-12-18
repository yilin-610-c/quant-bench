"""A seed-free inventory derived from the actual corpus-2 selector, never from candidate outputs."""

from collections import Counter
import csv
import json

from .catalog import CATALOG, GEMM, SWIGLU, KV4, TASKS, read_task
from .captured import CaptureCase
from .suite import VERSION, select_suite
from .workloads import ProjectionCase, read_sources


def describe(name, case):
    info = dict(
        scenario=name,
        purpose=case.purpose,
        axes=" ".join(f"{k}={v}" for k, v in case.axes.items()),
        history=" ".join(map(str, getattr(case, "histories", []))),
        source="synthetic",
        model="",
        layer="",
        input=case.distribution,
        variant="new draw",
        shared_with="",
    )
    if isinstance(case, CaptureCase):
        r = case.meta
        return dict(
            info,
            source="hybrid" if case.projection else "model",
            model=r.model_id,
            layer=r.layer,
            input=case.projection or "paired Gate / Up",
            variant="other document",
        )
    if isinstance(case, ProjectionCase):
        r = case.records[0]
        return dict(
            info,
            source="model",
            model=r.model_id,
            layer=r.layer,
            input=r.kind + " pre-RoPE QKV",
            variant="shift requests and permute pages",
        )
    if case.weight_profile:
        info["input"] += " / " + case.weight_profile
    return info


def inventory(root, split):
    result = []
    shared = {}
    for task, label in ((GEMM, "T1"), (SWIGLU, "T2"), (KV4, "T3")):
        definition, templates = read_task(CATALOG / TASKS[task])
        cases, _ = select_suite(root, definition.name, split, templates)
        for i, case in enumerate(cases):
            row = describe(f"{label}-{i:02d}", case)
            # Only call a pair shared if the exact source and positions agree on both draws.
            if isinstance(case, CaptureCase):
                key = tuple(
                    (c.meta.source_id, tuple(c.meta.positions[c.span])) for c in (case, case.alternate)
                )
                if key in shared:
                    other = shared[key]
                    row["shared_with"] = other["scenario"]
                    other["shared_with"] = row["scenario"]
                shared[key] = row
            result.append(row)
    return result


def export_inventory(root, out):
    sources = read_sources(root)
    dev = inventory(root, "dev")
    if dev != inventory(root, "holdout"):
        raise ValueError("development and holdout scenarios differ")
    summary = dict(
        version=VERSION,
        records=len(sources),
        documents=len({x.document_id for x in sources}),
        documents_by_split={
            s: len({x.document_id for x in sources if x.split == s})
            for s in sorted({r.split for r in sources})
        },
        scenarios_per_split=len(dev),
        purposes=Counter(r["purpose"] for r in dev),
        sources_per_split=Counter(r["source"] for r in dev),
    )
    out.mkdir(exist_ok=True, parents=True)
    if any((out / name).exists() for name in ("scenarios.csv", "coverage.json")):
        raise FileExistsError("use an unused output path")
    with (out / "scenarios.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(dev[0]))
        writer.writeheader()
        writer.writerows(dev)
    (out / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
