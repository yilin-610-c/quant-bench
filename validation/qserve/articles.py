"""Freeze new disjoint WikiText requests before model execution."""

import argparse
import json
from pathlib import Path
import re

SPLITS = ("dev", "calibration", "validation", "holdout")
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def articles(lines):
    paragraphs = {}
    titles = set()
    current = None
    for index, line in enumerate(lines):
        text = line.strip()
        if re.fullmatch(r"= [^=].*[^=] =", text):
            current = None if text in titles else f"wt103-val-{index}"
            titles.add(text)
        elif current and text and not text.startswith("="):
            paragraphs.setdefault(current, []).append(text)
    return paragraphs


def select(lines, previous, per_split=8):
    excluded = {r["document_id"] for r in previous}
    if len(excluded) < 8:
        raise ValueError("supply all historical documents")
    rows, seen = [], set()
    for doc, parts in articles(lines).items():
        if doc in excluded:
            continue
        words = " ".join(parts).split()
        prefix = tuple(words[:32])
        if len(words) < 384 or prefix in seen:
            continue
        seen.add(prefix)
        rows.append(
            dict(
                document_id=doc,
                request_id=doc + "-long",
                text=" ".join(words[:384]),
                corpus_revision=REVISION,
                split=SPLITS[len(rows) % len(SPLITS)],
            )
        )
        if len(rows) == per_split * len(SPLITS):
            return rows
    raise ValueError("too few documents")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("previous", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache-dir", type=Path,
                    default=Path.home() / ".cache/huggingface/datasets/Salesforce___wikitext/wikitext-103-raw-v1/0.0.0",
                    help="WikiText cache folder containing the pinned revision subdirectory")
    args = ap.parse_args()
    import pyarrow as pa

    cache = args.cache_dir
    table = pa.ipc.open_stream(str(cache / REVISION / "wikitext-validation.arrow")).read_all()
    records = select(
        table.column("text").to_pylist(), [json.loads(t) for t in args.previous.read_text().splitlines()]
    )
    args.out.mkdir(exist_ok=False, parents=True)
    for name, group in (
        ("all", records),
        ("ffn", [r for r in records[:8] if r["split"] in ("dev", "holdout")]),
    ):
        with (args.out / (name + ".jsonl")).open("x") as f:
            for r in group:
                print(json.dumps(r), file=f)
        print(name, len(group))
