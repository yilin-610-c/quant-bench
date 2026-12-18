"""Create small local-only request manifests, split at article level before tokenization."""
import argparse
import json
from pathlib import Path
import re

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CACHE = Path.home()/".cache/huggingface/datasets/Salesforce___wikitext/wikitext-103-raw-v1/0.0.0"/REVISION

def requests(texts, per_split):
    article = None
    seen = set()
    n = 0
    for line, raw in enumerate(texts):
        text = raw.strip()
        if re.fullmatch(r"= [^=].*[^=] =", text):
            article = (line, text)
        elif article and len(text.split()) >= 64 and not text.startswith("="):
            start, title = article
            article = None
            if title in seen:
                continue
            seen.add(title)
            doc = f"wt103-val-{start}"
            yield dict(document_id=doc, request_id=f"{doc}-p{line}",
                       split="dev" if n % 2 == 0 else "holdout", text=text,
                       corpus_revision=REVISION, row=line)
            n += 1
            if n == 2*per_split:
                return
    raise ValueError("Insufficient articles")

if __name__ == "__main__":
    import pyarrow as pa
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--per-split",type=int,default=4)
    ap.add_argument("--cache",type=Path,default=CACHE)
    args = ap.parse_args()
    if args.per_split < 1:
        ap.error("per-split must be positive")
    texts = pa.ipc.open_stream(str(args.cache/"wikitext-validation.arrow")).read_all().column("text")
    rows = list(requests((row.as_py() for row in texts),args.per_split))
    args.directory.mkdir(exist_ok=False,parents=True)
    for part in ("dev","holdout"):
        with (args.directory/f"{part}.jsonl").open("x",encoding="utf-8") as f:
            for row in rows:
                if row["split"] == part:
                    print(json.dumps(row),file=f)
    print("Article counts", {p:sum(r["split"]==p for r in rows) for p in ("dev","holdout")})
