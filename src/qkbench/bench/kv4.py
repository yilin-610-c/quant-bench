"""QServe KV4 fixtures and diagnostic comparisons, owned by the evaluator."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
import torch

from .kv4_oracle import SIZE, append_mask, encode, fields, rotate, step


@dataclass
class Expected:
    y: np.ndarray
    pages: np.ndarray
    writable: np.ndarray
    next_qkv: np.ndarray
    next_y: np.ndarray


def _batch(x, original, ids, histories):
    pages = original.copy()
    outputs = []
    for row, table, n in zip(x, ids, histories, strict=True):
        y, pages = step(row, pages, table, int(n))
        outputs.append(y)
    return np.stack(outputs), pages


def _prepare(pieces, ids, lengths):
    # Values in inactive slots must not affect the result. Include a spare unmapped page.
    pages = np.full((ids.size + 1, SIZE), 0x35, np.uint8)
    mask = np.zeros(pages.shape, bool)
    for seq, table, n in zip(pieces, ids, lengths, strict=True):
        for t in range(n):
            k = rotate(seq[t, 4096:5120].reshape(8, 128), t)
            v = seq[t, 5120:].reshape(8, 128)
            for group, current in enumerate((k, v)):
                page = pages[table[group, t//64]]
                for target, value in zip(fields(page), encode(current), strict=True):
                    target[:, t%64] = value
        mask |= append_mask(pages.shape, table, n)
    if int(mask.sum()) != 1088 * len(lengths):
        raise ValueError("overlapping KV4 slots")
    x = np.stack([seq[-2] for seq in pieces])
    tail = np.stack([seq[-1] for seq in pieces])
    y, updated = _batch(x, pages, ids, lengths)
    next_y, _ = _batch(tail, updated, ids, lengths+1)
    args = [torch.from_numpy(a) for a in (x, ids, lengths, pages.view(np.int8))]
    return args, Expected(y, updated, mask, tail, next_y)


def fixture(case, seed, sequences=None):
    rng = np.random.default_rng(seed)
    m, p = case.axes["M"], case.axes["P"]
    ns = np.asarray(case.histories, np.int32)
    ids = rng.permutation(2*m*p).reshape(m, 2, p).astype(np.int32)
    if sequences is None:
        pieces = [rng.standard_normal((n+2, 6144)).astype(np.float16) for n in ns]
    else:
        if len(sequences) != m or any(len(seq) < n+2 for seq,n in zip(sequences, ns)):
            raise ValueError("missing history or readback projection")
        pieces = [seq[:n+2] for seq,n in zip(sequences, ns)]
    return _prepare(pieces, ids, ns)


def projections(folder, split):
    """Fixed evaluation-only data, held out by document before selecting positions."""
    seen = set()
    result = []
    for line in (folder / "manifest.jsonl").read_text().splitlines():
        record = json.loads(line)
        doc, sha = record["document_id"], record["sha256"]
        if doc in seen or sha in seen or record["split"] not in ("dev", "holdout"):
            raise ValueError("repeated projection source or invalid split")
        seen.update([doc, sha])
        if record["split"] != split:
            continue
        path = (folder / record["file"]).resolve()
        if (path.parent != folder.resolve() or path.suffix != ".npy" or record["layer"] != 0
                or record["role"] != "pre_rope_qkv" or not record["model"]):
            raise ValueError("expected layer-0 pre-RoPE QKV")
        x = np.load(path, allow_pickle=False)
        if (x.shape != (67,6144) or list(x.shape) != record["shape"] or x.dtype != np.float16
                or not np.isfinite(x).all() or hashlib.sha256(x.tobytes()).hexdigest() != sha):
            raise ValueError("projection mismatch")
        result.append((x, {k: record[k] for k in ("sha256", "model", "layer", "split", "role")}))
    if len(result) != 4:
        raise ValueError("expected four projection sequences per split")
    return result


def _error(x, y):
    delta = (x.astype(np.float64)-y).ravel()
    return dict(max_abs=float(np.abs(delta).max()),
                relative_l2=float(np.linalg.norm(delta)/max(1e-12, np.linalg.norm(y))))


def compare(args, gold, output, state):
    """Distinguish structural failure, numerical disagreement and exact confirmation."""
    _, ids, ns, start = [a.numpy() for a in args]
    actual = state.numpy().view(np.uint8)
    y = output.numpy()
    if (actual.shape != gold.pages.shape or state.dtype != torch.int8
            or output.dtype != torch.float16 or y.shape != gold.y.shape):
        raise ValueError("wrong output or cache format")
    diff = (actual != start.view(np.uint8))
    result = dict(other_bytes=int(np.count_nonzero(diff & ~gold.writable)),
                  missing_heads=0, invalid_metadata=0, codes=0, scales=0, zeros=0,
                  output=None, readback=None)
    if np.isfinite(y).all():
        ref = gold.y.astype(np.float16)
        result["output"] = dict(different=int(np.count_nonzero(y != ref)), **_error(y, gold.y))
    for table, n in zip(ids, ns, strict=True):
        for idx in table[:, n//64]:
            def slot(buf):
                return [v[:,n%64] for v in fields(buf[idx])]
            a,s,z = slot(actual)
            r,t,u = slot(gold.pages)
            old,old_s,old_z = slot(start.view(np.uint8))
            result["missing_heads"] += int(((old == a).all(1) & (old_s == s) & (old_z == z)).sum())
            result["invalid_metadata"] += int((~np.isfinite(s) | ~np.isfinite(z) | (s <= 0)).sum())
            result["codes"] += int(((a & 15) != (r & 15)).sum() + ((a >> 4) != (r >> 4)).sum())
            result["scales"] += int((s != t).sum())
            result["zeros"] += int((z != u).sum())
    if not result["invalid_metadata"]:
        # Read from this candidate's actual buffer. The next token never reaches the candidate.
        with np.errstate(over="ignore",invalid="ignore"):
            try:
                y2, _ = _batch(gold.next_qkv, actual, ids, ns+1)
                if np.isfinite(y2).all():
                    result["readback"] = _error(y2, gold.next_y)
            except ValueError:
                pass
    if (result["other_bytes"] or result["missing_heads"] or result["invalid_metadata"]
            or result["output"] is None or result["readback"] is None):
        result["status"] = "failed"
    elif (result["codes"] or result["scales"] or result["zeros"]
          or result["output"]["different"] or result["readback"]["max_abs"]):
        result["status"] = "review"
    else:
        result["status"] = "matched"
    return result
