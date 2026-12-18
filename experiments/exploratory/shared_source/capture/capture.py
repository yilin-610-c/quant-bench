"""Record CPU FFN projection inputs from a local Hugging Face snapshot."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")

import numpy as np
import torch


def capture_request(model, input_ids, *, layers, prefill_tokens, decode_steps):
    """Yield (layer, phase, zero-based positions, tensors) for a single unpadded request.

    Expects an AutoModel backbone in CPU FP32 evaluation mode. Each decode call
    consumes one known continuation token and retains this request's KV cache.
    """
    kind = model.config.model_type
    if kind not in ("llama", "qwen2", "opt", "mpnet"):
        raise ValueError(f"Unsupported backbone {kind!r}")
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("Choose distinct layers")
    if prefill_tokens < 1 or decode_steps < 0 or len(input_ids) != prefill_tokens + decode_steps:
        raise ValueError("Input length must exactly match the requested window")
    if kind == "mpnet" and decode_steps:
        raise ValueError("MPNet is encoder-only. Pass --decode-steps 0")
    if model.training or any(p.device.type != "cpu" or p.dtype != torch.float32
                             for p in model.parameters()):
        raise ValueError("Expected CPU FP32 model in eval mode")
    blocks = {"llama": lambda: model.layers, "qwen2": lambda: model.layers, "opt": lambda: model.decoder.layers,
              "mpnet": lambda: model.encoder.layer}[kind]()
    if any(i < 0 or i >= len(blocks) for i in layers):
        raise ValueError(f"Layer outside [0, {len(blocks)})")

    ids = torch.tensor([input_ids], device="cpu", dtype=torch.long)
    cache = None
    chunks = {}

    def save(i, role, tensor):
        if (tensor.ndim not in (2, 3) or (tensor.ndim == 3 and tensor.shape[0] != 1)
                or tensor.dtype != torch.float32 or tensor.device.type != "cpu"):
            raise ValueError(f"Unexpected {role} shape, device or dtype at layer {i}")
        # Copy at hook time, before later operations can reuse storage.
        arr = tensor.detach().reshape(-1, tensor.shape[-1]).numpy().copy()
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values at layer {i}")
        chunks.setdefault((i, role), []).append(arr)

    def install(stack, i, block):
        if kind in ("llama", "qwen2"):
            projection = block.mlp.down_proj
            for role in ("gate", "up"):
                proj = getattr(block.mlp, role + "_proj")
                handle = proj.register_forward_hook(
                    lambda mod, args, out, name=role: save(i, name, out))
                stack.callback(handle.remove)
        elif kind == "opt":
            projection = block.fc2
        else:
            projection = block.output.dense
        handle = projection.register_forward_pre_hook(lambda mod, args: save(i, "x", args[0]))
        stack.callback(handle.remove)

    def run_phase(start, stop, incremental):
        nonlocal cache
        chunks.clear()
        with ExitStack() as stack, torch.inference_mode():
            for i in layers:
                install(stack, i, blocks[i])
            for j in (range(start, stop) if incremental else [start]):
                end = j + 1 if incremental else stop
                args = {"input_ids": ids[:, j:end], "attention_mask": torch.ones_like(ids[:, :end]),
                        "return_dict": True}
                if kind != "mpnet":
                    args["use_cache"] = bool(decode_steps)
                    if incremental:
                        args["past_key_values"] = cache
                result = model(**args)
                if decode_steps:
                    cache = result.past_key_values
                    if cache is None:
                        raise ValueError("Missing autoregressive cache")
        roles = ("x", "gate", "up") if kind in ("llama", "qwen2") else ("x",)
        for i in layers:
            arrays = {}
            for role in roles:
                rows = chunks.get((i, role), [])
                expected = [1] * (stop - start) if incremental else [stop - start]
                if [a.shape[0] for a in rows] != expected:
                    raise ValueError(f"Unexpected hook count or token count for {i}/{role}")
                arrays[role] = np.concatenate(rows, axis=0)
            if len({a.shape for a in arrays.values()}) != 1:
                raise ValueError("Incompatible gate/up/x shapes")
            yield i, arrays

    for i, arrays in run_phase(0, prefill_tokens, False):
        yield i, "encoder" if kind == "mpnet" else "prefill", list(range(prefill_tokens)), arrays
    if decode_steps:
        for i, arrays in run_phase(prefill_tokens, len(input_ids), True):
            yield i, "decode", list(range(prefill_tokens, len(input_ids))), arrays


def requests(args):
    if args.requests is None:
        records = [{"text": args.text, "request_id": args.request_id,
                    "document_id": args.document_id, "split": args.split}]
    else:
        records = [json.loads(line) for line in args.requests.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip()]
    seen, splits = set(), {}
    if not records:
        raise ValueError("Empty input manifest")
    for r in records:
        if not all(isinstance(r.get(k), str) and r[k].strip()
                   for k in ("text", "document_id", "request_id", "split")):
            raise ValueError("Each request needs text, document_id, request_id and split")
        if r["split"] not in ("dev", "holdout") or r["request_id"] in seen:
            raise ValueError("Use dev/holdout and unique request IDs")
        seen.add(r["request_id"])
        for key in (("doc", r["document_id"]), ("text", r["text"].strip())):
            if splits.setdefault(key, r["split"]) != r["split"]:
                raise ValueError("Same document or text in both splits")
    return records


def write_run(args, model, tokenizer, backend):
    """Publish manifest.jsonl only once every tensor file has been written."""
    n_tokens = args.prefill_tokens + args.decode_steps
    prepared, seen = [], {}
    for r in requests(args):
        ids = tokenizer(r["text"], truncation=True, max_length=n_tokens,
                        add_special_tokens=True, padding=False)["input_ids"]
        if len(ids) != n_tokens:
            raise ValueError(f"Request {r['request_id']} has {len(ids)} tokens, need {n_tokens}")
        prefix = tuple(ids[:args.prefill_tokens])
        if seen.setdefault(prefix, r["split"]) != r["split"]:
            raise ValueError("Token prefix appears in both splits")
        prepared.append((r, ids))

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    kind = model.config.model_type
    for r, ids in prepared:
        for layer, phase, pos, arrays in capture_request(
                model, ids, layers=args.layers, prefill_tokens=args.prefill_tokens,
                decode_steps=args.decode_steps):
            meta = {k: r[k] for k in ("request_id", "document_id", "split",
                                       "corpus", "corpus_revision", "row", "corpus_split",
                                       "row_index", "corpus_row") if k in r}
            meta.update(model_id=args.model_id, model_revision=args.revision, layer=layer,
                        phase=phase, positions=pos, token_ids=ids[:pos[-1]+1],
                        text_sha256=hashlib.sha256(r["text"].encode()).hexdigest(),
                        backend=backend, model_type=kind, dtype="float32",
                        attention_backend=model.config._attn_implementation,
                        tokenizer=type(tokenizer).__name__, tokenizer_revision=args.revision,
                        special_tokens=True, truncation_side=tokenizer.truncation_side,
                        role="ffn_output_projection_input",
                        hook={"llama": "mlp.down_proj", "qwen2": "mlp.down_proj", "opt": "fc2",
                              "mpnet": "output.dense"}[kind],
                        shape=list(arrays["x"].shape), teacher_forced=phase == "decode")
            key = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
            source_id = hashlib.sha256(key).hexdigest()[:24]
            meta.update(source_id=source_id, tensor_file=f"{source_id}.npz")
            with (args.output / meta["tensor_file"]).open("xb") as f:
                np.savez(f, **arrays)
            manifest.append(meta)
    with (args.output / "manifest.jsonl").open("x", encoding="utf-8") as f:
        for row in manifest:
            print(json.dumps(row, ensure_ascii=False), file=f)
    return len(manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--prefill-tokens", type=int, default=32)
    p.add_argument("--decode-steps", type=int, default=4)
    p.add_argument("--output", required=True, type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--requests", type=Path)
    src.add_argument("--text")
    p.add_argument("--document-id", default="doc-1")
    p.add_argument("--request-id", default="request-1")
    p.add_argument("--split", choices=("dev", "holdout"), default="dev")
    args = p.parse_args()
    if not args.model_dir.is_dir() or not re.fullmatch("[0-9a-f]{40}", args.revision):
        p.error("Provide an existing local model directory and a full lowercase revision SHA")
    if args.output.exists():
        p.error("Choose a fresh output directory")
    if args.model_dir.parent.name == "snapshots":
        if args.model_dir.name != args.revision:
            p.error("Snapshot path disagrees with revision")
        repo = args.model_dir.parent.parent.name
        if repo.startswith("models--") and repo != "models--" + args.model_id.replace("/", "--"):
            p.error("Snapshot path disagrees with model ID")

    import transformers
    from transformers import AutoModel, AutoTokenizer

    source = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, **source)
    model = AutoModel.from_pretrained(args.model_dir, dtype=torch.float32,
                                      attn_implementation="eager", **source).cpu().eval()
    backend = f"torch {torch.__version__} cpu / transformers {transformers.__version__}"
    count = write_run(args, model, tokenizer, backend)
    print(f"Wrote {count} records to {args.output / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
