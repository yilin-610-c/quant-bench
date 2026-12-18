"""Offline collection from local checkpoints. Only this module needs transformers."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .projection import project


def hash_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def snapshot(root, kind, model_id=None):
    files = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    index = "model.safetensors.index.json"
    if kind.startswith("qserve"):
        files.add("pytorch_model.bin")  # A stale safetensors index may also be present.
    elif (root / index).is_file():
        files.update({index, *json.loads((root / index).read_text())["weight_map"].values()})
    else:
        files.add("model.safetensors")
    files.update(n for n in ("merges.txt", "vocab.json", "special_tokens_map.json") if (root / n).is_file())
    hashes = {}
    for name in sorted(files):
        if Path(name).name != name:
            raise ValueError("expected local flat checkpoint")
        h = sha256()
        with (root / name).open("rb") as f:
            for buf in iter(lambda: f.read(8 << 20), b""):
                h.update(buf)
        hashes[name] = h.hexdigest()
    if model_id is None:
        model_id = "local/" + root.name
        if root.parent.name == "snapshots" and root.parent.parent.name.startswith("models--"):
            model_id = root.parent.parent.name.removeprefix("models--").replace("--", "/")
    if not model_id.strip() or model_id != model_id.strip():
        raise ValueError("expected a nonempty model identifier")
    # Retain the existing corpus ID for base Llama 3. Never alias Instruct or QServe.
    if kind == "ffn" and model_id in {"local/llama-3-8B", "local/Meta-Llama-3-8B",
                                     "meta-llama/Meta-Llama-3-8B"}:
        cfg = json.loads((root / "config.json").read_text())
        expected = dict(model_type="llama", hidden_size=4096, intermediate_size=14336,
                        num_attention_heads=32, num_key_value_heads=8, num_hidden_layers=32)
        if any(cfg.get(k) != v for k, v in expected.items()):
            raise ValueError("incompatible Llama 3 8B configuration")
        model_id = "local/llama-3-8B"
    return dict(model_id=model_id, model_revision="local-sha256-" + hash_json(hashes),
                file_sha256=hashes)


def requests(path, tokenizer, count, prefix):
    seen, groups, result = set(), {}, []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        if (not all(isinstance(r.get(k), str) and r[k].strip() for k in ("document_id", "request_id", "text"))
                or r["request_id"] in seen or r["split"] not in ("dev", "holdout", "calibration", "validation")):
            raise ValueError("expected text, unique request ID, document ID and split")
        seen.add(r["request_id"])
        ids = tokenizer(r["text"], add_special_tokens=True)["input_ids"][:count]
        if len(ids) != count:
            raise ValueError(f"request {r['request_id']} needs at least {count} tokens")
        for key in (("doc", r["document_id"]), ("text", r["text"].strip()), ("prefix", tuple(ids[:prefix]))):
            if groups.setdefault(key, r["split"]) != r["split"]:
                raise ValueError("same input crosses splits")
        meta = {k: r[k] for k in ("document_id", "request_id", "split", "corpus_revision") if k in r}
        result.append((dict(**meta, text_sha256=sha256(r["text"].encode()).hexdigest()), ids))
    if not result:
        raise ValueError("empty request manifest")
    return result


def ffn(model, layers, ids, prefill, projections=False):
    """Collect both projections and their common consumer in the same forward pass."""
    if (model.training or model.config.model_type not in ("llama", "qwen2")
            or model.config.hidden_act != "silu" or not layers or len(set(layers)) != len(layers)
            or any(i < 0 or i >= len(model.layers) for i in layers)):
        raise ValueError("expected a supported SwiGLU backbone in eval mode and distinct valid layers")
    saved = {}
    def save(i, role, x):
        if x.ndim != 3 or x.shape[0] != 1 or x.device.type != "cpu" or x.dtype != torch.float32:
            raise ValueError("expected single CPU FP32 sequence")
        saved.setdefault((i, role), []).append(x[0].clone())

    with ExitStack() as stack, torch.inference_mode():
        for i in layers:
            mlp = model.layers[i].mlp
            for role in ("gate", "up"):
                hook = getattr(mlp, role + "_proj").register_forward_hook(
                    lambda m, a, y, j=i, key=role: save(j, key, y))
                stack.callback(hook.remove)
            hook = mlp.down_proj.register_forward_pre_hook(lambda m, a, j=i: save(j, "x", a[0]))
            stack.callback(hook.remove)
        if projections:
            if 0 not in layers or model.config.model_type != "llama" or model.config.hidden_size != 4096:
                raise ValueError("layer-0 Llama-3-8B projection inputs required")
            attn = model.layers[0].self_attn
            for key in ("q", "k", "v", "o"):
                hook = getattr(attn, key + "_proj").register_forward_pre_hook(
                    lambda m, a, role=key: save(0, role, a[0]))
                stack.callback(hook.remove)
        cache = None
        for start, end in ((0, prefill), (prefill, len(ids))):
            if start == end:
                break
            saved.clear()
            for t in (range(start, end) if start else [0]):
                stop = t + 1 if start else end
                cache = model(input_ids=torch.tensor([ids[t:stop]]), attention_mask=torch.ones(1, stop, dtype=torch.long),
                              use_cache=True, past_key_values=cache, return_dict=True).past_key_values
                if cache is None:
                    raise ValueError("missing decoder cache")
            for i in layers:
                arrays = {}
                for role in ("gate", "up", "x"):
                    values = saved[i, role]
                    if [len(v) for v in values] != ([1] * (end-start) if start else [prefill]):
                        raise ValueError("unexpected number of hook calls or tokens")
                    arrays[role] = torch.cat(values).numpy()
                if projections and i == 0:
                    q, k, v, o = [torch.cat(saved[0, name]) for name in "qkvo"]
                    if not torch.equal(q, k) or not torch.equal(q, v):
                        raise ValueError("Q/K/V inputs differ")
                    arrays.update(qkv=q.numpy(), o=o.numpy())
                yield i, list(range(start, end)), arrays


def collect(args):
    from transformers import AutoTokenizer, AutoModel, __version__

    if args.threads < 1:
        raise ValueError("thread count must be positive")
    torch.set_num_threads(args.threads)
    root, out, kind = args.model, args.out, args.kind
    is_ffn = kind == "ffn"
    if is_ffn and (args.prefill < 1 or args.decode < 0):
        raise ValueError("expected positive prefill length and nonnegative decode count")
    config = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(root, **config)
    count = args.prefill + args.decode if is_ffn else getattr(args, "tokens", 67)
    if count < (1 if is_ffn else 67):
        raise ValueError("too few positions")
    inputs = requests(args.requests, tok, count, min(count, 32))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    ident = snapshot(root, kind, getattr(args, "model_id", None))
    # Preserve replay of archived v1 captures without mixing them with v2.
    source_kind = "qserve-cpu-v2" if kind == "qserve-cpu" else kind
    backend = f"{source_kind} / torch {torch.__version__} / transformers {__version__} / cpu-threads {torch.get_num_threads()}"
    (out / "identity.json").write_text(json.dumps(dict(**ident, backend=backend), indent=2))
    common = dict(model_id=ident["model_id"], model_revision=ident["model_revision"], backend=backend)
    records = []
    if is_ffn:
        model = AutoModel.from_pretrained(root, torch_dtype=torch.float32, attn_implementation="eager",
                                          use_safetensors=True, **config).eval()
        for doc, ids in inputs:
            for i, pos, tensors in ffn(model, args.layers, ids, args.prefill, getattr(args, "projections", False)):
                row = dict(**doc, **common, role="ffn_output_projection_input", layer=i, positions=pos,
                           model_type=model.config.model_type, phase="decode" if pos[0] else "prefill",
                           teacher_forced=bool(pos[0]), token_ids=ids[:pos[-1]+1], shape=list(tensors["x"].shape))
                for key in ("qkv", "o"):
                    if key not in tensors:
                        continue
                    values = tensors.pop(key)
                    item = dict(row, role=key+"_proj_input", shape=list(values.shape))
                    sid = hash_json(item)[:24]
                    np.save(out / (sid + ".npy"), values, allow_pickle=False)
                    records.append(dict(**item, source_id=sid, tensor_file=sid+".npy",
                                        sha256=sha256(values.tobytes()).hexdigest()))
                sid = hash_json(row)[:24]
                np.savez(out / (sid + ".npz"), **tensors)
                records.append(dict(**row, source_id=sid, tensor_file=sid + ".npz"))
    else:
        qkv = project(root, [ids for _, ids in inputs], kind)
        for (doc, ids), x in zip(inputs, qkv, strict=True):
            arr = x.numpy()
            name = hash_json(doc)[:24] + ".npy"
            np.save(out / name, arr, allow_pickle=False)
            records.append(dict(**doc, **common, role="pre_rope_qkv", layer=0, shape=list(arr.shape),
                                file=name, sha256=sha256(arr.tobytes()).hexdigest(), model=ident["model_revision"],
                                token_sha256=hash_json(ids), kind=source_kind))
    with (out / "manifest.jsonl").open("x") as f:
        for r in records:
            print(json.dumps(r), file=f)
    print(source_kind, len(records), "source records", ident["model_revision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", help="Stable checkpoint name independent of its local directory")
    parser.add_argument("--kind", choices=["ffn", "llama-qkv", "qserve-cpu", "qserve-native"], required=True)
    for key in ("model", "requests", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0], help="FFN layer indices")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prefill", type=int, default=32)
    parser.add_argument("--decode", type=int, default=4)
    parser.add_argument("--projections", action="store_true", help="capture actual normalized and attention outputs")
    parser.add_argument("--tokens", type=int, default=67, help="pre-RoPE projection length")
    collect(parser.parse_args())
