"""Extract layer-0 pre-RoPE QKV. No serving engine, allocation or cache writes here."""
import json
import os
import subprocess
import xml.etree.ElementTree as ET

import torch


def unpack_channel(packed):
    """Invert OmniServe W4A8OF16LinearDynamicInputScale.from_linear's nibble reorder."""
    n, cols = packed.shape
    v = packed.view(torch.uint8).reshape(n // 32, cols // 16, 8, 4, 2, 2, 4)
    pairs = torch.stack([v & 15, v >> 4], dim=-1)
    return pairs.permute(0, 7, 5, 2, 1, 4, 3, 6).reshape(n, cols * 2)


def reconstructed(x, norm, eps, packed, scales, zeros):
    # OmniServe 02b2925, generalLayerNorm_fuse_sum, USE_DIFF_OF_SQUARES=false.
    # The numerator is centered. The denominator uses the uncentered second moment.
    x = x.float()
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    h = (x - x.mean(-1, keepdim=True)) * inv * norm.float()
    half = h.half().float()
    peak = half.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    codes = (h * (127 / peak)).round().clamp(-128, 127)
    # The kernel accumulates one FP16 subtotal per thread before a block-wide
    # FP32 reduction. Its reduction tree and rsqrtf can still differ on CPU.
    chunks = half.split(1024, dim=-1)
    partial = chunks[0]
    for chunk in chunks[1:]:
        partial = (partial + chunk).half().float()
    total = partial.sum(-1, keepdim=True).half().float()
    a = (peak / 127).half().float()
    # Use float64 so the integer dot product is exact.
    dot = (codes.double() @ unpack_channel(packed).double().T).float()
    return (dot * scales.float() * a - zeros.float() * total).half()


def native(x, norm, eps, packed, scales, zeros):
    from qkbench.harness.gpu_state import idle, inventory

    index = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=10, text=True)
    devices = ET.fromstring(xml).findall("gpu")
    if (not index.isdecimal() or int(index) >= len(devices)
            or "H100" not in devices[int(index)].findtext("product_name", "")
            or not idle(inventory(xml)[int(index)])):
        raise RuntimeError("select one idle H100 for native projection")
    from omniserve_backend import layernorm_ops, qgemm_w4a8_per_chn

    x = x.cuda()
    codes = torch.empty_like(x, dtype=torch.int8)
    total = x.new_empty(len(x))
    a = torch.empty_like(total)
    out = x.new_full((len(x), 6144), float("nan"))
    layernorm_ops.rms_norm_general_fuse_sum(codes, x, norm.cuda(), total, a, eps, True)
    qgemm_w4a8_per_chn.gemm_forward_cuda(codes, packed.cuda(), scales.cuda(), a, zeros.cuda(), total, out)
    return out.cpu()


@torch.inference_mode()
def project(root, token_ids, kind):
    cfg = json.loads((root / "config.json").read_text())
    sizes = ("hidden_size", "num_attention_heads", "num_key_value_heads", "rope_theta")
    if (cfg["model_type"] != "llama" or [cfg.get(k) for k in sizes] != [4096, 32, 8, 500000]
            or cfg.get("attention_bias") or cfg.get("rope_scaling")):
        raise ValueError("KV4 requires compatible Llama QKV and RoPE geometry")
    eps = cfg["rms_norm_eps"]
    embed = "model.embed_tokens.weight"
    norm = "model.layers.0.input_layernorm.weight"
    names = [f"model.layers.0.self_attn.{p}_proj." for p in "qkv"]
    ids = torch.tensor(token_ids).flatten()
    if kind == "llama-qkv":
        from safetensors import safe_open
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        def get(name):
            with safe_open(root / index[name], framework="pt", device="cpu") as f:
                value = f.get_tensor(name)
                return (value[ids] if name == embed else value).float()
        x = get(embed)
        h = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * get(norm)
        weights = [get(p + "weight") for p in names]
        # A different matrix batch can change the FP32 reduction before FP16 rounding.
        out = torch.cat([torch.cat([torch.nn.functional.linear(seq, w) for w in weights], -1)
                         for seq in h.split(len(token_ids[0]))]).half()
    else:
        sd = torch.load(str(root / "pytorch_model.bin"), weights_only=True, mmap=True, map_location="cpu")
        def join(key, dtype, tail=()):
            values = [sd[p + key] for p in names]
            for v, n in zip(values, [4096, 1024, 1024], strict=True):
                if v.shape != (n, *tail) or v.dtype != dtype:
                    raise ValueError("expected per-channel QServe QKV tensors")
            return torch.cat(values)
        x, g = sd[embed][ids], sd[norm]
        if (x.shape != (len(ids), 4096) or g.shape != (4096,) or x.dtype != torch.float16
                or g.dtype != torch.float16 or not g.is_contiguous()):
            raise ValueError("invalid QServe embedding or normalization")
        impl = native if kind == "qserve-native" else reconstructed
        out = impl(x, g, eps, join("qweight", torch.int8, (2048,)),
                   join("s1_scales", torch.float16), join("s1_szeros", torch.float16))
    if out.shape != (len(ids), 6144) or not out.isfinite().all():
        raise ValueError("invalid QKV result")
    return out.view(len(token_ids), -1, 6144)
