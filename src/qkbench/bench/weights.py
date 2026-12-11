"""Small, explicitly synthetic logical-weight profiles for correctness workloads."""

import numpy as np
import torch


def pack(q, s, z):
    n, k = q.shape
    q = q.reshape(n // 32, 2, 2, 8, k // 32, 2, 4, 4).permute(0, 4, 3, 6, 5, 2, 7, 1)
    pairs = (q[..., 0] | (q[..., 1] << 4)).to(torch.int8).reshape(n, k // 2)

    def meta(x):
        return x.T.reshape(k // 128, n // 32, 4, 8).transpose(2, 3).reshape(-1, n).to(torch.int8).contiguous()

    return [pairs.contiguous(), meta(-z * s), meta(s)]


def synthetic_weights(rng, n, k, profile):
    if profile == "abi-witness":
        # Even channels exercise signed -128, odd channels a positive stored offset.
        s = torch.tensor([128, 12]).repeat(n // 2)[:, None].expand(n, k // 128)
        z = torch.tensor([1, 12]).repeat(n // 2)[:, None].expand_as(s)
        q = torch.from_numpy(rng.integers(0, 2, (n, k)))
        q[1::2] = 7 + 8 * q[1::2]
        return [*pack(q, s, z), torch.full((n,), 2.**-12, dtype=torch.float16)]
    std = np.full(n, 1 / np.sqrt(k))
    if profile == "qkv-multiscale":
        # Illustrative Q:K:V = 4:1:1; RMS anchors from layer-0 decoded weights.
        std[:2*n//3], std[2*n//3:5*n//6], std[5*n//6:] = .02325, .00215, .00010
    elif profile != "progressive":
        raise ValueError("unknown weight profile")
    std *= np.exp(rng.normal(0, .35, n))
    w = torch.from_numpy((rng.standard_normal((n,k)) * std[:,None]).astype(np.float32))
    s1 = (w.abs().amax(1) / 119).clamp_min(2.**-24).half()
    groups = (w / s1[:,None].float()).round().clamp(-119,119).reshape(n,-1,128)
    lo, hi = groups.amin(-1), groups.amax(-1)
    s = ((hi-lo)/15).round().clamp_min(1).int()
    z = (-lo/s).round().clamp(0,15).int()
    qmin = (z - 128 // s).clamp_min(0)
    qmax = torch.minimum((z + 127 // s).clamp_max(15), 255 // s)
    q = ((groups / s[:,:,None]).round().int() + z[:,:,None]).clamp(qmin[:,:,None], qmax[:,:,None])
    return [*pack(q.reshape(n,k), s, z), s1]
