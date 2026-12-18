"""Draft paged decode reference. See attention.md for the proposed interface."""
import numpy as np


def read(cache, scales, ids, length):
    raw = cache[ids].reshape(-1, 8, cache.shape[-1])[:length]
    gain = scales[ids].reshape(-1, 8, 1)[:length]
    if raw.dtype == np.uint8:
        # Even feature first and low nibble first, symmetric signed INT4.
        nibbles = np.stack([raw & 15, raw >> 4], -1).reshape(length, 8, 128)
        raw = ((nibbles.astype(np.int16) + 8) % 16) - 8
    return raw.astype(np.float32) * gain.astype(np.float32)


def run(q, k, v, sk, sv, page_ids, lengths):
    outputs = []
    for b, length in enumerate(lengths):
        ids = page_ids[b, :(int(length) + 63) // 64]
        key = read(k, sk, ids, length)
        value = read(v, sv, ids, length)
        query = q[b].reshape(8, 4, 128).astype(np.float32)
        scores = np.einsum("hgd,thd->hgt", query, key) * np.float32(128**-0.5)
        p = np.exp(scores - scores.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        outputs.append(np.einsum("hgt,thd->hgd", p, value).reshape(32, 128))
    return np.stack(outputs).astype(np.float16)
