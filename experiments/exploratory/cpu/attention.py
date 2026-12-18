"""Build the two representations once per logical QKV sample. CPU checks only."""
from common import np, fixtures, gemm, gemm_cases, save
from attention_reference import run, read

P = 64
case = next(c for c in gemm_cases if c.axes["M"] == 1024 and c.projection == "qkv_proj"
            and c.purpose == "performance")


def make_cache(streams, bits, ids):
    lim = (1 << (bits - 1)) - 1
    codes = np.full((int(ids.max()) + 1, P, 8, 128), lim, np.int8)
    scales = np.full(codes.shape[:3], 1 / lim, np.float16)
    logical = []
    for b, src in enumerate(streams):
        peak = np.abs(src.astype(np.float32)).max(-1)
        scale = np.where(peak > 0, peak / lim, 1).astype(np.float16)
        assert np.all(np.isfinite(scale) & (scale > 0))
        vals = np.rint(src.astype(np.float32) / scale[..., None].astype(np.float32))
        vals = vals.clip(-lim, lim).astype(np.int8)
        logical.append(vals.astype(np.float64) * scale[..., None].astype(np.float64))
        for t in range(len(src)):
            page = ids[b, t // P]
            codes[page, t % P] = vals[t]
            scales[page, t % P] = scale[t]
    if bits == 4:
        u = codes.view(np.uint8)
        codes = (u[..., 0::2] & 15) | ((u[..., 1::2] & 15) << 4)
    for b, src in enumerate(streams):
        used = ids[b, :(len(src) + P - 1) // P]
        assert np.array_equal(read(codes, scales, used, len(src)), logical[b])
    return codes, scales, logical


def dense(q, keys, values):
    # No paging or byte unpacking. One logical sequence and head at a time.
    result = np.empty_like(q, dtype=np.float64)
    for b, query in enumerate(q.astype(np.float64)):
        for h in range(32):
            logits = keys[b][:, h // 4] @ query[h] / np.sqrt(128.)
            prob = np.exp(logits - max(logits))
            result[b, h] = (prob @ values[b][:, h // 4]) / sum(prob)
    return result


def run_pair(src, lengths, seed):
    q = np.stack([x[-1, :4096].reshape(32, 128) for x in src])
    k = [x[:, 4096:5120].reshape(-1, 8, 128) for x in src]
    v = [x[:, 5120:].reshape(-1, 8, 128) for x in src]
    n = (lengths + P - 1) // P
    ids = np.full((len(src), max(n)), -1, np.int32)
    valid = np.arange(max(n))[None, :] < n[:, None]
    linear = np.arange(sum(n), dtype=np.int32)
    ids[valid] = linear[::-1]
    sequential = ids.copy()
    sequential[valid] = linear
    raw = dense(q, [a.astype(np.float64) for a in k], [a.astype(np.float64) for a in v])
    for bits in (4, 8):
        kc, sk, dk = make_cache(k, bits, ids)
        vc, sv, dv = make_cache(v, bits, ids)
        target = dense(q, dk, dv)
        oracle = target.astype(np.float16)

        def assess(out):
            assert out.shape == oracle.shape and out.dtype == oracle.dtype and np.isfinite(out).all()
            err = abs(out.astype(np.float64) - oracle.astype(np.float64))
            # A screening rule for this CPU check. No final GPU tolerance is set.
            return int(np.count_nonzero(err > 1e-3 + 1e-3 * abs(oracle.astype(np.float64)))), float(err.max())

        args = (q, kc, vc, sk, sv)
        bad, maximum = assess(run(*args, ids, lengths))
        # Swapping two valid K/V pairs within each sequence is mathematically neutral.
        reordered = []
        for tensor in (kc, vc, sk, sv):
            copy = tensor.copy()
            copy[:, :2] = tensor[:, [1, 0]]
            # A 65- or 129-token request has just one valid item in the last page.
            for b, length in enumerate(lengths):
                if int(length) % P == 1:
                    last = ids[b, n[b] - 1]
                    copy[last] = tensor[last]
            reordered.append(copy)
        valid_reorder, _ = assess(run(q, *reordered, ids, lengths))
        assert not valid_reorder
        wrong_page, _ = assess(run(*args, sequential, lengths))
        wrong_tail, _ = assess(run(*args, ids, n * P))
        swap = ""
        if bits == 4:
            wrong_k = (kc << 4) | (kc >> 4)
            swap, _ = assess(run(q, wrong_k, vc, sk, sv, ids, lengths))
        assert bad == 0 and wrong_page and wrong_tail and (bits == 8 or swap)
        yield dict(seed=seed, length_a=lengths[0], length_b=lengths[1], bits=bits,
                   values=oracle.size, outside=bad, max_abs=maximum, reorder_outside=valid_reorder,
                   page_outside=wrong_page, padding_outside=wrong_tail, swapped_k_outside=swap,
                   relative_l2_to_fp16_source=float(np.linalg.norm(target - raw) / np.linalg.norm(raw)))


if __name__ == "__main__":
    rows = []
    for seed in (438, 21501, 21502, 21503):
        _, (y,) = fixtures.make(gemm, case, seed)
        qkv = y.numpy()
        pos = 0
        for pair in [(63, 64), (65, 127), (128, 129)]:
            streams = []
            for length in pair:
                streams.append(qkv[pos:pos + length])
                pos += length
            rows.extend(run_pair(streams, np.array(pair, dtype=np.int32), seed))
    save("attention", rows)
    for bits in (4, 8):
        part = [r for r in rows if r["bits"] == bits]
        print(bits, len(part), "max abs", max(r["max_abs"] for r in part),
              "mean relative L2", np.mean([r["relative_l2_to_fp16_source"] for r in part]))
