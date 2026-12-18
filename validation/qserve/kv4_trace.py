"""Temporary observation points for the two archived discrepancies, never used by the benchmark."""

from collections import Counter
import json
import os

from qkbench.bench.solution import Solution

# Trace the first request, KV head 6 at 128 and KV head 7 at 63. Only record its writer.
TARGET = "(blockIdx.y == 0 && ((%s == 128 && blockIdx.x == 24) || (%s == 63 && blockIdx.x == 28)))"


def insert(body, anchor, text):
    if body.count(anchor) != 1:
        raise ValueError("expected the archived OmniServe source")
    return body.replace(anchor, text + "\n" + anchor)


def instrument(sol):
    payload = sol.model_dump(mode="json")
    files = {s["path"]: s for s in payload["sources"]}
    src = files["decoderMaskedMultiheadAttentionTemplate.hpp"]
    test = TARGET % ("tlength", "tlength")
    for label, anchor in [
        ("pre", "T *q_smem_ = reinterpret_cast<T *>(smem_);"),
        ("rot", "half *k_scale_block_ptr = reinterpret_cast<half *>"),
    ]:
        src["content"] = insert(
            src["content"],
            anchor,
            r"""
        if (is_valid_qk_vec && TARGET && sizeof(T)==2) {
            for(unsigned t=0; t<QK_VEC_SIZE; ++t) {
                printf("KB4 LABEL %u %u %u\n", (unsigned)tlength,(unsigned)qk_vec_idx+t,
                     (unsigned)reinterpret_cast<const unsigned short*>(&k)[t]);
            }
        }
        """.replace("TARGET", test).replace("LABEL", label),
        )
    src["content"] = insert(
        src["content"],
        "*k_scale_cur_ptr = (*k_sz_smem).x;",
        r"""
        if (tidx==0 && TARGET) {
          printf("KB4 stats %u %u %u %u %u %u\n",(unsigned)tlength,
           __float_as_uint(k_min),__float_as_uint(k_max),
           (unsigned)__half_as_ushort((*k_sz_smem).x),(unsigned)__half_as_ushort((*k_sz_smem).y),
           __float_as_uint(k_scale_orig_quant));
        }
        """.replace("TARGET", test),
    )
    util = files["decoderMaskedMultiheadAttentionUtils.h"]
    util["content"] = insert(
        util["content"],
        "return {cos(inv_freq), sin(inv_freq)};",
        r"""
        if (TARGET) {
            printf("KB4 coef %u %u %u %u %u\n", (unsigned)t_step,(unsigned)zid,
            __float_as_uint(inv_freq),__float_as_uint(cos(inv_freq)),__float_as_uint(sin(inv_freq)));
        }
        """.replace("TARGET", TARGET % ("t_step", "t_step")),
    )
    binding = files["fused_attention.cpp"]
    anchor = "128,500000.f,true,true,true));"
    if binding["content"].count(anchor) != 1:
        raise ValueError("unexpected adapter")
    binding["content"] = binding["content"].replace(
        anchor, anchor + "\n  cudaDeviceSynchronize(); fflush(stdout);"
    )
    return Solution.model_validate(payload)


def capture(runner, mark, target, item):
    fd = runner.log.fileno()
    text = os.pread(fd, os.fstat(fd).st_size - mark, mark).decode(errors="replace")
    parsed = Counter(line for line in text.splitlines() if line.startswith("KB4 "))
    meta = [
        dict(field=line.split()[1], values=[int(i) for i in line.split()[2:]], count=count)
        for line, count in sorted(parsed.items())
    ]
    (target / (item + ".trace.json")).write_text(json.dumps(meta))
    if not meta:
        raise ValueError("missing observations")
