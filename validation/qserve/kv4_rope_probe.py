"""Independent H100 evaluation of the rotation only. No access to candidate output buffers."""

import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch
from qkbench.harness import gpu_state
from kv4_replay import choose_card, inputs, get, put

ROTATION = r"""
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void paired_rotation(const half *k, const int *positions, half *rotated, float *debug,
                                int width, float base) {
    const int pair = threadIdx.x;
    const int row = blockIdx.x, head = blockIdx.y;
    const int i = (row * 8 + head) * width + pair;
    const float angle = float(positions[row]) / powf(base, float(2 * pair) / float(width));
    const float c = cosf(angle), s = sinf(angle);
    const float a = __half2float(k[i]), b = __half2float(k[i + width/2]);
    rotated[i] = __float2half_rn(c * a - s * b);
    rotated[i + width/2] = __float2half_rn(c * b + s * a);
    if (head == 0) {
        int j = (row * 64 + pair) * 3;
        debug[j] = angle; debug[j+1] = c; debug[j+2] = s;
    }
}
extern "C" int probe(int rows, const half *k, const int *positions, half *rotated, float *debug) {
    paired_rotation<<<dim3(rows, 8), 64>>>(k, positions, rotated, debug, 128, 500000.f);
    return (int)cudaDeviceSynchronize();
}
"""


def main(archive, out):
    plan = get(out / "study.json")
    batch = list(inputs(archive, plan, ["calibration", "validation", "dev", "holdout", "fresh"]))
    lengths = [len(m["histories"]) for m, _, _ in batch]
    keys = torch.cat([a[0][:, 4096:5120] for _, a, _ in batch]).contiguous()
    pos = torch.cat([a[2] for _, a, _ in batch]).contiguous()
    if keys.shape != (len(pos), 1024) or keys.dtype != torch.float16 or pos.dtype != torch.int32:
        raise ValueError("invalid K inputs")
    choose_card()
    torch.cuda.init()
    time.sleep(2)
    gpu_state.preflight()
    dst = out / "raw/rotation"
    dst.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        piece = Path(work) / "probe.cu"
        piece.write_text(ROTATION)
        for mode, flags in (("standard", []), ("fast", ["--use_fast_math"])):
            lib = piece.with_name(f"{mode}.so")
            subprocess.run(
                [
                    "nvcc",
                    "-arch=sm_90",
                    "-O2",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    "--cudart",
                    "shared",
                    *flags,
                    str(piece),
                    "-o",
                    str(lib),
                ],
                check=True,
                timeout=90,
            )
            kernel = ctypes.CDLL(str(lib)).probe
            kernel.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
            kernel.restype = ctypes.c_int
            k, h = keys.cuda(), pos.cuda()
            rotated = torch.empty_like(k)
            debug = torch.empty((len(k), 64, 3), device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
            code = kernel(len(k), k.data_ptr(), h.data_ptr(), rotated.data_ptr(), debug.data_ptr())
            if code:
                raise RuntimeError(f"rotation failed {code}")
            rot = rotated.cpu().numpy().reshape(-1, 8, 128)
            coefs = debug.cpu().numpy()
            if not np.isfinite(rot).all() or not np.isfinite(coefs).all():
                raise ValueError("nonfinite rotation")
            cuts = np.cumsum(lengths)[:-1]
            blocks = {m["id"]: x for (m, _, _), x in zip(batch, np.split(rot, cuts), strict=True)}
            blocks.update(
                {
                    "angle-" + m["id"]: x
                    for (m, _, _), x in zip(batch, np.split(coefs, cuts), strict=True)
                    if m["id"] in ("calibration-23-0", "validation-22-0")
                }
            )
            np.savez_compressed(dst / (mode + ".npz"), **blocks)
    put(
        dst / "complete.json",
        dict(
            protocol=plan["protocol"],
            inputs={m["id"]: m["inputs"] for m, _, _ in batch},
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            nvcc=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1],
        ),
    )
    print("rotation probe", len(batch), len(k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    opts = ap.parse_args()
    main(opts.archive, opts.out)
