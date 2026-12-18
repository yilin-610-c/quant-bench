"""H100-only write probe. The process receives input tensors, no Oracle or next token."""

import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import torch
from qkbench.harness import gpu_state
from kv4_replay import choose_card, get, put
from kv4_rope_probe import ROTATION


def compile_kernel(folder, src, name, types, flags=()):
    cu = folder / (name + ".cu")
    cu.write_text(src)
    so = cu.with_suffix(".so")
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
            str(cu),
            "-o",
            str(so),
        ],
        check=True,
        timeout=100,
    )
    fn = getattr(ctypes.CDLL(str(so)), name)
    fn.argtypes = [ctypes.c_int if t == "i" else ctypes.c_void_p for t in types]
    fn.restype = ctypes.c_int
    return fn


def capture(batch, append, probe):
    x, ids, n, cache = (torch.from_numpy(batch[key]).cuda() for key in ("x", "ids", "n", "cache"))
    host = (x, ids, n, cache)
    m, p = len(x), ids.shape[2]
    if not (
        x.shape == (m, 6144)
        and ids.shape == (m, 2, p)
        and n.shape == (m,)
        and cache.shape[1:] == (34816,)
        and [t.dtype for t in host] == [torch.float16, torch.int32, torch.int32, torch.int8]
        and all(t.is_contiguous() for t in host)
        and int(ids.min()) >= 0
        and int(ids.max()) < len(cache)
        and int(n.min()) >= 0
        and int(n.max()) < p * 64
    ):
        raise ValueError("unexpected input layout")

    def once():
        pages = cache.clone()
        trace = torch.full((m, 16, 128), float("nan"), device="cuda", dtype=torch.float16)
        torch.cuda.synchronize()
        if append(m, p, x.data_ptr(), ids.data_ptr(), n.data_ptr(), pages.data_ptr(), trace.data_ptr()):
            raise RuntimeError("append failed")
        return pages.cpu().numpy().view(np.uint8), trace.cpu().numpy()

    pages, trace = once()
    pages2, trace2 = once()
    if (
        not np.array_equal(pages, pages2)
        or trace.tobytes() != trace2.tobytes()
        or not np.isfinite(trace).all()
    ):
        raise ValueError("repeat mismatch or incomplete trace")
    # Existing fast path is recomputed independently, on the same K input.
    key = x[:, 4096:5120].contiguous()
    fast = torch.empty_like(key)
    debug = torch.empty((m, 64, 3), device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    if probe(m, key.data_ptr(), n.data_ptr(), fast.data_ptr(), debug.data_ptr()):
        raise RuntimeError("fast probe failed")
    if any(
        z.cpu().numpy().tobytes() != batch[k].tobytes()
        for z, k in zip(host, ("x", "ids", "n", "cache"), strict=True)
    ):
        raise ValueError("changed input")
    return dict(pages=pages, trace=trace, fast=fast.cpu().numpy().reshape(m, 8, 128))


def main():
    src = Path(__file__).with_name("kv4_append.cu").read_text()
    folder = Path("cases")
    index = get(folder / "manifest.json")
    dest = Path("device")
    if (dest / "complete.json").exists():
        raise FileExistsError("an existing capture is immutable")
    choose_card()
    torch.cuda.init()
    time.sleep(2)
    gpu_state.preflight()
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as root:
        write = compile_kernel(Path(root), src, "append", "iippppp", ("--fmad=false",))
        probe = compile_kernel(Path(root), ROTATION, "probe", "ipppp", ("--use_fast_math",))
        for name, case in index["panel"].items():
            with np.load(folder / (name + ".npz")) as a:
                if (
                    hashlib.sha256(
                        b"".join(a[k].tobytes() for k in ("x", "ids", "n", "cache"))
                    ).hexdigest()
                    != case["key"]
                ):
                    raise ValueError("case changed")
                result = capture(a, write, probe)
                np.savez_compressed(dest / (name + ".npz"), **result)
    env = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1],
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
    )
    put(
        dest / "complete.json",
        dict(**index, repetitions=2, environment=env, source=hashlib.sha256(src.encode()).hexdigest()),
    )
    print("Captured", len(index["panel"]), "batches", env, flush=True)


if __name__ == "__main__":
    main()
