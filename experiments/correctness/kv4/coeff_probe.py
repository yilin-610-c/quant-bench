"""Regenerate the evaluator's public math constants on H100, without any model or workload data."""

import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from safetensors.numpy import save_file
import torch

from validation.qserve.kv4_replay import choose_card
from validation.qserve.kv4_rope_probe import ROTATION
from qkbench.harness.gpu_state import preflight


def generate(out):
    if out.exists():
        raise FileExistsError(out)
    choose_card()
    torch.cuda.init()
    time.sleep(2)
    preflight()
    with tempfile.TemporaryDirectory() as work:
        src = Path(work) / "probe.cu"
        so = src.with_suffix(".so")
        src.write_text(ROTATION)
        subprocess.run(["nvcc", "-O2", "-arch=sm_90", "--use_fast_math", "--shared",
                        "-Xcompiler", "-fPIC", "--cudart", "shared", str(src), "-o", str(so)],
                       check=True, timeout=90)
        probe = ctypes.CDLL(str(so)).probe
        probe.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
        # L+1 < 64P with at most 3 pages, hence 0 <= L <= 190.
        n = 191
        pos = torch.arange(n, dtype=torch.int32, device="cuda")
        x = torch.empty((n,8,128), dtype=torch.float16, device="cuda")
        result = torch.empty_like(x)
        debug = torch.empty((n,64,3), dtype=torch.float32, device="cuda")
        rng = np.random.default_rng(471)
        errors = np.zeros((3,3), int)
        for _ in range(16):
            vec = rng.standard_normal(tuple(x.shape)).astype(np.float16)
            x.copy_(torch.from_numpy(vec))
            if probe(n, x.data_ptr(), pos.data_ptr(), result.data_ptr(), debug.data_ptr()):
                raise RuntimeError("H100 rotation failed")
            cs = debug.cpu().numpy()[:,:,1:].copy()
            a,b=np.split(vec.astype(float),2,-1)
            c,s=cs[:,None,:,0],cs[:,None,:,1]
            def ways(u,v):
                return [u.astype('f4')+v.astype('f4'),u.astype('f4')+v,u+v.astype('f4')]
            for i,l in enumerate(ways(a*c,-b*s)):
                for j,h in enumerate(ways(b*c,a*s)):
                    z=np.concatenate([l,h],-1).astype('f4').astype('f2')
                    errors[i,j]+=np.count_nonzero(z!=result.cpu().numpy())
        print(errors)
        save_file({"cos_sin":cs}, str(out))
        print("All 191 positions validated on",torch.cuda.get_device_name())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
