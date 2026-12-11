"""Build just the unchanged per-group extension in a private directory on H100."""
import ast
import sys
from pathlib import Path

from torch.utils.cpp_extension import load

root = Path(sys.argv[1]).resolve()
source = root / "src"
flags = {}
for stmt in ast.parse((root / "setup.py").read_text()).body:
    if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
        key = stmt.targets[0].id
        if key in ("CXX_FLAGS", "NVCC_FLAGS"):
            flags[key] = ast.literal_eval(stmt.value)
load(name="r1_qserve_g128", sources=[str(source / f) for f in ("pybind.cpp", "gemm_cuda.cu")],
     build_directory=str(root / "build"), extra_cflags=flags["CXX_FLAGS"],
     extra_cuda_cflags=flags["NVCC_FLAGS"], verbose=True)
