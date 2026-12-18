"""Build the original dense extension without importing the rest of OmniServe."""
import ast
from pathlib import Path
from torch.utils.cpp_extension import load

base = Path("kernels").resolve()
src = base/"csrc/fused_attention/fused_attention_pure_dense"
out = Path("data/build").resolve()
out.mkdir(exist_ok=True)
flags = {}
for node in ast.parse((base/"setup.py").read_text()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        key = node.targets[0].id
        if key in ("CXX_FLAGS","NVCC_FLAGS"):
            flags[key] = ast.literal_eval(node.value)
files = ["fused_attention.cpp","decoderMaskedMultiheadAttention.cu","update_kv_cache.cu","input_metadata_helper.cu"]
cuda = ["--threads=4" if v=="--threads=32" else v for v in flags["NVCC_FLAGS"]]
lib = load(name="fused_attention_pure_dense",sources=[str(src/p) for p in files],
           build_directory=str(out),extra_cflags=flags["CXX_FLAGS"],extra_cuda_cflags=cuda,verbose=True)
print(lib.single_query_attention.__doc__)
