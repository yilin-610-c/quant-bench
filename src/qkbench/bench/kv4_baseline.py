"""The KV4 baseline adapters share the pinned upstream attention implementation."""
from copy import deepcopy

from .catalog import ROOT

DEFAULT_ADAPTER = "gpu-v1"
DIGESTS = {
    "gpu-v1": "58b049ef7a43301e04b1c4ecb9aba27362d145c0b95e0536f1b553dc48ca1ac8",
    "original": "256d757b69f48ae9f1675c8584b1fa17b5d8c809cc0b3f152ac69e12ad266625",
}
HERE = ROOT / "benchmark/solutions/kv4_gpu_v1"
DECLARATION = """#include <c10/cuda/CUDAException.h>
void launch_prepare_kv4(const int32_t*,const int32_t*,int64_t*,int32_t*,int,int,int64_t,int64_t,int,cudaStream_t);
"""


def adapt(solution):
    """Return a GPU-adapted copy of an original 02b2925 baseline package."""
    solution = deepcopy(solution)
    binding = (HERE / "return_binding.inc").read_text()
    old = (HERE.parent / "kv4_binding.inc").read_text()
    source, = (f for f in solution["sources"] if f["path"] == "fused_attention.cpp")
    start = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
    if source["content"].count(start + old) != 1:
        raise ValueError("Expected exactly one original QServe KV4 binding")
    source["content"] = source["content"].replace(start + old, DECLARATION + start + binding)
    solution["sources"].append(dict(path="prepare_pages.cu", content=(HERE / "prepare_pages.cu").read_text()))
    solution["spec"]["destination_passing_style"] = False
    solution.update(name="qserve_kv4_gpu_adapter_v1", author="MIT HAN Lab / benchmark adapter",
                    description="OmniServe 02b2925. GPU page table, bounded short-context dispatch, return tensor.")
    return solution
