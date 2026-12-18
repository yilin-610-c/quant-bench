"""Create the GPU page-table adapter from the archived OmniServe 02b2925 solution."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECLARATION = """#include <c10/cuda/CUDAException.h>
void launch_prepare_kv4(const int32_t*,const int32_t*,int64_t*,int32_t*,int,int,int64_t,int64_t,int,cudaStream_t);
"""


def adapt(solution):
    binding = (HERE / "return_binding.inc").read_text()
    old = (HERE.parents[2] / "benchmark/solutions/kv4_binding.inc").read_text()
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = adapt(json.loads(args.original.read_text()))
    with args.output.open("x") as stream:
        json.dump(result, stream)
