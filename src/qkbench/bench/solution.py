"""Build a SOL-style Solution and run it in an input-only subprocess."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from qkbench.harness.sandbox import Session, clean_environment
from qkbench.harness.gpu_state import idle, inventory
from .catalog import ROOT
from .sol.solution import Solution


class Runner(Session):
    def __init__(self, solution, device, timeout=240):
        self.solution, self.device, self.timeout = solution, device, timeout
        self.process = None

    def __enter__(self):
        if self.device == "cuda":
            selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not selected.isdecimal():
                raise ValueError("set CUDA_VISIBLE_DEVICES to one permitted physical GPU index")
            xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=10)
            index = int(selected)
            cards = ET.fromstring(xml).findall("gpu")
            if (
                index >= len(cards)
                or "H100" not in cards[index].findtext("product_name", "")
                or not idle(inventory(xml)[index])
            ):
                raise RuntimeError("selected H100 is unavailable; no CUDA context started")
        self.temp = tempfile.TemporaryDirectory(prefix="quantbench-")
        self.directory = Path(self.temp.name)
        self.log = (self.directory / "worker.log").open("w+")
        try:
            for f in self.solution.sources:
                p = self.directory / "submission" / f.path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f.content)
            shutil.copyfile(Path(__file__).with_name("worker.py"), self.directory / "worker.py")
            runtime = self.directory / "runtime/qkbench"
            (runtime / "harness").mkdir(parents=True)
            for name in (
                "__init__.py",
                "harness/__init__.py",
                "harness/gpu_state.py",
                "harness/timing.py",
                "harness/failures.py",
            ):
                shutil.copyfile(ROOT / "src/qkbench" / name, runtime / name)
            env = clean_environment(self.directory)
            for k in ("CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "MAX_JOBS", "LD_PRELOAD"):
                if k in os.environ:
                    env[k] = os.environ[k]
            self.process = subprocess.Popen(
                [sys.executable, "-u", "worker.py", self.device],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                start_new_session=True,
                cwd=self.directory,
                env=env,
            )
            return self
        except BaseException:
            self.__exit__()
            raise

    def rpc(self, action, **kwargs):
        reply = self.request(dict(action=action, **kwargs))
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply["value"]


def official_solution(source, task="gemm", *, adapter=None):
    from .kv4_baseline import DEFAULT_ADAPTER, DIGESTS, adapt

    if adapter is not None and (task != "kv4" or adapter not in DIGESTS):
        raise ValueError("adapter must be gpu-v1 or original and requires task kv4")
    rev = "02b2925aa6fa3b92b06316a1524b7f38922cd9c8"

    def upstream(path):
        return subprocess.check_output(["git", "-C", str(source), "show", f"{rev}:{path}"], text=True)

    import ast

    flags = {}
    for node in ast.parse(upstream("kernels/setup.py")).body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("CXX_FLAGS", "NVCC_FLAGS")
        ):
            flags[node.targets[0].id] = ast.literal_eval(node.value)
    sources = []
    if task == "kv4":
        from .catalog import KV4
        folder = "kernels/csrc/fused_attention/fused_attention_pure_dense"
        files = subprocess.check_output(["git", "-C", str(source), "ls-tree", "--name-only",
                                         rev + ":" + folder], text=True).splitlines()
        for name in files:
            if not name.endswith((".cpp", ".cu", ".cuh", ".h", ".hpp")):
                continue
            body = upstream(folder + "/" + name)
            if name == "fused_attention.cpp":
                start = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"
                binding = (ROOT / "benchmark/solutions/kv4_binding.inc").read_text()
                if body.count(start) != 1:
                    raise ValueError("unexpected upstream binding")
                body = body.replace(start, start + "\n" + binding)
            sources.append(dict(path=name, content=body))
        sources.append(dict(path="LICENSE", content=upstream("LICENSE")))
        cuda = ["--threads=4" if v == "--threads=32" else v for v in flags["NVCC_FLAGS"]]
        original = Solution(name="qserve_official_kv4", definition=KV4, author="MIT HAN Lab / qkbench binding",
                        description=f"OmniServe {rev}; native pure_dense with page-index adapter",
                        spec=dict(languages=["cuda_cpp"], target_hardware=["LOCAL"],
                                  entry_point="fused_attention.cpp::run", binding="torch",
                                  compile_options=dict(cflags=flags["CXX_FLAGS"], cuda_cflags=cuda)), sources=sources)
        # Share the transformation with replay of archived JSON packages.
        from .catalog import digest
        version = adapter or DEFAULT_ADAPTER
        result = (original if version == "original"
                  else Solution.model_validate(adapt(original.model_dump(mode="json"))))
        if digest(result.model_dump(mode="json")) != DIGESTS[version]:
            raise ValueError(f"Unexpected KV4 {version} package. Check upstream revision and adapter sources.")
        return result
    if task == "swiglu":
        for f in ("activation_kernels.cu", "fused_kernels.cu", "dispatch_utils.h", "utils.cuh", "reduction_utils.cuh"):
            sources.append(dict(path=f, content=upstream("kernels/csrc/" + f)))
        sources.append(dict(path="pybind.cpp", content=(ROOT / "benchmark/solutions/swiglu_binding.cpp").read_text()))
        sources.append(dict(path="LICENSE", content=upstream("LICENSE")))
        return Solution(
            name="qserve_official_swiglu", definition="qserve_swiglu_dynamic_a8", author="MIT HAN Lab / qkbench binding",
            description=f"OmniServe {rev}; original silu_and_mul and invoke_quant; intermediate allocated inside run",
            spec=dict(languages=["cuda_cpp"], target_hardware=["LOCAL"], entry_point="pybind.cpp::run", binding="torch",
                      compile_options=dict(cflags=flags["CXX_FLAGS"], cuda_cflags=flags["NVCC_FLAGS"])), sources=sources,
        )
    for f in ("pybind.cpp", "gemm_cuda.cu", "gemm_cuda.h"):
        body = upstream("kernels/csrc/qgemm/w4a8_per_group/" + f)
        if f == "pybind.cpp":
            body = body.replace('"gemm_forward_cuda"', '"run"')
        sources.append(dict(path=f, content=body))
    sources.append(dict(path="LICENSE", content=upstream("LICENSE")))
    return Solution(
        name="qserve_official_g128",
        definition="qserve_w4a8_g128_gemm",
        author="MIT HAN Lab",
        description=f"OmniServe {rev}; only Python export name changed in pybind.cpp",
        spec=dict(
            languages=["cuda_cpp"],
            target_hardware=["LOCAL"],
            entry_point="pybind.cpp::run",
            binding="torch",
            compile_options=dict(cflags=flags["CXX_FLAGS"], cuda_cflags=flags["NVCC_FLAGS"]),
        ),
        sources=sources,
    )
