"""Staged in the worker without task definitions, policy, seeds or expected outputs."""

import ast
import importlib.metadata
import platform
import subprocess
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from qkbench.harness import gpu_state
from qkbench.harness.timing import Timer

HERE = Path.cwd()
SOURCE = HERE / "submission"
sys.path.insert(0, str(SOURCE))


class Worker:
    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.args = []
        self.outputs = []

    def build(self, spec, key, stateful=False, settle=False):
        if self.cuda:
            if not torch.cuda.get_device_name().startswith("NVIDIA H100"):
                raise ValueError("measurement protocol requires H100")
            self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_stream(torch.cuda.default_stream())
            if stateful or settle:
                import time
                time.sleep(2)  # let initialization activity age out before the standard preflight

        observation = gpu_state.preflight() if self.cuda else None
        self.base = torch.cuda.memory_stats().get("requested_bytes.all.current") if self.cuda else None
        if (
            not set(spec["languages"]) <= {"pytorch", "triton", "cuda_cpp"}
            or "LOCAL" not in spec["target_hardware"]
        ):
            raise ValueError("supported: LOCAL PyTorch, Triton, or Torch-bound cuda_cpp")
        file, symbol = spec["entry_point"].split("::")
        if symbol != "run":
            raise ValueError("entry point must export run")
        for path in SOURCE.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [v.name for v in node.names] + [getattr(node, "module", "") or ""]
                    if any(set(n.split(".")) & {"oracle", "reference", "expectations"} for n in names):
                        raise ValueError("private/reference import in submission")
        if file.endswith(".py"):
            descriptor = importlib.util.spec_from_file_location("submission_entry", SOURCE / file)
            module = importlib.util.module_from_spec(descriptor)
            sys.modules[descriptor.name] = module
            descriptor.loader.exec_module(module)
        else:
            from torch.utils.cpp_extension import load

            flags = spec.get("compile_options") or {}
            paths = [
                str(p) for p in sorted(SOURCE.rglob("*")) if p.suffix in (".cpp", ".c", ".cc", ".cu", ".cxx")
            ]
            module = load(
                name="submission_" + key[:16],
                sources=paths,
                extra_cflags=flags.get("cflags", []),
                extra_cuda_cflags=flags.get("cuda_cflags", []),
                extra_ldflags=flags.get("ld_flags", []),
                extra_include_paths=[str(SOURCE)],
                # Let PyTorch attach compiler diagnostics to a failed build.
                verbose=False,
            )
        self.native = not file.endswith(".py")
        self.fn = getattr(module, symbol)
        self.dps = spec["destination_passing_style"]
        if self.cuda:
            return dict(
                gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,
                torch=torch.__version__,
                sm=list(torch.cuda.get_device_capability()),
                preflight=observation,
                triton=importlib.metadata.version("triton"),
                python=platform.python_version(),
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip().splitlines()[-1],
                arch_list=os.environ.get("TORCH_CUDA_ARCH_LIST"),
                allocator="PyTorch CUDA",
            )
        return {"device": "cpu", "torch": torch.__version__}

    def stage(self, inputs, outputs):
        ts = load_file(str(HERE / "inputs.safetensors"))
        if len(inputs) == len(self.args) and all(
            ts[k].shape == v.shape and ts[k].dtype == v.dtype for k, v in zip(inputs, self.args)
        ):
            # Reuse addresses while changing their contents to expose stale caches.
            for k, v in zip(inputs, self.args):
                v.copy_(ts[k])
        else:
            self.args = [ts[k].to(self.device) for k in inputs]
        self.outputs = [
            torch.empty(shape, device=self.device, dtype=getattr(torch, dtype)) for shape, dtype in outputs
        ]
        if any(not x.is_contiguous() or x.data_ptr() % 16 for x in self.args):
            # A safetensors slice can start at a nonaligned storage offset on CPU.
            self.args = [x.clone(memory_format=torch.contiguous_format) for x in self.args]
        if any(x.data_ptr() % 16 for x in self.args + self.outputs):
            raise ValueError("unaligned runtime buffer")
        if self.cuda:
            torch.cuda.synchronize()

    def invoke(self):
        if self.dps:
            self.fn(*self.args, *self.outputs)
            return self.outputs
        result = self.fn(*self.args)
        return [result] if isinstance(result, torch.Tensor) else list(result)

    def capture(self, values, name):
        if len(values) != len(self.outputs):
            raise ValueError("incorrect output count")
        for v, target in zip(values, self.outputs, strict=True):
            if (
                v.shape != target.shape
                or v.dtype != target.dtype
                or v.device != self.device
                or not v.is_contiguous()
                or v.data_ptr() % 16
            ):
                raise ValueError("incorrect output structure/device/layout")
        save_file({str(i): v.detach().cpu().clone() for i, v in enumerate(values)}, str(HERE / name))

    def observe(self, stateful):
        """Record calls during verification only. A native binding still needs source review."""
        events = set()
        def trace(frame, event, arg):
            if event == "call":
                module = frame.f_globals.get("__name__", "") or ""
                name = frame.f_code.co_name
                if module.startswith("triton.runtime") and name == "run":
                    events.add("triton.run")
                if module.split(".")[0] in {"flashinfer", "flash_attn", "xformers", "vllm", "cutlass"}:
                    events.add(module.split(".")[0])
            if event == "c_call" and frame.f_code.co_filename.startswith(str(SOURCE)):
                if (getattr(arg, "__module__", "") or "").startswith("torch") or isinstance(
                        getattr(arg, "__self__", None), torch.Tensor):
                    events.add("torch."+arg.__name__)
        # Only trace the second invocation, after compilation.
        self.trace = trace
        try:
            self.verify_decode() if stateful else self.verify()
        finally:
            self.trace = None
            sys.setprofile(None)
        return dict(entry="torch-binding" if self.native else "python", calls=sorted(events))

    def checked_call(self, replay):
        if replay and getattr(self, "trace", None):
            sys.setprofile(self.trace)
        try:
            return self.invoke()
        finally:
            if replay and getattr(self, "trace", None):
                sys.setprofile(None)

    def verify_decode(self):
        # Isolated from verify() and measure(): only this task can return an updated input.
        frozen = [t.clone() for t in self.args]
        cache = self.args[3]
        for i, fill in enumerate((float("nan"), float("inf"))):
            cache.copy_(frozen[3])
            self.outputs[0].fill_(fill)
            self.capture(self.checked_call(i), f"result{i}.safetensors")
            for before, after in zip(frozen[:3], self.args[:3], strict=True):
                if not torch.equal(before.view(torch.uint8), after.view(torch.uint8)):
                    raise ValueError("candidate mutated read-only decode input")
            if cache.shape != frozen[3].shape or not cache.is_contiguous():
                raise ValueError("cache reshaped")
            save_file({"Cache": cache.cpu().clone()}, str(HERE / f"state{i}.safetensors"))
        cache.copy_(frozen[3])
        return True

    def probe_decode(self):
        """H100 timing with state reset and byte checks outside the events."""
        if not self.cuda or len(self.args) != 4 or len(self.outputs) != 1:
            raise ValueError("requires a verified GPU KV4 case")
        frozen = [x.clone() for x in self.args]
        post = load_file(str(HERE / "state0.safetensors"))["Cache"].to(self.device)
        answer = load_file(str(HERE / "result0.safetensors"))["0"].to(self.device)
        if torch.equal(post, frozen[3]):
            raise ValueError("no visible cache update")
        before = gpu_state.snapshot()
        if before["other_compute_processes"]:
            raise RuntimeError("GPU contention before reset test")
        timer = Timer("cuda", measure=True)
        timer.warm_device()
        records = {}
        for kind in ("cold_l2", "no_eviction"):
            samples = []
            for i in range(110):
                self.args[3].copy_(frozen[3])
                self.outputs[0].fill_(float("nan"))
                values, sample = timer.call(self.invoke, evict=kind == "cold_l2")
                # Outside the events. Compare with this program's untimed result,
                # which the parent already checked against its independent oracle.
                pairs = zip(self.args + list(values), frozen[:3] + [post, answer], strict=True)
                if any(not torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in pairs):
                    raise ValueError(f"inconsistent inputs, state or result at {kind} repeat {i}")
                if i >= 10:
                    samples.append(sample)
            p10, median, p90 = np.percentile([s["gpu_us"] for s in samples], [10, 50, 90])
            records[kind] = dict(samples=samples, p10_us=p10, median_us=median, p90_us=p90)
        self.args[3].copy_(frozen[3])
        after = gpu_state.snapshot()
        if after["other_compute_processes"]:
            raise RuntimeError("GPU contention during reset test")
        return dict(pre=before, post=after, warmup=10, repeats=100, latency=records,
                    method="CUDA events, default stream, invoke only, synchronized per call",
                    reset="restore cache and poison output before optional eviction, test all bytes after",
                    flush_bytes=timer.flush.numel(), device_warmup_ms=timer.device_warmup_ms)

    def verify(self):
        original = [x.clone() for x in self.args]
        for i in range(2):
            for t in self.outputs:
                t.fill_((float("nan"), float("inf"))[i] if t.is_floating_point() else (-128, 127)[i])
            self.capture(self.checked_call(i), f"result{i}.safetensors")
            if any(not torch.equal(a, b) for a, b in zip(original, self.args, strict=True)):
                raise ValueError("candidate mutated input")
        return True

    def measure(self):
        if not self.cuda:
            raise ValueError("no CPU performance protocol")
        before = gpu_state.snapshot()
        if before["other_compute_processes"] != 0:
            raise RuntimeError("GPU contention")
        timer = Timer("cuda", measure=True)
        timer.warm_device()
        results = {}
        for kind in ("cold_l2", "warm"):
            for _ in range(10):
                timer.call(self.invoke, evict=kind == "cold_l2")
            samples = []
            for t in self.outputs:
                t.fill_(float("nan") if t.is_floating_point() else -128)
            for i in range(100):
                values, sample = timer.call(self.invoke, evict=kind == "cold_l2")
                samples.append(sample)
                if i == 99:
                    self.capture(values, f"measured-{kind}.safetensors")
                del values
            p10, median, p90 = np.percentile([x["gpu_us"] for x in samples], [10, 50, 90])
            results[kind] = dict(p10_us=p10, median_us=median, p90_us=p90, samples=samples)
        del timer
        allocated = torch.cuda.memory_allocated()
        caller = sum(t.numel() * t.element_size() for t in self.args + self.outputs)
        requested = torch.cuda.memory_stats().get("requested_bytes.all.current")
        persistent = None if requested is None or self.base is None else max(0, requested - self.base - caller)
        torch.cuda.reset_peak_memory_stats()
        values = self.invoke()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - allocated
        del values
        after = gpu_state.snapshot()
        if after["other_compute_processes"] != 0:
            raise RuntimeError("GPU contention during measurement")
        return dict(
            latency=results,
            persistent_torch_bytes=persistent,
            peak_workspace_torch_bytes=peak,
            caller_bytes=caller,
            pre=before,
            post=after,
            memory_scope="torch requested bytes for persistent storage, allocated peak for replay; returned output included in peak; external allocations unknown",
            stream="default",
            warmup=10,
            repeats=100,
            cache_flush_bytes=2 * torch.cuda.get_device_properties(0).L2_cache_size,
        )


if __name__ == "__main__":
    # Keep native compiler diagnostics and candidate stdout out of the JSON protocol.
    wire = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    worker = Worker(sys.argv[1])
    for line in sys.stdin:
        try:
            request = json.loads(line)
            action = request.pop("action")
            with torch.inference_mode():
                result = getattr(worker, action)(**request)
            response = dict(ok=True, value=result)
        except Exception:
            response = dict(ok=False, error=traceback.format_exc(limit=6))
        print(json.dumps(response), file=wire)
