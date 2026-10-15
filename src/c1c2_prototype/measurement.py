"""Optional flow measurements, with explicitly limited memory coverage."""
import time
from collections.abc import Mapping
import numpy as np
from .spec import measured, metric, MEASUREMENT_PROFILE


def synchronize(candidate):
    if candidate.backend == "torch" and candidate.device == "cuda":
        import torch
        torch.cuda.synchronize()


def storage_inventory(ctx):
    found = {}
    if not isinstance(ctx, Mapping):
        return None  # an opaque prepared handle is legal; its storage is unknown
    for name, value in ctx.items():
        if isinstance(value, np.ndarray):
            root = value
            while isinstance(root.base, np.ndarray):
                root = root.base
            key = ("cpu", root.ctypes.data)
            size = root.nbytes
        elif hasattr(value, "untyped_storage"):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            size = storage.nbytes()
        else:
            return None
        if key not in found:
            found[key] = {"names": [], "device": key[0], "bytes": int(size),
                          "identity": str(key), "scope": "prepared tensor storage only"}
        found[key]["names"].append(name)
    return list(found.values())


def inventory_metric(ctx, device, canonical=None):
    inventory = storage_inventory(ctx)
    if inventory is None:
        return metric(unit="bytes", reason="opaque prepared state; storage not observable")
    exclusions=storage_inventory(canonical) if canonical is not None else []
    if exclusions is None:
        return metric(unit='bytes',reason='canonical allocation ownership not observable')
    borrowed={item['identity'] for item in exclusions}
    total = sum(a["bytes"] for a in inventory if a["device"].startswith(device) and a['identity'] not in borrowed)
    alias_bytes=sum(a['bytes'] for a in inventory if a['device'].startswith(device) and a['identity'] in borrowed)
    return metric(total, "bytes", "derived", None,
                  {"id": "unique_prepared_storage_excluding_canonical", "scope": f"{device} owned context tensors"},
                  {"kind": "storage_introspection", "canonical_alias_bytes_excluded":alias_bytes,
                   "coverage": "context tensors only; not all allocator/library allocations"})


def cuda_allocator(candidate):
    return candidate.backend == "torch" and candidate.device == "cuda"


def reset_peak(candidate):
    if not cuda_allocator(candidate):
        return None
    import torch
    synchronize(candidate)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return baseline


def allocator_peaks(candidate, baseline, retained_bytes=0):
    if baseline is None:
        return {}
    import torch
    evidence = {"kind": "pytorch_allocator", "coverage": "partial",
                "untracked_allocators": ["CUDA runtime and library-internal allocations"],
                "baseline_allocated_bytes": baseline}
    peak = (max(0, torch.cuda.max_memory_allocated() - baseline + retained_bytes)
            if retained_bytes is not None else None)
    return {
        "live": (measured(int(peak), "bytes", {"id": "torch.max_memory_allocated-minus-baseline",
                         "scope": "controlled phase PyTorch allocation increment + retained storage"}, evidence)
                 if peak is not None else metric(unit="bytes", reason="opaque retained allocation scope unknown")),
        "reserved": measured(int(torch.cuda.max_memory_reserved()), "bytes",
                             {"id": "torch.max_memory_reserved", "scope": "process PyTorch allocator"}, evidence),
    }


def wall_prepare(candidate, w, static_spec, measure=False):
    synchronize(candidate)
    baseline = reset_peak(candidate) if measure else None
    events = None
    if measure and cuda_allocator(candidate) and getattr(candidate, "event_stream_joined", False):
        import torch
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    start = time.perf_counter_ns()
    if events:
        events[0].record()
    ctx = candidate.prepare(w, static_spec)
    if events:
        events[1].record()
    synchronize(candidate)
    ms = (time.perf_counter_ns() - start) / 1e6
    metrics = {"prepare_wall": measured(ms, "ms", {"id": "synchronized_perf_counter_ns", "phase": "prepare"})}
    if events:
        metrics["prepare_gpu"] = measured(events[0].elapsed_time(events[1]), "ms",
                                           {"id": "cuda_events", "scope": "known joined stream flow"})
    peaks = allocator_peaks(candidate, baseline)
    if peaks:
        metrics["peak_prepare_device_live_bytes"] = peaks["live"]
        metrics["allocator_reserved_peak_bytes"] = peaks["reserved"]
    return ctx, metrics


def one_run(candidate, ctx, task, inputs, y):
    synchronize(candidate)
    start = time.perf_counter_ns()
    candidate.run(ctx, task, inputs, y)
    synchronize(candidate)
    return (time.perf_counter_ns() - start) / 1e6


def repeated_runs(candidate, ctx, task, inputs, y, canonical=None):
    profile = MEASUREMENT_PROFILE
    for _ in range(profile["warmup"]):
        one_run(candidate, ctx, task, inputs, y)
    inventory = storage_inventory(ctx)
    canonical_inventory=storage_inventory(canonical) if canonical is not None else []
    borrowed={i['identity'] for i in canonical_inventory} if canonical_inventory is not None else set()
    retained = (sum(i["bytes"] for i in inventory if i["device"].startswith("cuda") and i['identity'] not in borrowed)
                if inventory is not None else None)
    if canonical_inventory is None:retained=None
    baseline = reset_peak(candidate)
    wall, gpu = [], []
    for trial in range(profile["rounds"]):
        for iteration in range(profile["iterations"]):
            synchronize(candidate)
            events = None
            if cuda_allocator(candidate) and getattr(candidate, "event_stream_joined", False):
                import torch
                events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            start = time.perf_counter_ns()
            if events:
                events[0].record()
            candidate.run(ctx, task, inputs, y)
            if events:
                events[1].record()
            synchronize(candidate)
            wall.append({"round": trial, "iteration": iteration,
                         "ms": (time.perf_counter_ns() - start) / 1e6})
            if events:
                gpu.append({"round": trial, "iteration": iteration,
                            "ms": events[0].elapsed_time(events[1])})
    method = {"id": "synchronized_perf_counter_ns", "statistic": "median", "sample_count": len(wall),
              "profile": profile["id"], "scope": "complete run; host launch and completion included"}
    metrics = {"run_wall": measured(float(np.median([x["ms"] for x in wall])), "ms", method)}
    if gpu:
        metrics["run_gpu_flow"] = measured(float(np.median([x["ms"] for x in gpu])), "ms",
                                           dict(method, id="cuda_events", scope="known joined GPU flow"))
    elif cuda_allocator(candidate):
        metrics["run_gpu_flow"] = metric(reason="candidate has not supplied a joined event-stream boundary")
    peaks = allocator_peaks(candidate, baseline, retained)
    if peaks:
        metrics["peak_run_device_live_bytes"] = peaks["live"]
        metrics["allocator_reserved_peak_bytes"] = peaks["reserved"]
    return metrics, {"wall": wall, "gpu": gpu}
