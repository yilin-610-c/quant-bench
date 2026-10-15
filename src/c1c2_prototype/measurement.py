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


class FlowTimer:
    """One reusable, primed event pair; never reset allocator stats in timing."""
    def __init__(self, candidate, *, trusted_stream_boundary=False):
        self.candidate = candidate
        self.events = None
        # A candidate's own boolean is a declaration, not independent evidence.
        if trusted_stream_boundary and cuda_allocator(candidate) and getattr(candidate, 'event_stream_joined', False):
            import torch
            self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            # Events initialize lazily on first record, outside all candidate phases.
            self.events[0].record()
            self.events[1].record()
            synchronize(candidate)

    def call(self, action):
        synchronize(self.candidate)
        start = time.perf_counter_ns()
        if self.events:
            self.events[0].record()
        value = action()
        if self.events:
            self.events[1].record()
        synchronize(self.candidate)
        wall = (time.perf_counter_ns() - start) / 1e6
        gpu = self.events[0].elapsed_time(self.events[1]) if self.events else None
        return value, {'wall_ms': wall, 'gpu_ms': gpu,
                       'gpu_status': 'measured' if gpu is not None else 'not_measured',
                       'gpu_reason': None if gpu is not None else 'no independently accepted joined-flow event boundary'}


def allocation_observation(before, after, peak_allocated, peak_reserved, backend='native'):
    """Pure accounting: allocator quantities never mixed with storage inventory."""
    valid = (peak_allocated >= max(before['allocated'], after['allocated'])
             and peak_reserved >= max(before['reserved'], after['reserved'])
             and min(*before.values(), *after.values(), peak_allocated, peak_reserved) >= 0)
    stable = before['allocated'] == after['allocated']
    reliable = valid and backend == 'native'
    return {'status': 'measured' if reliable else 'invalid', 'allocator_backend': backend,
            'coverage': 'PyTorch allocator only; excludes allocations outside this allocator',
            'before': before, 'after': after,
            'peak_allocated_bytes': peak_allocated, 'peak_reserved_bytes': peak_reserved,
            'peak_increment_bytes': peak_allocated-before['allocated'] if reliable else None,
            'transient_peak': metric(peak_allocated-before['allocated'] if reliable and stable else None,
                'bytes', 'derived' if reliable and stable else 'not_measured',
                None if reliable and stable else 'non-native/inconsistent stats or allocated changed across phase',
                {'id': 'phase_peak_minus_stable_allocated_baseline', 'scope': 'observable PyTorch transient allocations'})}


def allocation_phase(candidate, action):
    if not cuda_allocator(candidate):
        return action(), {'status': 'not_measured', 'reason': 'CPU; CUDA allocator instrumentation not executed'}
    import torch
    synchronize(candidate)
    before = {'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved()}
    torch.cuda.reset_peak_memory_stats()
    value = action()
    synchronize(candidate)
    after = {'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved()}
    return value, allocation_observation(before, after, torch.cuda.max_memory_allocated(),
                                        torch.cuda.max_memory_reserved(), torch.cuda.get_allocator_backend())


def wall_prepare(candidate, w, static_spec, measure=False):
    if measure:
        ctx, sample = FlowTimer(candidate, trusted_stream_boundary=controlled_stream(candidate)).call(lambda: candidate.prepare(w, static_spec))
        metrics = {'prepare_wall': measured(sample['wall_ms'], 'ms', {'id': 'synchronized_perf_counter_ns', 'phase': 'prepare'})}
        if sample['gpu_ms'] is not None:
            metrics['prepare_gpu'] = measured(sample['gpu_ms'], 'ms', {'id': 'primed_cuda_events', 'scope': 'joined prepare flow'})
        return ctx, metrics
    synchronize(candidate)
    start = time.perf_counter_ns()
    ctx = candidate.prepare(w, static_spec)
    synchronize(candidate)
    ms = (time.perf_counter_ns() - start) / 1e6
    metrics = {"prepare_wall": measured(ms, "ms", {"id": "synchronized_perf_counter_ns", "phase": "prepare"})}
    return ctx, metrics


def one_run(candidate, ctx, task, inputs, y):
    synchronize(candidate)
    start = time.perf_counter_ns()
    candidate.run(ctx, task, inputs, y)
    synchronize(candidate)
    return (time.perf_counter_ns() - start) / 1e6


def repeated_runs(candidate, ctx, task, inputs, y, canonical=None):
    profile = MEASUREMENT_PROFILE
    timer = FlowTimer(candidate, trusted_stream_boundary=controlled_stream(candidate))
    for _ in range(profile["warmup"]):
        one_run(candidate, ctx, task, inputs, y)
    wall, gpu = [], []
    for trial in range(profile["rounds"]):
        for iteration in range(profile["iterations"]):
            _, sample = timer.call(lambda: candidate.run(ctx, task, inputs, y))
            wall.append({"round": trial, "iteration": iteration,
                         "ms": sample['wall_ms']})
            if sample['gpu_ms'] is not None:
                gpu.append({"round": trial, "iteration": iteration,
                            "ms": sample['gpu_ms']})
    method = {"id": "synchronized_perf_counter_ns", "statistic": "median", "sample_count": len(wall),
              "profile": profile["id"], "scope": "complete run; host launch and completion included"}
    metrics = {"run_wall": measured(float(np.median([x["ms"] for x in wall])), "ms", method)}
    if gpu:
        metrics["run_gpu_flow"] = measured(float(np.median([x["ms"] for x in gpu])), "ms",
                                           dict(method, id="cuda_events", scope="known joined GPU flow"))
    elif cuda_allocator(candidate):
        metrics["run_gpu_flow"] = metric(reason="no independently accepted joined-flow boundary for this candidate")
    # Memory requires the separate allocation_phase pass, never co-timed here.
    return metrics, {"wall": wall, "gpu": gpu}


def controlled_stream(candidate):
    """Exact maintained classes only. This legacy research path is not a sandbox."""
    from .torch_candidate import TorchCandidate
    from .int8_candidate import OnlineInt8, ExpandedInt8
    from .triton_w4_candidate import TritonW4
    return type(candidate) in (TorchCandidate, OnlineInt8, ExpandedInt8, TritonW4)
