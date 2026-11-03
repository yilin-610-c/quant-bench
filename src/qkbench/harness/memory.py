from collections.abc import Mapping
import numpy as np
import torch


def metric(value=None, unit='bytes', status='not_measured', reason='not requested', method=None, evidence=None):
    return dict(value=value, unit=unit, status=status, reason=reason, method=method, evidence=evidence)


def allocated(device):
    return torch.cuda.memory_allocated(device) if str(device).startswith('cuda') else None


def extra_allocated(device, baseline):
    return None if baseline is None else max(0, allocated(device) - baseline)


def run_peak(action, device, baseline):
    """Untimed replay after latency measurement; all caller buffers already exist."""
    if baseline is None:
        return None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    action()
    torch.cuda.synchronize(device)
    return max(0, torch.cuda.max_memory_allocated(device) - baseline)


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
