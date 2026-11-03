"""Untimed, evidence-based run diagnostics; not a security boundary."""
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


class CPUFallback(RuntimeError):
    pass


class GPUOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        def check(value):
            for x in tree_flatten(value)[0]:
                if isinstance(x, torch.Tensor) and x.device.type == 'cpu':
                    raise CPUFallback('CPU tensor computation/transfer in run is forbidden')
        check((args, kwargs))
        if '_local_scalar_dense' in str(func):
            raise CPUFallback('Host scalar extraction in run is forbidden')
        result = func(*args, **(kwargs or {}))
        check(result)
        return result


@contextmanager
def gpu_only(device):
    if not str(device).startswith('cuda'):
        yield
        return
    previous = sys.getprofile()
    def trace(frame, event, arg):
        module = frame.f_globals.get('__name__', '') if event == 'call' else ''
        caller = frame.f_back if event == 'call' else frame
        if event == 'c_call':
            module = getattr(arg, '__module__', '') or type(getattr(arg, '__self__', None)).__module__
        # Library/JIT initialization may inspect NumPy; inspect submission calls only.
        if (caller is not None and caller.f_globals.get('__name__') == 'solution'
                and (module == 'numpy' or module.startswith('numpy.'))):
            raise CPUFallback('NumPy computation in run is forbidden')
    try:
        sys.setprofile(trace)
        with GPUOnly():
            yield
    finally:
        sys.setprofile(previous)


def kernel_names(source):
    tree = ast.parse(source)
    # Single-file submissions: explicitly declared JIT/CUDA entry points only.
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
             and any(re.search(r'(^|\.)jit($|\()', ast.unparse(d)) for d in n.decorator_list)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.update(re.findall(r'__global__\s+(?:\w+\s+)*void\s+(\w+)\s*\(', node.value))
    return names


def classify(events, names):
    kernels = {}
    for e in events:
        if e.get('cat') == 'kernel':
            kernels[e['name']] = kernels.get(e['name'], 0.) + e['dur']
    own = sum(t for name, t in kernels.items() if any(
        re.search(r'(^|[^\w])'+re.escape(n)+r'(?=[<(\s]|$)', name) for n in names))
    total = sum(kernels.values())
    return dict(custom_kernel=own > total/2 if total else None,
                custom_gpu_us=own if total else None, total_gpu_us=total or None,
                kernels=kernels, method='Declared JIT/CUDA symbols account for >50% of GPU kernel time',
                reason=None if total else 'No CUDA kernel events observed')


def profile_run(action, device, source):
    if not str(device).startswith('cuda'):
        return dict(custom_kernel=None, reason='CUDA profiling not requested on CPU')
    from torch.profiler import profile, ProfilerActivity
    try:
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            with gpu_only(device):
                action()
            torch.cuda.synchronize(device)
        path = Path('profile.json')
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())['traceEvents']
        path.unlink()
        return classify(events, kernel_names(source))
    except CPUFallback:
        raise
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        return dict(custom_kernel=None, reason=f'Profiler unavailable: {type(exc).__name__}')
