"""Trusted execution loop. No task data generators, checker or expected outputs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from .gpu_state import snapshot as gpu_snapshot
from .diagnostics import gpu_only, profile_run, CPUFallback
from .timing import Timer
from .memory import allocated, extra_allocated, run_peak
from .failures import EvaluationFailure, exception_record


def snapshot(arrays):
    result = {}
    for name, tensor in arrays.items():
        if tensor.dtype == torch.bfloat16:
            data = tensor.detach().cpu().view(torch.uint16).numpy()
            result[name] = hashlib.sha256(b'bfloat16'+str(data.shape).encode()+data.tobytes()).hexdigest()
            continue
        data = tensor.detach().cpu().numpy()
        result[name] = hashlib.sha256(str(data.dtype).encode()+str(data.shape).encode()+data.tobytes()).hexdigest()
    return result


def changed(before, after):
    return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))


def output_escaped(early, final):
    sentinel = early == 255 if early.dtype == np.uint8 else np.isnan(early)
    return bool(sentinel.any()) or early.tobytes() != final.tobytes()


class Worker:
    def __init__(self, device):
        self.device = device
        self.module = self.ctx = None
        self.weights = self.inputs = None
        self.memory = {'prepared_extra_bytes': None, 'run_extra_peak_bytes': None,
                       'method': 'PyTorch CUDA allocated bytes; excludes caller buffers and non-PyTorch allocations'}
        self.timer = Timer(device)
        torch.set_num_threads(1)

    def prepare(self, request):
        if self.module is None:
            spec = importlib.util.spec_from_file_location('solution', Path('solution.py').resolve())
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            for name in ('prepare', 'run', 'release'):
                if not callable(getattr(module, name, None)):
                    raise EvaluationFailure('build_error', 'candidate', f'Solution needs callable {name}')
            self.module = module
        self.timer = Timer(self.device, request['measure'])
        with np.load('weights.npz', allow_pickle=False) as arrays:
            self.weights = {k: torch.tensor(arrays[k], device=self.device) for k in arrays.files}
        self.weight_before = snapshot(self.weights)
        self.inputs = None
        self.static = request['static_spec']
        baseline = allocated(self.device)
        self.ctx, sample = self.timer.call(lambda: self.module.prepare(self.weights, self.static))
        self.memory = {'prepared_extra_bytes': extra_allocated(self.device, baseline),
                       'run_extra_peak_bytes': None,
                       'method': 'PyTorch CUDA allocated bytes; excludes caller buffers and non-PyTorch allocations'}
        mutations = changed(self.weight_before, snapshot(self.weights))
        configuration = getattr(self.module, 'configuration', lambda ctx: None)(self.ctx)
        return {'ok': True, 'timing': sample, 'mutations': mutations, 'memory': self.memory,
                'configuration': configuration,
                'device_warmup_ms': self.timer.device_warmup_ms,
                'flush_bytes': self.timer.flush.numel() if self.timer.flush is not None else 0}

    def output_buffers(self):
        if 'outputs' in self.static:
            return {s['name']: torch.full(s['shape'], 255 if s['dtype'] == 'uint8' else float('nan'),
                                         dtype=getattr(torch, s['dtype']), device=self.device)
                    for s in self.static['outputs']}
        return torch.full(self.static['output_shape'], float('nan'),
                          dtype=getattr(torch, self.static['output_dtype']), device=self.device)

    def check_buffers(self, out, owned):
        if 'outputs' in self.static:
            if set(out) != set(owned) or any(
                out[s['name']] is not owned[s['name']] or tuple(out[s['name']].shape) != tuple(s['shape'])
                or out[s['name']].dtype != getattr(torch, s['dtype']) for s in self.static['outputs']
            ):
                raise EvaluationFailure('wrong_shape_dtype', 'candidate', 'Output buffers must be written in place')

    def run(self, request):
        with np.load('inputs.npz', allow_pickle=False) as values:
            if self.inputs is None:
                self.inputs = {k: torch.empty(values[k].shape, device=self.device,
                    dtype=getattr(torch, self.static.get('input_dtypes', {}).get(k, ''), torch.from_numpy(values[k]).dtype))
                    for k in values.files}
            for k in values.files:
                self.inputs[k].copy_(torch.from_numpy(values[k]))
        before = snapshot(self.inputs)
        out = self.output_buffers()
        owned = out.copy() if isinstance(out, dict) else None
        with gpu_only(self.device):
            _, sample = self.timer.call(lambda: self.module.run(self.ctx, self.inputs, out), request['evict'])
        mutations = changed(self.weight_before, snapshot(self.weights))
        mutations += changed(before, snapshot(self.inputs))
        self.check_buffers(out, owned)
        if isinstance(out, dict):
            np.savez('outputs.npz', **{k: v.detach().cpu().numpy() for k, v in out.items()})
        else:
            np.save('output.npy', out.detach().cpu().numpy(), allow_pickle=False)
        Path('inputs.npz').unlink()
        return {'ok': True, 'timing': sample, 'mutations': mutations,
                'input_identities': {k: v.data_ptr() for k, v in self.inputs.items()}}

    def release(self, request):
        if self.module is not None:
            self.module.release(self.ctx)
            self.timer.sync()
        self.ctx = self.inputs = self.weights = None
        return {'ok': True}

    def batch(self, request):
        # Inputs arrive only after prepare; stage/hash/allocate everything now.
        with np.load('batch.npz', allow_pickle=False) as values:
            inputs = [{k: torch.tensor(values[f'{i}/{k}'], device=self.device,
                                      dtype=getattr(torch, self.static.get('input_dtypes', {}).get(k, ''), None))
                       for k in request['keys']} for i in range(request['count'])]
        before = [snapshot(values) for values in inputs]
        outputs = [self.output_buffers() for _ in inputs]
        owned = [out.copy() if isinstance(out, dict) else None for out in outputs]
        baseline = allocated(self.device)
        gpu_before = gpu_snapshot(self.device, exclude_pids=(os.getppid(),))
        samples, captures, empty = self.timer.batch(
            lambda values, out: self.module.run(self.ctx, values, out), inputs, outputs, request['warmup'])
        gpu_after = gpu_snapshot(self.device, exclude_pids=(os.getppid(),))
        # All diagnostics and output serialization follow the entire timing loop.
        weight_changes = changed(self.weight_before, snapshot(self.weights))
        checks, arrays = [], {}
        for i, (values, out, capture) in enumerate(zip(inputs, outputs, captures, strict=True)):
            self.check_buffers(out, owned[i])
            if isinstance(out, dict):
                final = {k: v.detach().cpu().numpy() for k, v in out.items()}
                escaped = {k: self.timer.cuda and output_escaped(capture[k].numpy(), v) for k, v in final.items()}
                checks.append({'mutations': weight_changes + changed(before[i], snapshot(values)),
                               'stream_escape': any(escaped.values()), 'stream_escape_outputs': escaped,
                               'input_identities': {k: v.data_ptr() for k, v in values.items()}})
                arrays.update({f'{i}/{k}': v for k, v in final.items()})
                continue
            final = out.detach().cpu().numpy()
            early = capture.numpy()
            checks.append({'mutations': weight_changes + changed(before[i], snapshot(values)),
                           'stream_escape': self.timer.cuda and (bool(np.isnan(early).any())
                               or not np.array_equal(early, final, equal_nan=True)),
                           'input_identities': {k: v.data_ptr() for k, v in values.items()}})
            arrays[str(i)] = final
        np.savez('outputs.npz', **arrays)
        Path('batch.npz').unlink()
        self.memory['run_extra_peak_bytes'] = run_peak(
            lambda: self.module.run(self.ctx, inputs[-1], outputs[-1]), self.device, baseline)
        diagnostic = profile_run(lambda: self.module.run(self.ctx, inputs[-1], outputs[-1]),
                                 self.device, Path('solution.py').read_text() if self.timer.cuda else '')
        return {'ok': True, 'diagnostic': diagnostic, 'checks': checks, 'timings': samples, 'calibration_empty_call_us': empty,
                'memory': self.memory, 'gpu_state': {'before': gpu_before, 'after': gpu_after}}


def main():
    control = sys.stdout
    sys.stdout = sys.stderr  # Candidate prints are diagnostics, never protocol messages.
    worker = None
    for line in sys.stdin:
        request = json.loads(line)
        action = request['action']
        try:
            if worker is None:
                worker = Worker(sys.argv[1])
            response = getattr(worker, action)(request)
        except Exception as exc:
            build = (action == 'prepare' or isinstance(exc, (SyntaxError, ImportError))
                     or type(exc).__module__.startswith('triton.compiler.'))
            category = 'cpu_fallback' if isinstance(exc, CPUFallback) else 'build_error' if build else 'runtime_error'
            response = {'ok': False, **exception_record(exc, category, device=sys.argv[1], exclude_pids=(os.getppid(),))}
        control.write(json.dumps(response)+'\n'); control.flush()


if __name__ == '__main__':
    main()
