import importlib
import numpy as np
import torch
from qkbench.baselines.c1c2.int8_candidate import OnlineInt8, ExpandedInt8
from qkbench.tasks.c1c2.spec import Weight, UnsupportedBackend
from qkbench.harness.worker import snapshot as tensor_snapshot
from qkbench.harness.check import compare_output


def stage_weight(candidate, w):
    return Weight(**{k: torch.tensor(v, device=candidate.device) for k, v in w.arrays().items()})


def update_inputs(candidate, buffers, values):
    if buffers is None:
        return {k: torch.tensor(v, device=candidate.device) for k, v in values.items()}
    for k, v in values.items():
        buffers[k].copy_(torch.tensor(v))
    return buffers


def output_buffer(candidate, shape):
    return torch.full(shape, float('nan'), dtype=torch.float32, device=candidate.device)


def snapshot(w):
    return tensor_snapshot(w.arrays())


def fixture_job(fixture, expected, candidate, directory):
    return fixture, expected, candidate


def execute_job(job):
    f, expected, name = job
    cls = {'int8_online': OnlineInt8, 'int8_expanded': ExpandedInt8}.get(name)
    if cls is None:
        module, symbol = name.split(':')
        cls = getattr(importlib.import_module(module), symbol)
    candidate = cls('cpu'); ctx = None
    result = {'execution': {'status': 'completed'}, 'correctness': {'status': 'not_measured', 'cases': []}, 'diagnostics': {}}
    try:
        ctx = candidate.prepare(stage_weight(candidate, f.weight), {})
        buffers = None
        for values, target in zip(f.calls, expected):
            buffers = update_inputs(candidate, buffers, values)
            before = tensor_snapshot(buffers)
            out = output_buffer(candidate, target.shape)
            candidate.run(ctx, f.task, buffers, out)
            check = compare_output(out.numpy(), target)
            check.update(input_mutations=[k for k in buffers if tensor_snapshot(buffers)[k] != before[k]],
                         input_buffer_identities={k: v.data_ptr() for k, v in buffers.items()})
            result['correctness']['cases'].append(check)
        result['correctness']['status'] = 'pass' if all(c['passed'] for c in result['correctness']['cases']) else 'fail'
    except Exception as exc:
        result['execution'].update(status='failed', failure_category='unsupported_backend' if isinstance(exc, UnsupportedBackend) else 'run_error')
    finally:
        candidate.release(ctx)
        result['diagnostics'].update(release_completed=True, candidate_telemetry=candidate.diagnostics())
    return result
