"""C1/C2 module-level solution interface."""
from qkbench.baselines.c1c2.int8_candidate import ExpandedInt8
from qkbench.tasks.c1c2.spec import Weight


def prepare(weights, static_spec):
    candidate = ExpandedInt8(device=weights['qW'].device.type)
    state = candidate.prepare(Weight(**weights), static_spec)
    return candidate, state, static_spec['task_id'].upper()


def run(ctx, inputs, out):
    candidate, state, task = ctx
    candidate.run(state, task, inputs, out)


def release(ctx):
    if ctx is not None:
        ctx[0].release(ctx[1])
