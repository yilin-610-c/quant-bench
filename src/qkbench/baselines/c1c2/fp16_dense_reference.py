"""Dense FP16 performance reference, deliberately outside the C1/C2 contract."""
import torch
from torch.nn import functional as F
from qkbench.baselines.c1c2.int8_ops import reconstruct_weight


def prepare(weights, static_spec):
    n = static_spec['N']
    r = reconstruct_weight(weights['qW'], weights['b'], weights['z'])[:, :n].T
    return (r.float() * weights['sW'][:, None]).half().contiguous()


def run(ctx, inputs, out):
    x = inputs['X'] if 'X' in inputs else (inputs['A'].float() * inputs['sA'][:, None]).half()
    out.copy_(F.linear(x, ctx))


def release(ctx):
    pass
