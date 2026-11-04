"""Self-contained fake-model reply for CPU integration tests; never a real prompt."""
import torch


def prepare(weights, static_spec):
    n, packed = weights['qW'].shape
    q = torch.empty((n, packed*2), dtype=torch.int64)
    q[:, 0::2] = weights['qW'].to(torch.int64) & 15
    q[:, 1::2] = weights['qW'].to(torch.int64) >> 4
    groups = torch.arange(packed*2)//128
    r = weights['b'][:, groups].to(torch.int64)*(q-weights['z'][:, groups].to(torch.int64))
    return r.double(), weights['sW'].double()


def run(ctx, inputs, out):
    r, sw = ctx
    if 'X' in inputs:
        x = inputs['X'].float()
        maximum = x.abs().amax(1)
        sa = torch.where(maximum == 0, torch.ones_like(maximum), maximum/torch.full_like(maximum,127))
        a = torch.round(x/sa[:,None]).clamp(-127,127).to(torch.int8)
    else:
        a, sa = inputs['A'], inputs['sA']
    out.copy_(((a.double() @ r.T)*sa.double()[:,None]*sw).float())


def release(ctx):
    pass
