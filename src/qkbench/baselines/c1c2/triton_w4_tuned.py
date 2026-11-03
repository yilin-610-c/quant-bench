"""Contract-preserving fused A8 and split-K baseline; tuning is prepare-only."""
import torch
import triton
from qkbench.baselines.c1c2.triton_w4_candidate import check_shape
from qkbench.baselines.c1c2.triton_w4_tuned_kernel import quantize, dot, finish, tuner
from qkbench.types import UnsupportedBackend


def grid(m, n):
    return lambda cfg: (triton.cdiv(m, cfg['BM']), triton.cdiv(n, cfg['BN']), cfg['SPLIT'])


def prepare(weights, static_spec):
    if weights['qW'].device.type != 'cuda':
        raise UnsupportedBackend('triton_w4_tuned requires CUDA')
    m, n, k = (static_spec[key] for key in ('M', 'N', 'K'))
    check_shape(static_spec, weights['qW'].shape[0], weights['qW'].shape[1]*2)
    device = weights['qW'].device
    a = torch.zeros((m, k), dtype=torch.int8, device=device)
    sa = torch.ones(m, dtype=torch.float32, device=device)
    parts = torch.empty((8, m, n), dtype=torch.int32, device=device)
    tune = tuner(m, k)
    tune[grid(m, n)](weights['qW'], weights['b'], weights['z'], a, parts, m, n, k, enable_fp_fusion=False)
    config = tune.best_config
    options = dict(config.kwargs, num_warps=config.num_warps, num_stages=config.num_stages,
                   enable_fp_fusion=False)
    # Internal synthetic inputs have no access to current or future activations.
    x = torch.zeros((m, k), dtype=torch.float16, device=device)
    y = torch.empty((m, n), dtype=torch.float32, device=device)
    quantize[(m,)](x, a, sa, k, triton.next_power_of_2(k), enable_fp_fusion=False)
    finish[(triton.cdiv(m*n, 256),)](parts, sa, weights['sW'], y, m, n, options['SPLIT'], 256,
                                   enable_fp_fusion=False)
    return dict(weights=weights, shape=(m, n, k), a=a, sa=sa,
                parts=torch.empty((options['SPLIT'], m, n), dtype=torch.int32, device=device),
                options=options)


def run(ctx, inputs, out):
    m, n, k = ctx['shape']
    if 'X' in inputs:
        a, sa = ctx['a'], ctx['sa']
        quantize[(m,)](inputs['X'], a, sa, k, triton.next_power_of_2(k), enable_fp_fusion=False)
    else:
        a, sa = inputs['A'], inputs['sA']
    w = ctx['weights']
    dot[grid(m, n)](w['qW'], w['b'], w['z'], a, ctx['parts'], m, n, k, **ctx['options'])
    finish[(triton.cdiv(m*n, 256),)](ctx['parts'], sa, w['sW'], out, m, n, ctx['options']['SPLIT'],
                                   256, enable_fp_fusion=False)


def release(ctx):
    if ctx is not None:
        ctx.clear()


def configuration(ctx):
    return ctx['options'].copy()
