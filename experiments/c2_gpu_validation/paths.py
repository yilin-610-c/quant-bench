"""Reuse the upstream quantizer/INT8 dot. FP32 partial reduction is diagnostic."""
import torch
import triton
import triton.language as tl
from qkbench.baselines.c1c2 import triton_w4_tuned as baseline
from qkbench.baselines.c1c2 import triton_w4_tuned_kernel as base
import _generated_epilogue as f32


@triton.jit
def finish_split_float(P, SA, SW, Y, M: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    left = tl.load(P + index, index < M*N, other=0).to(tl.float32)
    right = tl.load(P + M*N + index, index < M*N, other=0).to(tl.float32)
    total = left + right
    sa = tl.load(SA + index//N, index < M*N, other=1).to(tl.float64)
    sw = tl.load(SW + index%N, index < M*N, other=1).to(tl.float64)
    tl.store(Y + index, ((total.to(tl.float64)*sa)*sw).to(tl.float32), index < M*N)


def prepare_split(weights, shape):
    m, n, k = shape
    baseline.check_shape({'M': m, 'N': n, 'K': k}, n, k)
    return dict(weights=weights, shape=shape,
                a=torch.empty((m, k), dtype=torch.int8, device='cuda'),
                sa=torch.empty(m, dtype=torch.float32, device='cuda'),
                parts=torch.empty((2, m, n), dtype=torch.int32, device='cuda'),
                options=dict(BM=16, BN=32, SPLIT=2, num_warps=4, num_stages=4, enable_fp_fusion=False))


def run_path(ctx, inputs, out, path, capture=False):
    if path == 'baseline' and not capture:
        baseline.run(ctx, inputs, out)
        return []
    m, n, k = ctx['shape']
    w, options = ctx['weights'], ctx['options']
    modules = f32 if path == 'fp32_epilogue' else base
    if ctx.get('strategy') == 'fused_gemv':
        compiled = modules.gemv[(triton.cdiv(n, options['BN']),)](
            w['qW'], w['b'], w['z'], w['sW'], inputs['X'], out, out, out,
            n, k, True, triton.next_power_of_2(k), **options)
        return [compiled] if capture else []
    q = base.quantize[(m,)](inputs['X'], ctx['a'], ctx['sa'], k, triton.next_power_of_2(k), enable_fp_fusion=False)
    d = base.dot[baseline.grid(m, n)](w['qW'], w['b'], w['z'], ctx['a'], ctx['parts'], m, n, k, **options)
    if path == 'fp32_split2':
        f = finish_split_float[(triton.cdiv(m*n, 256),)](ctx['parts'], ctx['sa'], w['sW'], out,
                                                       m, n, 256, enable_fp_fusion=False)
    else:
        f = modules.finish[(triton.cdiv(m*n, 256),)](ctx['parts'], ctx['sa'], w['sW'], out,
                                                    m, n, options['SPLIT'], 256, enable_fp_fusion=False)
    return [q, d, f] if capture else []
