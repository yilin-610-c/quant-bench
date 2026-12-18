"""Provisional H100 arithmetic envelope for the two explicitly rounded FP16 stages."""

import torch


def output_bounds(x):
    """Keep the FP16 stores discrete. Propagate extrema through absmax and division."""
    code_bounds = [[], []]
    scale_bounds = [[], []]
    eps = torch.finfo(torch.float32).eps
    for rows in x.split(16):
        g, up = rows.double().chunk(2, dim=1)
        silu = g * torch.sigmoid(g)
        # Pilot envelope: allow FP32 exp/range-reduction and divide variation.
        # This is an explicit modeling assumption, not a universal libdevice bound.
        err = silu.abs() * (8 + 2 * g.abs()) * eps
        a = ((silu - err).half().double() * up).half().double()
        b = ((silu + err).half().double() * up).half().double()
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        near = torch.where(lo * hi <= 0, 0., torch.minimum(lo.abs(), hi.abs()))
        p_min = near.amax(1, keepdim=True)
        p_max = torch.maximum(lo.abs(), hi.abs()).amax(1, keepdim=True)
        if (p_min <= 0).any() or not torch.isfinite(p_max).all():
            raise ValueError("indeterminate row in provisional SwiGLU envelope")
        lower = 127 * lo / torch.where(lo < 0, p_min, p_max)
        upper = 127 * hi / torch.where(hi < 0, p_max, p_min)
        for side, value, peak, sign in [(0, lower, p_min, -1), (1, upper, p_max, 1)]:
            # Two FP32 operations: form 127/peak, then multiply by the intermediate.
            code_bounds[side].append((value + sign * 4 * eps * value.abs()).round().clamp(-127,127).to(torch.int8))
            rounded_scale = (peak.flatten() / 127 * (1 + sign * 2 * eps)).half()
            # This task admits only strictly positive, finite FP16 output scales.
            scale_bounds[side].append(rounded_scale.clamp(2.**-24, 65504.))
    return {key: tuple(torch.cat(parts) for parts in bounds)
            for key, bounds in [('codes', code_bounds), ('scales', scale_bounds)]}
