"""Standalone CPU smoke solution; not a performance baseline."""
import ml_dtypes
import numpy as np
import torch


def prepare(weights, static_spec):
    return None


def run(ctx, inputs, out):
    assert inputs['X'].dtype == torch.bfloat16 and inputs['X'].device.type == 'cpu'
    x = inputs['X'].float().numpy()
    for g, start in enumerate(range(0, x.shape[1], 128)):
        block = x[:, start:start+128]
        a = np.maximum(np.max(np.abs(block), axis=1), np.float32(1e-4))
        exponent = np.frexp(a)[1]-9
        exponent += np.ldexp(np.full(a.shape, 448.), exponent) < a
        scale = np.exp2(exponent).astype(np.float32)
        codes = (block/scale[:, None]).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
        out['codes'][:, start:start+128].copy_(torch.from_numpy(codes))
        out['scales'][:, g].copy_(torch.from_numpy(scale))


def release(ctx):
    pass
