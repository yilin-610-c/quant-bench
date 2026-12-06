"""Library reference; ml_dtypes RNE is NOT a saturating conversion."""
import ml_dtypes
import numpy as np
from .spec import CLAMP, GROUP, validate


def quantize(x):
    validate(x)
    codes = np.empty(x.shape, np.uint8)
    scales = np.empty((x.shape[0], (x.shape[1]+GROUP-1)//GROUP), np.float32)
    powers = np.exp2(np.arange(-22, 121, dtype=np.float64))
    for g, start in enumerate(range(0, x.shape[1], GROUP)):
        block = x[:, start:start+GROUP]
        a = np.maximum(np.max(np.abs(block), axis=1), CLAMP)
        s = powers[np.searchsorted(448*powers, a)].astype(np.float32)
        q = np.divide(block, s[:, None], dtype=np.float32)
        assert np.isfinite(q).all() and np.all(np.abs(q) <= 448)
        codes[:, start:start+GROUP] = q.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
        scales[:, g] = s
    return dict(codes=codes, scales=scales)
