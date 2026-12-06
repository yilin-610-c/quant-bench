"""FP8 v0.1: finite BF16 payloads, groups of 128, exact named outputs."""
from pathlib import Path
import numpy as np

CONTRACT = Path(__file__).resolve().parents[4]/'contracts/fp8_quant_semantic_contract_v0.1.md'
GROUP = 128
CLAMP = np.float32(1e-4)


def validate(x):
    if (x.dtype != np.float32 or x.ndim != 2 or min(x.shape) < 1
            or not np.isfinite(x).all() or np.any(x.view(np.uint32) & 0xffff)):
        raise ValueError('Expected a nonempty matrix of finite BF16 values carried in float32')


def static_spec(x):
    validate(x)
    m, k = x.shape
    return dict(task_id='fp8_quant', M=m, K=k, input_dtypes={'X': 'bfloat16'}, outputs=[
        dict(name='codes', shape=[m, k], dtype='uint8'),
        dict(name='scales', shape=[m, (k+GROUP-1)//GROUP], dtype='float32')])
