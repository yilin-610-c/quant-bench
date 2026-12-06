"""Parent-only witnesses and seeded BF16 matrices; no answers cross IPC."""
import ml_dtypes
import numpy as np


def witnesses():
    x = np.zeros((5, 257), np.float32)
    x[0, :7] = [400, 1.0625, 1.1875, -1.0625, -1.1875, 2**-10, -2**-10]
    x[0, 128] = 448; x[0, 256] = 450
    x[1, 1] = -0.
    x[2, :6] = [0., -0., 2**-20, -2**-20, 2**-32, 2**-31]
    x[3, :128] = (np.arange(128, dtype=np.uint32) << 16).view(np.float32)
    x[4, :4] = np.array([0x7f7f0000, 0x00010000, 0x80010000, 0x80000000], np.uint32).view(np.float32)
    return x


def fixtures(split, seed):
    if split not in ('dev', 'hidden'):
        raise ValueError('split must be dev or hidden')
    yield 'witnesses', witnesses()
    rng = np.random.default_rng(seed if split == 'dev' else seed+2**32)
    shapes = {(m, k) for m in (1, 16, 64, 256) for k in (128, 256, 512, 1024, 4096, 8192)}
    shapes |= {(m, k) for m in (1, 32, 64) for k in (4096, 8192)} | {(1, 100), (16, 200)}
    if split == 'hidden':
        shapes |= {(3, 129), (17, 513)}
    for m, k in sorted(shapes):
        x = rng.standard_normal((m, k))*np.exp2(rng.integers(-20, 101, (m, 1)))
        yield f'random-{m}x{k}', x.astype(ml_dtypes.bfloat16).astype(np.float32)
