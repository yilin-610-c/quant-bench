import triton
import triton.language as tl


@triton.jit
def _row(X, C, S, I: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    base = X + row * (2 * I) + j
    g = tl.load(base, j < I, other=0).to(tl.float32)
    up = tl.load(base + I, j < I, other=0).to(tl.float32)
    silu = (g / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    h = (silu * up).to(tl.float16).to(tl.float32)
    peak = tl.max(tl.abs(h), axis=0)
    v = h * tl.div_rn(127., peak)
    code = tl.inline_asm_elementwise("cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
                                    args=[v], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(C + row * I + j, code.to(tl.int8), j < I)
    tl.store(S + row, peak / 127.0)


def run(X, codes, scales):
    m, width = codes.shape
    _row[(m,)](X, codes, scales, width, triton.next_power_of_2(width))
