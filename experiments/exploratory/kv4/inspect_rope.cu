// Diagnostic evaluation of the original upstream rotary helpers on the same K inputs.
#include "cudaTypeUtils.cuh"
#include "memoryUtils.h"
#include "decoderMaskedMultiheadAttention.h"
#include "decoderMaskedMultiheadAttentionUtils.h"
__global__ void project_k(const half* x, float* y, int heads, int steps, float base) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    const auto c = mmha::rotary_embedding_coefficient(2*i,128,base,1.f,(h/heads)%steps);
    int off = 128*h+i;
    const auto p = make_float2(__half2float(x[off]),__half2float(x[off+64]));
    const auto r = mmha::rotary_embedding_transform(p,c);
    y[off] = r.x;
    y[off+64] = r.y;
}
extern "C" int inspect(const half *x, float *y, int b, int steps) {
    project_k<<<b*steps*8,64>>>(x,y,8,steps,500000.f);
    return cudaGetLastError();
}
