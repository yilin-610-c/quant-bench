import torch
from torch.utils.cpp_extension import load_inline

_cpp_src = r"""
#include <torch/extension.h>
void swiglu_quant_run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float warp_max[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    if (lane == 0) warp_max[warp] = val;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float v = (lane < nwarps) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();
    return warp_max[0];
}

__device__ __forceinline__ __half2 silu_mul_h2(__half2 gh, __half2 uh) {
    const float2 gf = __half22float2(gh);
    const float2 uf = __half22float2(uh);
    const float s0 = __fdividef(gf.x, 1.0f + __expf(-gf.x));
    const float s1 = __fdividef(gf.y, 1.0f + __expf(-gf.y));
    const __half2 sh = __floats2half2_rn(s0, s1);
    const float2 shf = __half22float2(sh);
    return __floats2half2_rn(shf.x * uf.x, shf.y * uf.y);
}

__device__ __forceinline__ __half silu_mul_h(__half gh, __half uh) {
    const float g = __half2float(gh);
    const float s = __fdividef(g, 1.0f + __expf(-g));
    const __half sh = __float2half_rn(s);
    return __float2half_rn(__half2float(sh) * __half2float(uh));
}

/* Vectorized 8-half (uint4) per-iteration path.  Shared memory holds the
   FP16-rounded intermediates so X is fetched from memory only once. */
__global__ void __launch_bounds__(1024)
vec8_kernel(const __half* __restrict__ X,
            int8_t* __restrict__ codes,
            __half* __restrict__ scales,
            int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int N8 = I >> 3;

    extern __shared__ __half2 s_v2[];

    const uint4* __restrict__ gv =
        reinterpret_cast<const uint4*>(X + (size_t)m * (size_t)(2 * I));
    const uint4* __restrict__ uv = gv + N8;

    float mx = 0.0f;
    for (int g = tid; g < N8; g += nthreads) {
        const uint4 a = __ldg(gv + g);
        const uint4 b = __ldg(uv + g);
        const __half2* pa = reinterpret_cast<const __half2*>(&a);
        const __half2* pb = reinterpret_cast<const __half2*>(&b);
        const int sbase = g << 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 v = silu_mul_h2(pa[j], pb[j]);
            s_v2[sbase + j] = v;
            const float2 f = __half22float2(v);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    const float peak = block_reduce_max(mx);

    if (tid == 0) {
        scales[m] = __float2half_rn(peak / 127.0f);
    }

    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    uint2* __restrict__ out = reinterpret_cast<uint2*>(codes + (size_t)m * (size_t)I);

    for (int g = tid; g < N8; g += nthreads) {
        const int sbase = g << 2;
        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(s_v2[sbase + j]);
            int c0 = __float2int_rn(f.x * d);
            int c1 = __float2int_rn(f.y * d);
            c0 = c0 < -128 ? -128 : (c0 > 127 ? 127 : c0);
            c1 = c1 < -128 ? -128 : (c1 > 127 ? 127 : c1);
            const uint32_t pr =
                ((uint32_t)(uint8_t)c0) | (((uint32_t)(uint8_t)c1) << 8);
            if (j < 2) w0 |= pr << (j * 16);
            else       w1 |= pr << ((j - 2) * 16);
        }
        out[g] = make_uint2(w0, w1);
    }
}

/* Generic fallback: shared-memory staging of FP16 intermediates. */
__global__ void generic_shared_kernel(const __half* __restrict__ X,
                                      int8_t* __restrict__ codes,
                                      __half* __restrict__ scales,
                                      int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    extern __shared__ __half smem_v[];

    const __half* gate = X + (size_t)m * (size_t)(2 * I);
    const __half* up = gate + I;

    float mx = 0.0f;
    for (int i = tid; i < I; i += nthreads) {
        const __half v = silu_mul_h(gate[i], up[i]);
        smem_v[i] = v;
        mx = fmaxf(mx, fabsf(__half2float(v)));
    }
    const float peak = block_reduce_max(mx);
    if (tid == 0) scales[m] = __float2half_rn(peak / 127.0f);
    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;
    for (int i = tid; i < I; i += nthreads) {
        int c = __float2int_rn(__half2float(smem_v[i]) * d);
        c = c < -128 ? -128 : (c > 127 ? 127 : c);
        out[i] = (int8_t)c;
    }
}

/* Generic fallback without shared memory (very wide rows): recompute. */
__global__ void generic_recompute_kernel(const __half* __restrict__ X,
                                         int8_t* __restrict__ codes,
                                         __half* __restrict__ scales,
                                         int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const __half* gate = X + (size_t)m * (size_t)(2 * I);
    const __half* up = gate + I;

    float mx = 0.0f;
    for (int i = tid; i < I; i += nthreads) {
        mx = fmaxf(mx, fabsf(__half2float(silu_mul_h(gate[i], up[i]))));
    }
    const float peak = block_reduce_max(mx);
    if (tid == 0) scales[m] = __float2half_rn(peak / 127.0f);
    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;
    for (int i = tid; i < I; i += nthreads) {
        int c = __float2int_rn(__half2float(silu_mul_h(gate[i], up[i])) * d);
        c = c < -128 ? -128 : (c > 127 ? 127 : c);
        out[i] = (int8_t)c;
    }
}

void swiglu_quant_run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales) {
    const int M = (int)X.size(0);
    const int I = (int)(X.size(1) >> 1);
    if (M <= 0 || I <= 0) return;

    const __half* xp = reinterpret_cast<const __half*>(X.data_ptr());
    int8_t* cp = reinterpret_cast<int8_t*>(codes.data_ptr());
    __half* sp = reinterpret_cast<__half*>(scales.data_ptr());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if ((I & 7) == 0 && I >= 8) {
        const int N8 = I >> 3;
        int block;
        if (N8 <= 32) block = 32;
        else if (N8 >= 1024) {
            int iters = (N8 + 1023) >> 10;
            int b = (N8 + iters - 1) / iters;
            b = ((b + 31) >> 5) << 5;
            block = b > 1024 ? 1024 : b;
        } else {
            int b = ((N8 + 31) >> 5) << 5;
            block = b > 1024 ? 1024 : b;
        }
        const size_t smem = (size_t)I * sizeof(__half);
        vec8_kernel<<<M, block, smem, stream>>>(xp, cp, sp, I);
        return;
    }

    const size_t smem = (size_t)I * sizeof(__half);
    int block = 1024;
    if (I < 1024) block = 512;
    if (I < 512) block = 256;
    if (I < 256) block = 128;
    if (I < 128) block = 64;
    if (I < 64) block = 32;

    if (smem <= 48 * 1024) {
        generic_shared_kernel<<<M, block, smem, stream>>>(xp, cp, sp, I);
    } else {
        generic_recompute_kernel<<<M, block, 0, stream>>>(xp, cp, sp, I);
    }
}
"""

_module = load_inline(
    name="swiglu_quant_v4",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["swiglu_quant_run"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)

run = _module.swiglu_quant_run
