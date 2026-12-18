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

__device__ __forceinline__ __half compute_middle_half(__half gh, __half uh) {
    const float g = __half2float(gh);
    const float e = __expf(-g);
    const float s = __fdividef(g, 1.0f + e);
    const __half sh = __float2half_rn(s);
    const float u = __half2float(uh);
    return __float2half_rn(__half2float(sh) * u);
}

__device__ __forceinline__ __half2 compute_middle_half2(__half2 gh, __half2 uh) {
    const float2 gf = __half22float2(gh);
    const float2 uf = __half22float2(uh);

    const float e0 = __expf(-gf.x);
    const float e1 = __expf(-gf.y);

    const __half2 sh = __floats2half2_rn(
        __fdividef(gf.x, 1.0f + e0),
        __fdividef(gf.y, 1.0f + e1)
    );

    const float2 shf = __half22float2(sh);
    return __floats2half2_rn(shf.x * uf.x, shf.y * uf.y);
}

__global__ void swiglu_quant_shared_h2_kernel(const __half* __restrict__ X,
                                               int8_t* __restrict__ codes,
                                               __half* __restrict__ scales,
                                               int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int npairs = I >> 1;

    extern __shared__ __half smem_v[];
    __half2* smem_h2 = reinterpret_cast<__half2*>(smem_v);

    const __half2* gate2 = reinterpret_cast<const __half2*>(
        X + (size_t)m * (size_t)(2 * I)
    );
    const __half2* up2 = gate2 + (I >> 1);

    float local_max = 0.0f;
    for (int p = tid; p < npairs; p += nthreads) {
        const __half2 vh = compute_middle_half2(gate2[p], up2[p]);
        smem_h2[p] = vh;
        const float2 vf = __half22float2(vh);
        local_max = fmaxf(local_max, fmaxf(fabsf(vf.x), fabsf(vf.y)));
    }

    const float peak = block_reduce_max(local_max);

    if (tid == 0) {
        scales[m] = __float2half_rn(peak / 127.0f);
    }

    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;
    int16_t* out16 = reinterpret_cast<int16_t*>(out);

    for (int p = tid; p < npairs; p += nthreads) {
        const float2 vf = __half22float2(smem_h2[p]);

        int c0 = __float2int_rn(vf.x * d);
        int c1 = __float2int_rn(vf.y * d);

        c0 = c0 < -128 ? -128 : (c0 > 127 ? 127 : c0);
        c1 = c1 < -128 ? -128 : (c1 > 127 ? 127 : c1);

        const uint16_t packed =
            (uint16_t)(uint8_t)c0 | ((uint16_t)(uint8_t)c1 << 8);
        out16[p] = (int16_t)packed;
    }
}

__global__ void swiglu_quant_shared_kernel(const __half* __restrict__ X,
                                            int8_t* __restrict__ codes,
                                            __half* __restrict__ scales,
                                            int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    extern __shared__ __half smem_v[];

    const __half* gate = X + (size_t)m * (size_t)(2 * I);
    const __half* up = gate + I;

    float local_max = 0.0f;
    for (int i = tid; i < I; i += nthreads) {
        const __half vh = compute_middle_half(gate[i], up[i]);
        smem_v[i] = vh;
        local_max = fmaxf(local_max, fabsf(__half2float(vh)));
    }

    const float peak = block_reduce_max(local_max);

    if (tid == 0) {
        scales[m] = __float2half_rn(peak / 127.0f);
    }

    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;

    for (int i = tid; i < I; i += nthreads) {
        const float middle = __half2float(smem_v[i]);
        int c = __float2int_rn(middle * d);
        c = c < -128 ? -128 : (c > 127 ? 127 : c);
        out[i] = (int8_t)c;
    }
}

__global__ void swiglu_quant_recompute_kernel(const __half* __restrict__ X,
                                               int8_t* __restrict__ codes,
                                               __half* __restrict__ scales,
                                               int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    const __half* gate = X + (size_t)m * (size_t)(2 * I);
    const __half* up = gate + I;

    float local_max = 0.0f;
    for (int i = tid; i < I; i += nthreads) {
        const __half vh = compute_middle_half(gate[i], up[i]);
        local_max = fmaxf(local_max, fabsf(__half2float(vh)));
    }

    const float peak = block_reduce_max(local_max);

    if (tid == 0) {
        scales[m] = __float2half_rn(peak / 127.0f);
    }

    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;

    for (int i = tid; i < I; i += nthreads) {
        const __half vh = compute_middle_half(gate[i], up[i]);
        const float middle = __half2float(vh);
        int c = __float2int_rn(middle * d);
        c = c < -128 ? -128 : (c > 127 ? 127 : c);
        out[i] = (int8_t)c;
    }
}

void swiglu_quant_run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales) {
    const int M = (int)X.size(0);
    const int I = (int)(X.size(1) / 2);
    if (M == 0 || I == 0) return;

    const bool even = ((I & 1) == 0);
    const int work = even ? (I >> 1) : I;

    int threads;
    if (work <= 32) threads = 32;
    else if (work <= 64) threads = 64;
    else if (work <= 128) threads = 128;
    else if (work <= 256) threads = 256;
    else if (work <= 512) threads = 512;
    else threads = 1024;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const __half* xptr = reinterpret_cast<const __half*>(X.data_ptr());
    int8_t* cptr = reinterpret_cast<int8_t*>(codes.data_ptr());
    __half* sptr = reinterpret_cast<__half*>(scales.data_ptr());

    const size_t shared_bytes = (size_t)I * sizeof(__half);

    if (shared_bytes <= 48 * 1024) {
        if (even) {
            swiglu_quant_shared_h2_kernel<<<M, threads, shared_bytes, stream>>>(
                xptr, cptr, sptr, I
            );
        } else {
            swiglu_quant_shared_kernel<<<M, threads, shared_bytes, stream>>>(
                xptr, cptr, sptr, I
            );
        }
    } else {
        swiglu_quant_recompute_kernel<<<M, threads, 0, stream>>>(
            xptr, cptr, sptr, I
        );
    }
}
"""

_module = load_inline(
    name="swiglu_quant_v1",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["swiglu_quant_run"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def run(X, codes, scales):
    _module.swiglu_quant_run(X, codes, scales)
