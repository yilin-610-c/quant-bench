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

__device__ __forceinline__ __half compute_middle_half(__half gh, __half uh) {
    const float g = __half2float(gh);
    const float e = __expf(-g);
    const float s = __fdividef(g, 1.0f + e);
    const __half sh = __float2half_rn(s);
    const float u = __half2float(uh);
    return __float2half_rn(__half2float(sh) * u);
}

template<int ITERS>
__global__ void swiglu_vec_kernel(const __half* __restrict__ X,
                                   int8_t* __restrict__ codes,
                                   __half* __restrict__ scales,
                                   int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    const __half* gate = X + (size_t)m * (size_t)(2 * I);
    const __half* up = gate + I;

    __half2 reg[ITERS * 4];
    float mx = 0.0f;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int base = (it * stride + tid) * 8;
        if (base < I) {
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + base));
            const uint4 uv = __ldg(reinterpret_cast<const uint4*>(up + base));
            const __half2* gp = reinterpret_cast<const __half2*>(&gv);
            const __half2* up2 = reinterpret_cast<const __half2*>(&uv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 v = compute_middle_half2(gp[j], up2[j]);
                reg[it * 4 + j] = v;
                const float2 f = __half22float2(v);
                mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }

    const float peak = block_reduce_max(mx);

    if (tid == 0) {
        scales[m] = __float2half_rn(peak / 127.0f);
    }

    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int base = (it * stride + tid) * 8;
        if (base < I) {
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(reg[it * 4 + j]);
                int c0 = __float2int_rn(f.x * d);
                int c1 = __float2int_rn(f.y * d);
                c0 = c0 < -128 ? -128 : (c0 > 127 ? 127 : c0);
                c1 = c1 < -128 ? -128 : (c1 > 127 ? 127 : c1);
                const uint32_t pair = ((uint32_t)(uint8_t)c0) | (((uint32_t)(uint8_t)c1) << 8);
                if (j < 2) w0 |= pair << (j * 16);
                else w1 |= pair << ((j - 2) * 16);
            }
            *reinterpret_cast<uint2*>(out + base) = make_uint2(w0, w1);
        }
    }
}

__global__ void swiglu_shared_kernel(const __half* __restrict__ X,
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
    if (tid == 0) scales[m] = __float2half_rn(peak / 127.0f);
    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;
    for (int i = tid; i < I; i += nthreads) {
        const float middle = __half2float(smem_v[i]);
        int c = __float2int_rn(middle * d);
        c = c < -128 ? -128 : (c > 127 ? 127 : c);
        out[i] = (int8_t)c;
    }
}

__global__ void swiglu_recompute_kernel(const __half* __restrict__ X,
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
    if (tid == 0) scales[m] = __float2half_rn(peak / 127.0f);
    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;
    for (int i = tid; i < I; i += nthreads) {
        const __half vh = compute_middle_half(gate[i], up[i]);
        int c = __float2int_rn(__half2float(vh) * d);
        c = c < -128 ? -128 : (c > 127 ? 127 : c);
        out[i] = (int8_t)c;
    }
}

void swiglu_quant_run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales) {
    const int M = (int)X.size(0);
    const int I = (int)(X.size(1) / 2);
    if (M == 0 || I == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const __half* xptr = reinterpret_cast<const __half*>(X.data_ptr());
    int8_t* cptr = reinterpret_cast<int8_t*>(codes.data_ptr());
    __half* sptr = reinterpret_cast<__half*>(scales.data_ptr());

    const int threads = 1024;
    const bool vec_ok = ((I & 7) == 0) && (I <= threads * 8 * 4);

    if (vec_ok) {
        int iters = (I + threads * 8 - 1) / (threads * 8);
        if (iters <= 0) iters = 1;
        if (iters == 1) {
            swiglu_vec_kernel<1><<<M, threads, 0, stream>>>(xptr, cptr, sptr, I);
        } else if (iters == 2) {
            swiglu_vec_kernel<2><<<M, threads, 0, stream>>>(xptr, cptr, sptr, I);
        } else if (iters == 3) {
            swiglu_vec_kernel<3><<<M, threads, 0, stream>>>(xptr, cptr, sptr, I);
        } else {
            swiglu_vec_kernel<4><<<M, threads, 0, stream>>>(xptr, cptr, sptr, I);
        }
    } else {
        size_t shared_bytes = (size_t)I * sizeof(__half);
        int th = 1024;
        if (I < 1024) th = 512;
        if (I < 512) th = 256;
        if (I < 256) th = 128;
        if (I < 128) th = 64;
        if (I < 64) th = 32;
        if (shared_bytes <= 48 * 1024) {
            swiglu_shared_kernel<<<M, th, shared_bytes, stream>>>(xptr, cptr, sptr, I);
        } else {
            swiglu_recompute_kernel<<<M, th, 0, stream>>>(xptr, cptr, sptr, I);
        }
    }
}
"""

_module = load_inline(
    name="swiglu_quant_v2",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["swiglu_quant_run"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def run(X, codes, scales):
    _module.swiglu_quant_run(X, codes, scales)
