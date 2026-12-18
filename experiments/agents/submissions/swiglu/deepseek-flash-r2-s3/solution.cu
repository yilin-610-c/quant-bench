#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ __half2 silu_h2(__half2 g) {
    float2 gf = __half22float2(g);
    float a = gf.x / (1.0f + __expf(-gf.x));
    float b = gf.y / (1.0f + __expf(-gf.y));
    return __floats2half2_rn(a, b);
}

template <int BLOCK>
__global__ void swiglu_kernel(const __half* __restrict__ X,
                              int8_t* __restrict__ codes,
                              __half* __restrict__ scales,
                              int M, int I, bool vec) {
    const int row = blockIdx.x;
    const __half* gate = X + (size_t)row * (2 * (size_t)I);
    const __half* up = gate + I;
    const int tid = threadIdx.x;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* smem = reinterpret_cast<__half*>(smem_raw);

    float local_max = 0.0f;

    if (vec) {
        const int stride = BLOCK * 8;
        for (int base = tid * 8; base < I; base += stride) {
            uint4 gu = __ldg(reinterpret_cast<const uint4*>(gate + base));
            uint4 uu = __ldg(reinterpret_cast<const uint4*>(up + base));
            __half2* g2 = reinterpret_cast<__half2*>(&gu);
            __half2* u2 = reinterpret_cast<__half2*>(&uu);
            uint4 ov;
            __half2* o2 = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int k = 0; k < 4; k++) o2[k] = __hmul2(silu_h2(g2[k]), u2[k]);
            *reinterpret_cast<uint4*>(smem + base) = ov;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 vf = __half22float2(o2[k]);
                local_max = fmaxf(local_max, fmaxf(fabsf(vf.x), fabsf(vf.y)));
            }
        }
    } else {
        for (int j = tid; j < I; j += BLOCK) {
            float g = __half2float(gate[j]);
            float a = g / (1.0f + __expf(-g));
            __half sh = __float2half_rn(a);
            __half v = __hmul(sh, up[j]);
            smem[j] = v;
            local_max = fmaxf(local_max, fabsf(__half2float(v)));
        }
    }

    __shared__ float wmax[BLOCK / 32];
    __shared__ float sh_peak;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float vm = warp_reduce_max(local_max);
    if (lane == 0) wmax[warp] = vm;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < (BLOCK / 32)) ? wmax[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) {
            sh_peak = w;
            scales[row] = __float2half_rn(w / 127.0f);
        }
    }
    __syncthreads();

    const float d = 127.0f / sh_peak;
    int8_t* c = codes + (size_t)row * I;

    if (vec) {
        const int stride = BLOCK * 8;
        for (int base = tid * 8; base < I; base += stride) {
            uint4 sv = *reinterpret_cast<const uint4*>(smem + base);
            __half2* v2 = reinterpret_cast<__half2*>(&sv);
            union { int8_t b[8]; uint2 u; } out;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 vf = __half22float2(v2[k]);
                int r0 = __float2int_rn(vf.x * d);
                int r1 = __float2int_rn(vf.y * d);
                r0 = r0 < -128 ? -128 : (r0 > 127 ? 127 : r0);
                r1 = r1 < -128 ? -128 : (r1 > 127 ? 127 : r1);
                out.b[2 * k] = (int8_t)r0;
                out.b[2 * k + 1] = (int8_t)r1;
            }
            *reinterpret_cast<uint2*>(c + base) = out.u;
        }
    } else {
        for (int j = tid; j < I; j += BLOCK) {
            float vf = __half2float(smem[j]);
            int r = __float2int_rn(vf * d);
            r = r < -128 ? -128 : (r > 127 ? 127 : r);
            c[j] = (int8_t)r;
        }
    }
}

template <int BLOCK>
__global__ void swiglu_recompute_kernel(const __half* __restrict__ X,
                                        int8_t* __restrict__ codes,
                                        __half* __restrict__ scales,
                                        int M, int I, bool vec) {
    const int row = blockIdx.x;
    const __half* gate = X + (size_t)row * (2 * (size_t)I);
    const __half* up = gate + I;
    const int tid = threadIdx.x;

    float local_max = 0.0f;

    if (vec) {
        const int stride = BLOCK * 8;
        for (int base = tid * 8; base < I; base += stride) {
            uint4 gu = __ldg(reinterpret_cast<const uint4*>(gate + base));
            uint4 uu = __ldg(reinterpret_cast<const uint4*>(up + base));
            __half2* g2 = reinterpret_cast<__half2*>(&gu);
            __half2* u2 = reinterpret_cast<__half2*>(&uu);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                __half2 v = __hmul2(silu_h2(g2[k]), u2[k]);
                float2 vf = __half22float2(v);
                local_max = fmaxf(local_max, fmaxf(fabsf(vf.x), fabsf(vf.y)));
            }
        }
    } else {
        for (int j = tid; j < I; j += BLOCK) {
            float g = __half2float(gate[j]);
            float a = g / (1.0f + __expf(-g));
            __half sh = __float2half_rn(a);
            __half v = __hmul(sh, up[j]);
            local_max = fmaxf(local_max, fabsf(__half2float(v)));
        }
    }

    __shared__ float wmax[BLOCK / 32];
    __shared__ float sh_peak;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float vm = warp_reduce_max(local_max);
    if (lane == 0) wmax[warp] = vm;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < (BLOCK / 32)) ? wmax[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) {
            sh_peak = w;
            scales[row] = __float2half_rn(w / 127.0f);
        }
    }
    __syncthreads();

    const float d = 127.0f / sh_peak;
    int8_t* c = codes + (size_t)row * I;

    if (vec) {
        const int stride = BLOCK * 8;
        for (int base = tid * 8; base < I; base += stride) {
            uint4 gu = __ldg(reinterpret_cast<const uint4*>(gate + base));
            uint4 uu = __ldg(reinterpret_cast<const uint4*>(up + base));
            __half2* g2 = reinterpret_cast<__half2*>(&gu);
            __half2* u2 = reinterpret_cast<__half2*>(&uu);
            union { int8_t b[8]; uint2 u; } out;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                __half2 v = __hmul2(silu_h2(g2[k]), u2[k]);
                float2 vf = __half22float2(v);
                int r0 = __float2int_rn(vf.x * d);
                int r1 = __float2int_rn(vf.y * d);
                r0 = r0 < -128 ? -128 : (r0 > 127 ? 127 : r0);
                r1 = r1 < -128 ? -128 : (r1 > 127 ? 127 : r1);
                out.b[2 * k] = (int8_t)r0;
                out.b[2 * k + 1] = (int8_t)r1;
            }
            *reinterpret_cast<uint2*>(c + base) = out.u;
        }
    } else {
        for (int j = tid; j < I; j += BLOCK) {
            float g = __half2float(gate[j]);
            float a = g / (1.0f + __expf(-g));
            __half sh = __float2half_rn(a);
            __half v = __hmul(sh, up[j]);
            float vf = __half2float(v);
            int r = __float2int_rn(vf * d);
            r = r < -128 ? -128 : (r > 127 ? 127 : r);
            c[j] = (int8_t)r;
        }
    }
}

void run(at::Tensor X, at::Tensor codes, at::Tensor scales) {
    const int M = (int)X.size(0);
    const int I = (int)(X.size(1) >> 1);

    const __half* x = static_cast<const __half*>(X.data_ptr());
    int8_t* c = static_cast<int8_t*>(codes.data_ptr());
    __half* s = static_cast<__half*>(scales.data_ptr());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const size_t smem_bytes = (size_t)I * sizeof(__half);
    const bool vec = ((I & 7) == 0);

    if (smem_bytes <= 48 * 1024) {
        if (I >= 2048) {
            swiglu_kernel<1024><<<M, 1024, smem_bytes, stream>>>(x, c, s, M, I, vec);
        } else if (I >= 256) {
            swiglu_kernel<512><<<M, 512, smem_bytes, stream>>>(x, c, s, M, I, vec);
        } else {
            swiglu_kernel<256><<<M, 256, smem_bytes, stream>>>(x, c, s, M, I, vec);
        }
    } else {
        if (I >= 2048) {
            swiglu_recompute_kernel<1024><<<M, 1024, 0, stream>>>(x, c, s, M, I, vec);
        } else if (I >= 256) {
            swiglu_recompute_kernel<512><<<M, 512, 0, stream>>>(x, c, s, M, I, vec);
        } else {
            swiglu_recompute_kernel<256><<<M, 256, 0, stream>>>(x, c, s, M, I, vec);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "QServe SwiGLU dynamic A8 quantization");
}
