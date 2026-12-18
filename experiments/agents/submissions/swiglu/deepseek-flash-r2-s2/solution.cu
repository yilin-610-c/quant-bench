#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

template <int BLOCK>
__global__ void swiglu_a8_kernel(const __half* __restrict__ X,
                                 int8_t* __restrict__ codes,
                                 __half* __restrict__ scales,
                                 int M, int I) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const __half* gate = X + (size_t)row * (2 * (size_t)I);
    const __half* up = gate + I;

    extern __shared__ __half smem[];
    const int tid = threadIdx.x;
    float local_max = 0.0f;

    if ((I & 1) == 0) {
        const int n2 = I >> 1;
        const __half2* g2 = reinterpret_cast<const __half2*>(gate);
        const __half2* u2 = reinterpret_cast<const __half2*>(up);
        __half2* s2 = reinterpret_cast<__half2*>(smem);

        for (int j = tid; j < n2; j += BLOCK) {
            const float2 gf = __half22float2(g2[j]);
            const float e0 = __expf(-gf.x);
            const float e1 = __expf(-gf.y);
            const float silu0 = gf.x / (1.0f + e0);
            const float silu1 = gf.y / (1.0f + e1);
            const __half2 sh = __floats2half2_rn(silu0, silu1);
            const __half2 v = __hmul2(sh, u2[j]);
            s2[j] = v;
            const float2 vf = __half22float2(v);
            local_max = fmaxf(local_max, fmaxf(fabsf(vf.x), fabsf(vf.y)));
        }
    } else {
        for (int j = tid; j < I; j += BLOCK) {
            const float g = __half2float(gate[j]);
            const float silu = g / (1.0f + __expf(-g));
            const __half sh = __float2half_rn(silu);
            const __half v = __hmul(sh, up[j]);
            smem[j] = v;
            local_max = fmaxf(local_max, fabsf(__half2float(v)));
        }
    }

    __shared__ float warp_max[BLOCK / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float vmax = warp_reduce_max(local_max);
    if (lane == 0) warp_max[warp] = vmax;
    __syncthreads();

    __shared__ float sh_peak;
    if (warp == 0) {
        float w = (lane < (BLOCK / 32)) ? warp_max[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) {
            sh_peak = w;
            scales[row] = __float2half_rn(w / 127.0f);
        }
    }
    __syncthreads();

    const float peak = sh_peak;
    const float d = 127.0f / peak;
    int8_t* c = codes + (size_t)row * I;

    if ((I & 1) == 0) {
        const int n2 = I >> 1;
        const __half2* s2 = reinterpret_cast<const __half2*>(smem);
        char2* c2 = reinterpret_cast<char2*>(c);

        for (int j = tid; j < n2; j += BLOCK) {
            const float2 vf = __half22float2(s2[j]);
            int r0 = __float2int_rn(vf.x * d);
            int r1 = __float2int_rn(vf.y * d);
            if (r0 < -128) r0 = -128; else if (r0 > 127) r0 = 127;
            if (r1 < -128) r1 = -128; else if (r1 > 127) r1 = 127;
            char2 out;
            out.x = (char)r0;
            out.y = (char)r1;
            c2[j] = out;
        }
    } else {
        for (int j = tid; j < I; j += BLOCK) {
            const float vf = __half2float(smem[j]);
            int r = __float2int_rn(vf * d);
            if (r < -128) r = -128; else if (r > 127) r = 127;
            c[j] = (int8_t)r;
        }
    }
}

template <int BLOCK>
__global__ void swiglu_a8_recompute_kernel(const __half* __restrict__ X,
                                           int8_t* __restrict__ codes,
                                           __half* __restrict__ scales,
                                           int M, int I) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const __half* gate = X + (size_t)row * (2 * (size_t)I);
    const __half* up = gate + I;
    const int tid = threadIdx.x;
    float local_max = 0.0f;

    for (int j = tid; j < I; j += BLOCK) {
        const float g = __half2float(gate[j]);
        const float silu = g / (1.0f + __expf(-g));
        const __half sh = __float2half_rn(silu);
        const __half v = __hmul(sh, up[j]);
        local_max = fmaxf(local_max, fabsf(__half2float(v)));
    }

    __shared__ float warp_max[BLOCK / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float vmax = warp_reduce_max(local_max);
    if (lane == 0) warp_max[warp] = vmax;
    __syncthreads();

    __shared__ float sh_peak;
    if (warp == 0) {
        float w = (lane < (BLOCK / 32)) ? warp_max[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) {
            sh_peak = w;
            scales[row] = __float2half_rn(w / 127.0f);
        }
    }
    __syncthreads();

    const float peak = sh_peak;
    const float d = 127.0f / peak;
    int8_t* c = codes + (size_t)row * I;

    for (int j = tid; j < I; j += BLOCK) {
        const float g = __half2float(gate[j]);
        const float silu = g / (1.0f + __expf(-g));
        const __half sh = __float2half_rn(silu);
        const __half v = __hmul(sh, up[j]);
        const float vf = __half2float(v);
        int r = __float2int_rn(vf * d);
        if (r < -128) r = -128; else if (r > 127) r = 127;
        c[j] = (int8_t)r;
    }
}

void run(at::Tensor X, at::Tensor codes, at::Tensor scales) {
    const int M = (int)X.size(0);
    const int I = (int)(X.size(1) >> 1);

    const __half* x = reinterpret_cast<const __half*>(X.data_ptr<at::Half>());
    int8_t* c = codes.data_ptr<int8_t>();
    __half* s = reinterpret_cast<__half*>(scales.data_ptr<at::Half>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const size_t smem_bytes = (size_t)I * sizeof(__half);

    if (smem_bytes <= 48 * 1024) {
        if (I >= 4096) {
            swiglu_a8_kernel<1024><<<M, 1024, smem_bytes, stream>>>(x, c, s, M, I);
        } else if (I >= 1024) {
            swiglu_a8_kernel<512><<<M, 512, smem_bytes, stream>>>(x, c, s, M, I);
        } else {
            swiglu_a8_kernel<256><<<M, 256, smem_bytes, stream>>>(x, c, s, M, I);
        }
    } else {
        if (I >= 4096) {
            swiglu_a8_recompute_kernel<1024><<<M, 1024, 0, stream>>>(x, c, s, M, I);
        } else if (I >= 1024) {
            swiglu_a8_recompute_kernel<512><<<M, 512, 0, stream>>>(x, c, s, M, I);
        } else {
            swiglu_a8_recompute_kernel<256><<<M, 256, 0, stream>>>(x, c, s, M, I);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "QServe SwiGLU dynamic A8 quantization");
}
