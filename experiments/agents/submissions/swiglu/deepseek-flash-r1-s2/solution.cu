#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

// -----------------------------------------------------------------------------
// Device helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint4 compute8(const uint4& gu, const uint4& uu, float& local_max) {
    const __half2* g2 = reinterpret_cast<const __half2*>(&gu);
    const __half2* u2 = reinterpret_cast<const __half2*>(&uu);
    uint4 out;
    __half2* o2 = reinterpret_cast<__half2*>(&out);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 gf = __half22float2(g2[k]);
        float2 hf;
        hf.x = gf.x / (1.0f + expf(-gf.x));
        hf.y = gf.y / (1.0f + expf(-gf.y));

        __half2 h2 = __floats2half2_rn(hf.x, hf.y);
        __half2 v = __hmul2(h2, u2[k]);
        o2[k] = v;

        float2 vf = __half22float2(v);
        local_max = fmaxf(local_max, fmaxf(fabsf(vf.x), fabsf(vf.y)));
    }
    return out;
}

__device__ __forceinline__ __half compute_one(__half g_h, __half u_h, float& local_max) {
    float g = __half2float(g_h);
    float hf = g / (1.0f + expf(-g));
    __half h = __float2half_rn(hf);
    __half v = __hmul(h, u_h);
    local_max = fmaxf(local_max, fabsf(__half2float(v)));
    return v;
}

__device__ __forceinline__ unsigned long long quantize8(const uint4& vin, float d) {
    const __half2* v2 = reinterpret_cast<const __half2*>(&vin);
    unsigned long long pack = 0ULL;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 vf = __half22float2(v2[k]);

        int q0 = (int)rintf(vf.x * d);
        int q1 = (int)rintf(vf.y * d);

        q0 = q0 < -128 ? -128 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -128 ? -128 : (q1 > 127 ? 127 : q1);

        pack |= ((unsigned long long)(unsigned char)q0) << (16 * k);
        pack |= ((unsigned long long)(unsigned char)q1) << (16 * k + 8);
    }
    return pack;
}

__device__ __forceinline__ float block_reduce_max(float val, float* warp_max, float* s_out) {
    const unsigned mask = 0xffffffffu;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(mask, val, offset));
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    if (lane == 0) warp_max[wid] = val;
    __syncthreads();

    if (wid == 0) {
        val = (lane < nwarps) ? warp_max[lane] : 0.0f;

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_down_sync(mask, val, offset));
        }

        if (lane == 0) *s_out = val;
    }

    __syncthreads();
    return *s_out;
}

// -----------------------------------------------------------------------------
// Per-row kernel with shared-memory caching of V
// -----------------------------------------------------------------------------

template <bool VEC>
__global__ void perrow_kernel_smem(
    const __half* __restrict__ X,
    int I,
    int8_t* __restrict__ codes,
    __half* __restrict__ scales)
{
    extern __shared__ __align__(16) unsigned char dyn_smem[];
    __half* sv = reinterpret_cast<__half*>(dyn_smem);

    __shared__ float warp_max[32];
    __shared__ float s_peak;
    __shared__ float s_d;

    const int row = (int)blockIdx.x;
    const __half* xg = X + (size_t)row * (size_t)I * 2;
    const __half* xu = xg + I;
    int8_t* cout = codes + (size_t)row * (size_t)I;

    float local_max = 0.0f;

    if constexpr (VEC) {
        const int step = (int)blockDim.x * 8;
        int j = (int)threadIdx.x * 8;

        for (; j + 8 <= I; j += step) {
            uint4 gu = *reinterpret_cast<const uint4*>(xg + j);
            uint4 uu = *reinterpret_cast<const uint4*>(xu + j);
            uint4 vout = compute8(gu, uu, local_max);
            *reinterpret_cast<uint4*>(sv + j) = vout;
        }

        int rem_start = (I >> 3) << 3;
        for (int k = rem_start + (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            __half v = compute_one(xg[k], xu[k], local_max);
            sv[k] = v;
        }
    } else {
        for (int k = (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            __half v = compute_one(xg[k], xu[k], local_max);
            sv[k] = v;
        }
    }

    float peak = block_reduce_max(local_max, warp_max, &s_peak);

    if (threadIdx.x == 0) {
        scales[row] = __float2half_rn(peak / 127.0f);
        s_d = (peak != 0.0f) ? (127.0f / peak) : 0.0f;
    }
    __syncthreads();

    const float d = s_d;

    if constexpr (VEC) {
        const int step = (int)blockDim.x * 8;
        int j = (int)threadIdx.x * 8;

        for (; j + 8 <= I; j += step) {
            uint4 vin = *reinterpret_cast<const uint4*>(sv + j);
            unsigned long long pack = quantize8(vin, d);
            *reinterpret_cast<unsigned long long*>(cout + j) = pack;
        }

        int rem_start = (I >> 3) << 3;
        for (int k = rem_start + (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            float vf = __half2float(sv[k]);
            int q = (int)rintf(vf * d);
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            cout[k] = (int8_t)q;
        }
    } else {
        for (int k = (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            float vf = __half2float(sv[k]);
            int q = (int)rintf(vf * d);
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            cout[k] = (int8_t)q;
        }
    }
}

// -----------------------------------------------------------------------------
// Per-row kernel without shared-memory caching (recompute V in phase 2)
// -----------------------------------------------------------------------------

template <bool VEC>
__global__ void perrow_kernel_recompute(
    const __half* __restrict__ X,
    int I,
    int8_t* __restrict__ codes,
    __half* __restrict__ scales)
{
    __shared__ float warp_max[32];
    __shared__ float s_peak;
    __shared__ float s_d;

    const int row = (int)blockIdx.x;
    const __half* xg = X + (size_t)row * (size_t)I * 2;
    const __half* xu = xg + I;
    int8_t* cout = codes + (size_t)row * (size_t)I;

    float local_max = 0.0f;

    if constexpr (VEC) {
        const int step = (int)blockDim.x * 8;
        int j = (int)threadIdx.x * 8;

        for (; j + 8 <= I; j += step) {
            uint4 gu = *reinterpret_cast<const uint4*>(xg + j);
            uint4 uu = *reinterpret_cast<const uint4*>(xu + j);
            (void)compute8(gu, uu, local_max);
        }

        int rem_start = (I >> 3) << 3;
        for (int k = rem_start + (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            (void)compute_one(xg[k], xu[k], local_max);
        }
    } else {
        for (int k = (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            (void)compute_one(xg[k], xu[k], local_max);
        }
    }

    float peak = block_reduce_max(local_max, warp_max, &s_peak);

    if (threadIdx.x == 0) {
        scales[row] = __float2half_rn(peak / 127.0f);
        s_d = (peak != 0.0f) ? (127.0f / peak) : 0.0f;
    }
    __syncthreads();

    const float d = s_d;

    if constexpr (VEC) {
        const int step = (int)blockDim.x * 8;
        int j = (int)threadIdx.x * 8;

        for (; j + 8 <= I; j += step) {
            uint4 gu = *reinterpret_cast<const uint4*>(xg + j);
            uint4 uu = *reinterpret_cast<const uint4*>(xu + j);
            float dummy = 0.0f;
            uint4 vout = compute8(gu, uu, dummy);
            unsigned long long pack = quantize8(vout, d);
            *reinterpret_cast<unsigned long long*>(cout + j) = pack;
        }

        int rem_start = (I >> 3) << 3;
        for (int k = rem_start + (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            float dummy = 0.0f;
            __half v = compute_one(xg[k], xu[k], dummy);
            float vf = __half2float(v);
            int q = (int)rintf(vf * d);
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            cout[k] = (int8_t)q;
        }
    } else {
        for (int k = (int)threadIdx.x; k < I; k += (int)blockDim.x) {
            float dummy = 0.0f;
            __half v = compute_one(xg[k], xu[k], dummy);
            float vf = __half2float(v);
            int q = (int)rintf(vf * d);
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            cout[k] = (int8_t)q;
        }
    }
}

// -----------------------------------------------------------------------------
// Host entry point
// -----------------------------------------------------------------------------

static int pick_threads(int M, int I) {
    int t;
    if (M <= 16) t = 1024;
    else if (M <= 64) t = 512;
    else t = 256;
    if (t > I) {
        int groups = (I + 7) / 8;
        int g2 = ((groups + 31) / 32) * 32;
        t = g2 < 32 ? 32 : (g2 > t ? t : g2);
    }
    if (t < 32) t = 32;
    if (t > 1024) t = 1024;
    return t;
}

void run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales) {
    const int M = (int)X.size(0);
    const int twoI = (int)X.size(1);
    const int I = twoI / 2;
    if (M <= 0 || I <= 0) return;

    const __half* x = reinterpret_cast<const __half*>(X.data_ptr());
    int8_t* c = codes.data_ptr<int8_t>();
    __half* s = reinterpret_cast<__half*>(scales.data_ptr());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool vec = ((I & 7) == 0);
    const int threads = pick_threads(M, I);
    const size_t smem = (size_t)I * sizeof(__half);

    constexpr size_t DEFAULT_SMEM = 48 * 1024;
    constexpr size_t MAX_SMEM = 96 * 1024;

    if (smem <= DEFAULT_SMEM) {
        if (vec) {
            perrow_kernel_smem<true><<<M, threads, smem, stream>>>(x, I, c, s);
        } else {
            perrow_kernel_smem<false><<<M, threads, smem, stream>>>(x, I, c, s);
        }
    } else if (smem <= MAX_SMEM) {
        if (vec) {
            cudaFuncSetAttribute(
                perrow_kernel_smem<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem);
            perrow_kernel_smem<true><<<M, threads, smem, stream>>>(x, I, c, s);
        } else {
            cudaFuncSetAttribute(
                perrow_kernel_smem<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem);
            perrow_kernel_smem<false><<<M, threads, smem, stream>>>(x, I, c, s);
        }
    } else {
        if (vec) {
            perrow_kernel_recompute<true><<<M, threads, 0, stream>>>(x, I, c, s);
        } else {
            perrow_kernel_recompute<false><<<M, threads, 0, stream>>>(x, I, c, s);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve_swiglu_dynamic_a8");
}
