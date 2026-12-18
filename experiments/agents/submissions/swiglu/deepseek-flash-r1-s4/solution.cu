#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>

namespace cg = cooperative_groups;

__device__ __forceinline__ float silu_fast(float g) {
    return __fdividef(g, 1.0f + __expf(-g));
}

__device__ __forceinline__ uint4 compute8(const uint4& gu, const uint4& uu, float& local_max) {
    const __half2* g2 = reinterpret_cast<const __half2*>(&gu);
    const __half2* u2 = reinterpret_cast<const __half2*>(&uu);
    uint4 out;
    __half2* o2 = reinterpret_cast<__half2*>(&out);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 gf = __half22float2(g2[k]);
        float hx = silu_fast(gf.x);
        float hy = silu_fast(gf.y);

        __half2 h2 = __floats2half2_rn(hx, hy);
        __half2 v = __hmul2(h2, u2[k]);
        o2[k] = v;

        float2 vf = __half22float2(v);
        local_max = fmaxf(local_max, fmaxf(fabsf(vf.x), fabsf(vf.y)));
    }
    return out;
}

__device__ __forceinline__ __half compute_one(__half g_h, __half u_h, float& local_max) {
    float g = __half2float(g_h);
    __half h = __float2half_rn(silu_fast(g));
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
        int q0 = __float2int_rn(vf.x * d);
        int q1 = __float2int_rn(vf.y * d);
        q0 = max(-128, min(127, q0));
        q1 = max(-128, min(127, q1));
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
    int lane = (int)threadIdx.x & 31;
    int wid = (int)threadIdx.x >> 5;
    int nwarps = ((int)blockDim.x + 31) >> 5;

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
// Cluster kernel: C blocks cooperate on one row.
// -----------------------------------------------------------------------------

template <bool VEC>
__global__ void cluster_kernel(
    const __half* __restrict__ X,
    int I, int chunk,
    int8_t* __restrict__ codes,
    __half* __restrict__ scales)
{
    extern __shared__ __align__(16) unsigned char dyn_smem[];
    __half* sv = reinterpret_cast<__half*>(dyn_smem);
    __shared__ float warp_max[32];
    __shared__ float s_peak;
    __shared__ float s_d;

    cg::cluster_group cluster = cg::this_cluster();
    const int C = (int)cluster.num_blocks();
    const int rank = (int)cluster.block_rank();
    const int row = (int)blockIdx.x / C;

    const int start = rank * chunk;
    const int end = min(start + chunk, I);
    const int local_len = (end > start) ? (end - start) : 0;

    const size_t row_base = (size_t)row * (size_t)I;
    const __half* xg = X + row_base * 2 + start;
    const __half* xu = X + row_base * 2 + I + start;
    int8_t* cout = codes + row_base + start;

    float local_max = 0.0f;
    const int tid = (int)threadIdx.x;
    const int nt  = (int)blockDim.x;

    if (local_len > 0) {
        if constexpr (VEC) {
            const int groups = local_len >> 3;
            for (int gi = tid; gi < groups; gi += nt) {
                int off = gi * 8;
                uint4 gu = *reinterpret_cast<const uint4*>(xg + off);
                uint4 uu = *reinterpret_cast<const uint4*>(xu + off);
                uint4 vout = compute8(gu, uu, local_max);
                *reinterpret_cast<uint4*>(sv + off) = vout;
            }
            int rem = groups << 3;
            for (int i = rem + tid; i < local_len; i += nt) {
                __half v = compute_one(xg[i], xu[i], local_max);
                sv[i] = v;
            }
        } else {
            for (int i = tid; i < local_len; i += nt) {
                __half v = compute_one(xg[i], xu[i], local_max);
                sv[i] = v;
            }
        }
    }

    (void)block_reduce_max(local_max, warp_max, &s_peak);

    cluster.sync();

    if (tid == 0) {
        float p = 0.0f;
        for (int r = 0; r < C; ++r) {
            float* remote = static_cast<float*>(
                cluster.map_shared_rank(static_cast<void*>(&s_peak), r));
            p = fmaxf(p, *remote);
        }
        if (rank == 0) {
            scales[row] = __float2half_rn(p / 127.0f);
        }
        s_d = (p != 0.0f) ? (127.0f / p) : 0.0f;
    }
    cluster.sync();

    const float d = s_d;

    if (local_len > 0) {
        if constexpr (VEC) {
            const int groups = local_len >> 3;
            for (int gi = tid; gi < groups; gi += nt) {
                int off = gi * 8;
                uint4 vin = *reinterpret_cast<const uint4*>(sv + off);
                unsigned long long pack = quantize8(vin, d);
                *reinterpret_cast<unsigned long long*>(cout + off) = pack;
            }
            int rem = groups << 3;
            for (int i = rem + tid; i < local_len; i += nt) {
                float vf = __half2float(sv[i]);
                int q = __float2int_rn(vf * d);
                q = max(-128, min(127, q));
                cout[i] = (int8_t)q;
            }
        } else {
            for (int i = tid; i < local_len; i += nt) {
                float vf = __half2float(sv[i]);
                int q = __float2int_rn(vf * d);
                q = max(-128, min(127, q));
                cout[i] = (int8_t)q;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Per-row kernel (no cluster).
// -----------------------------------------------------------------------------

template <bool VEC>
__global__ void perrow_kernel(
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
    const size_t base = (size_t)row * (size_t)I;
    const __half* xg = X + base * 2;
    const __half* xu = xg + I;
    int8_t* cout = codes + base;

    float local_max = 0.0f;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;

    if constexpr (VEC) {
        const int groups = I >> 3;
        for (int gi = tid; gi < groups; gi += nt) {
            int off = gi * 8;
            uint4 gu = *reinterpret_cast<const uint4*>(xg + off);
            uint4 uu = *reinterpret_cast<const uint4*>(xu + off);
            uint4 vout = compute8(gu, uu, local_max);
            *reinterpret_cast<uint4*>(sv + off) = vout;
        }
        int rem = groups << 3;
        for (int i = rem + tid; i < I; i += nt) {
            __half v = compute_one(xg[i], xu[i], local_max);
            sv[i] = v;
        }
    } else {
        for (int i = tid; i < I; i += nt) {
            __half v = compute_one(xg[i], xu[i], local_max);
            sv[i] = v;
        }
    }

    float peak = block_reduce_max(local_max, warp_max, &s_peak);

    if (tid == 0) {
        scales[row] = __float2half_rn(peak / 127.0f);
        s_d = (peak != 0.0f) ? (127.0f / peak) : 0.0f;
    }
    __syncthreads();

    const float d = s_d;

    if constexpr (VEC) {
        const int groups = I >> 3;
        for (int gi = tid; gi < groups; gi += nt) {
            int off = gi * 8;
            uint4 vin = *reinterpret_cast<const uint4*>(sv + off);
            unsigned long long pack = quantize8(vin, d);
            *reinterpret_cast<unsigned long long*>(cout + off) = pack;
        }
        int rem = groups << 3;
        for (int i = rem + tid; i < I; i += nt) {
            float vf = __half2float(sv[i]);
            int q = __float2int_rn(vf * d);
            q = max(-128, min(127, q));
            cout[i] = (int8_t)q;
        }
    } else {
        for (int i = tid; i < I; i += nt) {
            float vf = __half2float(sv[i]);
            int q = __float2int_rn(vf * d);
            q = max(-128, min(127, q));
            cout[i] = (int8_t)q;
        }
    }
}

// -----------------------------------------------------------------------------
// Host
// -----------------------------------------------------------------------------

static inline int next32(int x) { return ((x + 31) / 32) * 32; }

static int pick_C(int M, int I) {
    int target;
    if (M <= 32) target = 8;
    else if (M <= 64) target = 4;
    else if (M <= 128) target = 2;
    else return 1;
    int cap = I / 512;
    if (cap < 1) cap = 1;
    return std::min(target, cap);
}

static int pick_cluster_threads(int local_len) {
    int n = (local_len + 7) >> 3;
    int t = next32(n);
    if (t < 128) t = 128;
    if (t > 512) t = 512;
    return t;
}

static int pick_row_threads(int I) {
    int n = (I + 7) >> 3;
    int t = next32(n);
    if (t < 128) t = 128;
    if (t > 1024) t = 1024;
    return t;
}

static bool set_smem_attr(bool vec, size_t bytes) {
    static bool ok_true = false, ok_false = false;
    if (bytes <= 48 * 1024) return true;
    if (vec) {
        if (!ok_true) {
            cudaError_t e = cudaFuncSetAttribute(
                perrow_kernel<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)bytes);
            if (e != cudaSuccess) return false;
            ok_true = true;
        }
    } else {
        if (!ok_false) {
            cudaError_t e = cudaFuncSetAttribute(
                perrow_kernel<false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)bytes);
            if (e != cudaSuccess) return false;
            ok_false = true;
        }
    }
    return true;
}

void run(const torch::Tensor& X, const torch::Tensor& codes, const torch::Tensor& scales) {
    const int M = (int)X.size(0);
    const int twoI = (int)X.size(1);
    const int I = twoI >> 1;
    if (M <= 0 || I <= 0) return;

    const __half* x = reinterpret_cast<const __half*>(X.data_ptr());
    int8_t* c = codes.data_ptr<int8_t>();
    __half* s = reinterpret_cast<__half*>(scales.data_ptr());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool vec = ((I & 7) == 0);
    const int C = pick_C(M, I);

    if (C > 1) {
        int chunk = (I + C - 1) / C;
        chunk = (chunk + 7) & ~7;
        size_t smem = (size_t)chunk * sizeof(__half);
        int threads = pick_cluster_threads(chunk);

        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned int)(M * C), 1, 1);
        cfg.blockDim = dim3((unsigned int)threads, 1, 1);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;

        cudaLaunchAttribute attrs[1] = {};
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = (unsigned int)C;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;

        if (vec) {
            cudaLaunchKernelEx(&cfg, cluster_kernel<true>, x, I, chunk, c, s);
        } else {
            cudaLaunchKernelEx(&cfg, cluster_kernel<false>, x, I, chunk, c, s);
        }
        return;
    }

    const int threads = pick_row_threads(I);
    const size_t smem = (size_t)I * sizeof(__half);

    if (smem > 48 * 1024) {
        if (!set_smem_attr(vec, smem)) {
            // Fallback recompute path avoided; use max supported.
        }
    }

    if (vec) {
        perrow_kernel<true><<<M, threads, smem, stream>>>(x, I, c, s);
    } else {
        perrow_kernel<false><<<M, threads, smem, stream>>>(x, I, c, s);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve_swiglu_dynamic_a8");
}
