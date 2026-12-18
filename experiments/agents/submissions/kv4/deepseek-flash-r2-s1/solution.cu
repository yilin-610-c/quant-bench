#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

#define MAXT 192
#define CACHE_BYTES 34816
#define SHMEM_BYTES 62464

__device__ __forceinline__ __half d2h(double x) {
    if (isnan(x)) return __ushort_as_half(0x7e00);

    unsigned short sign = signbit(x) ? 0x8000u : 0u;
    double a = fabs(x);

    if (a == 0.0) return __ushort_as_half(sign);
    if (a >= 65520.0) return __ushort_as_half(sign | 0x7c00u);

    int e;
    double m = frexp(a, &e);
    int E = e + 14;

    unsigned short bits;
    if (E <= 0) {
        long long q = llrint(a * 16777216.0); // 2^24
        if (q >= 1024) bits = (1u << 10);
        else bits = (unsigned short)q;
    } else {
        long long scaled = llrint(m * 2048.0);
        if (scaled >= 2048) {
            ++E;
            scaled = 0;
        } else {
            scaled -= 1024;
        }

        if (E >= 31) {
            bits = 0x7c00u;
        } else {
            bits = ((unsigned short)E << 10) | ((unsigned short)scaled & 0x03ffu);
        }
    }
    return __ushort_as_half(sign | bits);
}

__device__ __forceinline__ double h2d(__half h) {
    return (double)__half2float(h);
}

__device__ __forceinline__ int clamp_quant(float x) {
    int q = (int)rintf(x);
    q = q < 0 ? 0 : q;
    q = q > 15 ? 15 : q;
    return q;
}

__device__ __forceinline__ void decode4(
    unsigned short bytes,
    float sf,
    float termf,
    double vals[4]
) {
    unsigned int b0 = bytes & 0xffu;
    unsigned int b1 = (bytes >> 8) & 0xffu;

    int c0 = (int)(b0 & 15u);
    int c1 = (int)((b0 >> 4) & 15u);
    int c2 = (int)(b1 & 15u);
    int c3 = (int)((b1 >> 4) & 15u);

    float v0 = __fadd_rn(__fmul_rn((float)c0, sf), termf);
    float v1 = __fadd_rn(__fmul_rn((float)c1, sf), termf);
    float v2 = __fadd_rn(__fmul_rn((float)c2, sf), termf);
    float v3 = __fadd_rn(__fmul_rn((float)c3, sf), termf);

    vals[0] = h2d(__float2half_rn(v0));
    vals[1] = h2d(__float2half_rn(v1));
    vals[2] = h2d(__float2half_rn(v2));
    vals[3] = h2d(__float2half_rn(v3));
}

__global__ void kv4_kernel(
    const __half* __restrict__ QKV,
    const int32_t* __restrict__ PageIds,
    const int32_t* __restrict__ History,
    int8_t* __restrict__ Cache,
    __half* __restrict__ Y,
    int P
) {
    extern __shared__ unsigned char smem[];

    __half* q_s = reinterpret_cast<__half*>(smem);              // 4096
    __half* k_s = q_s + 4096;                                   // 1024
    __half* v_s = k_s + 1024;                                   // 1024
    double* cos_s = reinterpret_cast<double*>(v_s + 1024);      // 64
    double* sin_s = cos_s + 64;                                 // 64
    double* w_s = sin_s + 64;                                   // 32 * MAXT

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;                                   // 0..15

    const int L = History[b];
    const int T = L + 1;

    const __half* row = QKV + (size_t)b * 6144;

    if (tid < 64) {
        double j = (double)tid;
        double theta = pow(500000.0, -j / 64.0);
        double ang = (double)L * theta;
        double s, c;
        sincos(ang, &s, &c);
        sin_s[tid] = s;
        cos_s[tid] = c;
    }

    for (int i = tid; i < 1024; i += blockDim.x) {
        v_s[i] = row[5120 + i];
    }

    __syncthreads();

    // Rotate Q.
    for (int idx = tid; idx < 2048; idx += blockDim.x) {
        int h = idx >> 6;
        int j = idx & 63;

        double a = h2d(row[h * 128 + j]);
        double bb = h2d(row[h * 128 + j + 64]);
        double c = cos_s[j];
        double s = sin_s[j];

        double ac = __dmul_rn(a, c);
        double bs = __dmul_rn(bb, s);
        q_s[h * 128 + j] = d2h(__dsub_rn(ac, bs));

        double bc = __dmul_rn(bb, c);
        double as = __dmul_rn(a, s);
        q_s[h * 128 + j + 64] = d2h(__dadd_rn(bc, as));
    }

    // Rotate K.
    for (int idx = tid; idx < 512; idx += blockDim.x) {
        int h = idx >> 6;
        int j = idx & 63;

        double a = h2d(row[4096 + h * 128 + j]);
        double bb = h2d(row[4096 + h * 128 + j + 64]);
        double c = cos_s[j];
        double s = sin_s[j];

        double ac = __dmul_rn(a, c);
        double bs = __dmul_rn(bb, s);
        k_s[h * 128 + j] = d2h(__dsub_rn(ac, bs));

        double bc = __dmul_rn(bb, c);
        double as = __dmul_rn(a, s);
        k_s[h * 128 + j + 64] = d2h(__dadd_rn(bc, as));
    }

    __syncthreads();

    const int g = warp >> 1;       // KV head 0..7
    const int sub = warp & 1;      // 0 or 1
    const int hbase = g * 4 + sub * 2;

    // Preload Q values for this lane's four dimensions and two query heads.
    double qv[2][4];
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            qv[hh][k] = h2d(q_s[(hbase + hh) * 128 + d]);
        }
    }

    const double inv_sqrt_128 = 11.313708498984761;

    // Logits.
    for (int t = 0; t < T; ++t) {
        double vals[4];

        if (t == L) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int d = lane * 4 + k;
                vals[k] = h2d(k_s[g * 128 + d]);
            }
        } else {
            int p = t >> 6;
            int tt = t & 63;
            int pid = PageIds[(b * 2 + 0) * P + p];

            const uint8_t* page =
                reinterpret_cast<const uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;

            int idxm = g * 64 + tt;

            unsigned short su =
                *reinterpret_cast<const unsigned short*>(page + 32768 + 2 * idxm);
            unsigned short zu =
                *reinterpret_cast<const unsigned short*>(page + 33792 + 2 * idxm);

            __half hs = __ushort_as_half(su);
            __half hz = __ushort_as_half(zu);

            float sf = __half2float(hs);
            float zf = __half2float(hz);
            float termf = __half2float(__float2half_rn(-sf * zf));

            unsigned short bytes =
                *reinterpret_cast<const unsigned short*>(
                    page + g * 4096 + tt * 64 + lane * 2
                );

            decode4(bytes, sf, termf, vals);
        }

        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            double s = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s += qv[hh][k] * vals[k];
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }

            if (lane == 0) {
                w_s[(hbase + hh) * MAXT + t] = s / inv_sqrt_128;
            }
        }
    }

    // Softmax over the T logical tokens.
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        int qhead = hbase + hh;
        double* wp = &w_s[qhead * MAXT];

        double localmax = -1.0e300;
        for (int t = lane; t < T; t += 32) {
            localmax = fmax(localmax, wp[t]);
        }

        double maxv = localmax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            maxv = fmax(maxv, __shfl_xor_sync(0xffffffffu, maxv, off));
        }

        double local_sum = 0.0;
        for (int t = lane; t < T; t += 32) {
            double e = exp(wp[t] - maxv);
            wp[t] = e;
            local_sum += e;
        }

        double sum = local_sum;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }

        double denom = sum + 1.0e-6;
        for (int t = lane; t < T; t += 32) {
            wp[t] = wp[t] / denom;
        }
    }

    // Weighted V accumulation.
    double acc[2][4];
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[hh][k] = 0.0;
        }
    }

    for (int t = 0; t < T; ++t) {
        double vals[4];

        if (t == L) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int d = lane * 4 + k;
                vals[k] = h2d(v_s[g * 128 + d]);
            }
        } else {
            int p = t >> 6;
            int tt = t & 63;
            int pid = PageIds[(b * 2 + 1) * P + p];

            const uint8_t* page =
                reinterpret_cast<const uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;

            int idxm = g * 64 + tt;

            unsigned short su =
                *reinterpret_cast<const unsigned short*>(page + 32768 + 2 * idxm);
            unsigned short zu =
                *reinterpret_cast<const unsigned short*>(page + 33792 + 2 * idxm);

            __half hs = __ushort_as_half(su);
            __half hz = __ushort_as_half(zu);

            float sf = __half2float(hs);
            float zf = __half2float(hz);
            float termf = __half2float(__float2half_rn(-sf * zf));

            unsigned short bytes =
                *reinterpret_cast<const unsigned short*>(
                    page + g * 4096 + tt * 64 + lane * 2
                );

            decode4(bytes, sf, termf, vals);
        }

        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            double w = w_s[(hbase + hh) * MAXT + t];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[hh][k] = __dadd_rn(acc[hh][k], __dmul_rn(w, vals[k]));
            }
        }
    }

    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        int qhead = hbase + hh;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            Y[(size_t)(b * 32 + qhead) * 128 + d] = d2h(acc[hh][k]);
        }
    }

    // Append current K/V for this KV head.
    if (sub == 0) {
        int p = L >> 6;
        int tt = L & 63;
        int idxm = g * 64 + tt;

        #pragma unroll 1
        for (int kv = 0; kv < 2; ++kv) {
            const __half* xh = (kv == 0 ? k_s : v_s) + g * 128;

            float lmin = 1.0e30f;
            float lmax = -1.0e30f;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float vv = __half2float(xh[lane * 4 + k]);
                lmin = fminf(lmin, vv);
                lmax = fmaxf(lmax, vv);
            }

            float low = lmin;
            float high = lmax;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                low = fminf(low, __shfl_xor_sync(0xffffffffu, low, off));
                high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, off));
            }

            float range = high - low;

            __half hs = __float2half_rn(__fdiv_rn(range, 15.0f));
            __half hz = __float2half_rn(
                __fdiv_rn(__fmul_rn(-15.0f, low), range)
            );

            float sf = __half2float(hs);
            float zf = __half2float(hz);
            float inv_s = __frcp_rn(sf);

            float v0 = __half2float(xh[lane * 4 + 0]);
            float v1 = __half2float(xh[lane * 4 + 1]);
            float v2 = __half2float(xh[lane * 4 + 2]);
            float v3 = __half2float(xh[lane * 4 + 3]);

            int q0 = clamp_quant(__fadd_rn(__fmul_rn(v0, inv_s), zf));
            int q1 = clamp_quant(__fadd_rn(__fmul_rn(v1, inv_s), zf));
            int q2 = clamp_quant(__fadd_rn(__fmul_rn(v2, inv_s), zf));
            int q3 = clamp_quant(__fadd_rn(__fmul_rn(v3, inv_s), zf));

            uint8_t b0 = (uint8_t)(q0 | (q1 << 4));
            uint8_t b1 = (uint8_t)(q2 | (q3 << 4));

            int pid = PageIds[(b * 2 + kv) * P + p];

            uint8_t* page =
                reinterpret_cast<uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;

            int off_data = g * 4096 + tt * 64 + lane * 2;
            page[off_data] = b0;
            page[off_data + 1] = b1;

            if (lane == 0) {
                *reinterpret_cast<unsigned short*>(
                    page + 32768 + 2 * idxm
                ) = __half_as_ushort(hs);

                *reinterpret_cast<unsigned short*>(
                    page + 33792 + 2 * idxm
                ) = __half_as_ushort(hz);
            }
        }
    }
}

torch::Tensor run(
    torch::Tensor QKV,
    torch::Tensor PageIds,
    torch::Tensor History,
    torch::Tensor Cache,
    torch::Tensor Y
) {
    const int M = (int)QKV.size(0);
    const int P = (int)PageIds.size(2);

    if (M == 0) return Y;

    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            kv4_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            SHMEM_BYTES
        );
        configured = true;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    kv4_kernel<<<M, 512, SHMEM_BYTES, stream>>>(
        reinterpret_cast<const __half*>(QKV.data_ptr<at::Half>()),
        PageIds.data_ptr<int32_t>(),
        History.data_ptr<int32_t>(),
        Cache.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        P
    );

    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "kv4 decode");
}
