#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

#define MAXT 192
#define CACHE_BYTES 34816

__device__ __forceinline__ int clamp_quant(float x) {
    int q = (int)rintf(x);
    q = q < 0 ? 0 : q;
    q = q > 15 ? 15 : q;
    return q;
}

__global__ __launch_bounds__(1024, 1) void kv4_kernel(
    const __half* __restrict__ QKV,
    const int32_t* __restrict__ PageIds,
    const int32_t* __restrict__ History,
    int8_t* __restrict__ Cache,
    __half* __restrict__ Y,
    int P
) {
    __shared__ __half q_s[4 * 128];
    __shared__ __half k_s[128];
    __shared__ __half v_s[128];
    __shared__ double cos_s[64];
    __shared__ double sin_s[64];
    __shared__ double w_s[4 * MAXT];
    __shared__ double partial[1024];
    __shared__ int pidK[4];
    __shared__ int pidV[4];
    __shared__ float sfK[MAXT], termK[MAXT], sfV[MAXT], termV[MAXT];

    const int b = blockIdx.y;
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int L = History[b];
    const int T = L + 1;
    const __half* row = QKV + (size_t)b * 6144;

    if (tid < P) {
        pidK[tid] = PageIds[(b * 2 + 0) * P + tid];
        pidV[tid] = PageIds[(b * 2 + 1) * P + tid];
    }

    if (tid < 64) {
        double j = (double)tid;
        double theta = pow(500000.0, -j / 64.0);
        double ang = (double)L * theta;
        double s, c;
        sincos(ang, &s, &c);
        sin_s[tid] = s;
        cos_s[tid] = c;
    }

    if (tid < 128) {
        v_s[tid] = row[5120 + g * 128 + tid];
    }

    __syncthreads();

    // Precompute scale / zero for history tokens.
    if (tid < L) {
        int t = tid;
        int p = t >> 6;
        int tt = t & 63;
        int idxm = g * 64 + tt;

        int pid = pidK[p];
        const uint8_t* page = reinterpret_cast<const uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;
        unsigned short su = *reinterpret_cast<const uint16_t*>(page + 32768 + 2 * idxm);
        unsigned short zu = *reinterpret_cast<const uint16_t*>(page + 33792 + 2 * idxm);
        float sf = __half2float(__ushort_as_half(su));
        float zf = __half2float(__ushort_as_half(zu));
        sfK[t] = sf;
        termK[t] = __half2float(__float2half_rn(-sf * zf));

        pid = pidV[p];
        page = reinterpret_cast<const uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;
        su = *reinterpret_cast<const uint16_t*>(page + 32768 + 2 * idxm);
        zu = *reinterpret_cast<const uint16_t*>(page + 33792 + 2 * idxm);
        sf = __half2float(__ushort_as_half(su));
        zf = __half2float(__ushort_as_half(zu));
        sfV[t] = sf;
        termV[t] = __half2float(__float2half_rn(-sf * zf));
    }

    // Rotate Q for the four query heads of this group.
    if (tid < 256) {
        int lh = tid >> 6;
        int j = tid & 63;
        int qhead = g * 4 + lh;
        double a = (double)__half2float(row[qhead * 128 + j]);
        double bb = (double)__half2float(row[qhead * 128 + j + 64]);
        double c = cos_s[j];
        double s = sin_s[j];
        double ac = __dmul_rn(a, c);
        double bs = __dmul_rn(bb, s);
        q_s[lh * 128 + j] = __double2half(__dsub_rn(ac, bs));
        double bc = __dmul_rn(bb, c);
        double as = __dmul_rn(a, s);
        q_s[lh * 128 + j + 64] = __double2half(__dadd_rn(bc, as));
    }

    // Rotate K for the KV head of this group.
    if (tid < 64) {
        int j = tid;
        double a = (double)__half2float(row[4096 + g * 128 + j]);
        double bb = (double)__half2float(row[4096 + g * 128 + j + 64]);
        double c = cos_s[j];
        double s = sin_s[j];
        double ac = __dmul_rn(a, c);
        double bs = __dmul_rn(bb, s);
        k_s[j] = __double2half(__dsub_rn(ac, bs));
        double bc = __dmul_rn(bb, c);
        double as = __dmul_rn(a, s);
        k_s[j + 64] = __double2half(__dadd_rn(bc, as));
    }

    __syncthreads();

    // Logits.
    {
        int warp = tid >> 5;
        int lane = tid & 31;
        int qh_local = warp >> 3;
        int sub = warp & 7;

        double qv[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            qv[k] = (double)__half2float(q_s[qh_local * 128 + d]);
        }

        const double inv_sqrt_128 = 11.313708498984761;

        for (int t = sub; t < T; t += 8) {
            double vals[4];
            if (t == L) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    vals[k] = (double)__half2float(k_s[lane * 4 + k]);
                }
            } else {
                int p = t >> 6;
                int tt = t & 63;
                int pid = pidK[p];
                const uint8_t* page =
                    reinterpret_cast<const uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;

                unsigned short bytes = *reinterpret_cast<const uint16_t*>(
                    page + g * 4096 + tt * 64 + lane * 2
                );

                float sf = sfK[t];
                float termf = termK[t];

                unsigned int b0 = bytes & 0xffu;
                unsigned int b1 = (bytes >> 8) & 0xffu;

                int c0 = (int)(b0 & 15u);
                int c1 = (int)((b0 >> 4) & 15u);
                int c2 = (int)(b1 & 15u);
                int c3 = (int)((b1 >> 4) & 15u);

                vals[0] = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c0, sf), termf)));
                vals[1] = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c1, sf), termf)));
                vals[2] = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c2, sf), termf)));
                vals[3] = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c3, sf), termf)));
            }

            double s = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s += qv[k] * vals[k];
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }

            if (lane == 0) {
                w_s[qh_local * MAXT + t] = s / inv_sqrt_128;
            }
        }
    }

    __syncthreads();

    // Softmax.
    {
        int warp = tid >> 5;
        int lane = tid & 31;
        if (warp < 4) {
            int qh_local = warp;
            double* wp = &w_s[qh_local * MAXT];

            double localmax = -1.0e300;
            for (int t = lane; t < T; t += 32) {
                localmax = fmax(localmax, wp[t]);
            }
            double maxv = localmax;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                maxv = fmax(maxv, __shfl_xor_sync(0xffffffffu, maxv, off));
            }

            double localsum = 0.0;
            for (int t = lane; t < T; t += 32) {
                float diff = (float)(wp[t] - maxv);
                float ef = __expf(diff);
                double e = (double)ef;
                wp[t] = e;
                localsum += e;
            }
            double sum = localsum;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }

            double denom = sum + 1.0e-6;
            for (int t = lane; t < T; t += 32) {
                wp[t] = wp[t] / denom;
            }
        }
    }

    __syncthreads();

    // Weighted V.
    {
        int o = tid & 511;
        int chunk = tid >> 9;
        int qh_local = o >> 7;
        int d = o & 127;

        double acc = 0.0;

        for (int t = chunk; t < T; t += 2) {
            double val;
            if (t == L) {
                val = (double)__half2float(v_s[d]);
            } else {
                int p = t >> 6;
                int tt = t & 63;
                int pid = pidV[p];
                const uint8_t* page =
                    reinterpret_cast<const uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;

                uint8_t byte = *reinterpret_cast<const uint8_t*>(
                    page + g * 4096 + tt * 64 + (d >> 1)
                );
                int c = (d & 1) ? ((byte >> 4) & 15) : (byte & 15);

                float sf = sfV[t];
                float termf = termV[t];
                float vf = __fadd_rn(__fmul_rn((float)c, sf), termf);
                val = (double)__half2float(__float2half_rn(vf));
            }

            double w = w_s[qh_local * MAXT + t];
            acc = __dadd_rn(acc, __dmul_rn(w, val));
        }

        partial[tid] = acc;
    }

    __syncthreads();

    if (tid < 512) {
        int qh_local = tid >> 7;
        int d = tid & 127;
        double total = __dadd_rn(partial[tid], partial[tid + 512]);
        Y[(size_t)(b * 32 + g * 4 + qh_local) * 128 + d] = __double2half(total);
    }

    // Append current K / V.
    {
        int warp = tid >> 5;
        int lane = tid & 31;

        if (warp == 0 || warp == 1) {
            int kv = warp;
            const __half* xs = (kv == 0) ? k_s : v_s;

            int d0 = lane * 4;
            float v0 = __half2float(xs[d0 + 0]);
            float v1 = __half2float(xs[d0 + 1]);
            float v2 = __half2float(xs[d0 + 2]);
            float v3 = __half2float(xs[d0 + 3]);

            float low = fminf(fminf(v0, v1), fminf(v2, v3));
            float high = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                low = fminf(low, __shfl_xor_sync(0xffffffffu, low, off));
                high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, off));
            }

            float range = high - low;
            __half hs = __float2half_rn(__fdiv_rn(range, 15.0f));
            __half hz = __float2half_rn(__fdiv_rn(__fmul_rn(-15.0f, low), range));

            float sf = __half2float(hs);
            float zf = __half2float(hz);
            float inv_s = __frcp_rn(sf);

            int q0 = clamp_quant(__fadd_rn(__fmul_rn(v0, inv_s), zf));
            int q1 = clamp_quant(__fadd_rn(__fmul_rn(v1, inv_s), zf));
            int q2 = clamp_quant(__fadd_rn(__fmul_rn(v2, inv_s), zf));
            int q3 = clamp_quant(__fadd_rn(__fmul_rn(v3, inv_s), zf));

            uint8_t b0 = (uint8_t)(q0 | (q1 << 4));
            uint8_t b1 = (uint8_t)(q2 | (q3 << 4));

            int p = L >> 6;
            int tt = L & 63;
            int pid = (kv == 0) ? pidK[p] : pidV[p];
            uint8_t* page =
                reinterpret_cast<uint8_t*>(Cache) + (size_t)pid * CACHE_BYTES;

            int off = g * 4096 + tt * 64 + lane * 2;
            page[off] = b0;
            page[off + 1] = b1;

            if (lane == 0) {
                int idxm = g * 64 + tt;
                *reinterpret_cast<uint16_t*>(page + 32768 + 2 * idxm) = __half_as_ushort(hs);
                *reinterpret_cast<uint16_t*>(page + 33792 + 2 * idxm) = __half_as_ushort(hz);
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

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    dim3 grid(8, M);
    kv4_kernel<<<grid, 1024, 0, stream>>>(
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
