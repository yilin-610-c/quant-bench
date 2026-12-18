#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

#define MAXT 192
#define CACHE_BYTES 34816

__constant__ double c_theta[64];

__device__ __forceinline__ float decv(int c, float sf, float term) {
    return __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c, sf), term)));
}

__device__ __forceinline__ int q4(float x) {
    int q = (int)rintf(x);
    q = q < 0 ? 0 : q;
    return q > 15 ? 15 : q;
}

__global__ __launch_bounds__(512, 2) void kv4_kernel(
    const __half* __restrict__ QKV,
    const int32_t* __restrict__ PageIds,
    const int32_t* __restrict__ History,
    int8_t* __restrict__ Cache,
    __half* __restrict__ Y,
    int P)
{
    const int b = blockIdx.y;
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int L = __ldg(&History[b]);
    const int T = L + 1;

    __shared__ __align__(16) uint8_t kdata[3 * 4096];
    __shared__ __align__(16) uint8_t vdata[3 * 4096];
    __shared__ __half scK[MAXT], zK[MAXT], scV[MAXT], zV[MAXT];
    __shared__ __half q_s[512];
    __shared__ __half k_s[128];
    __shared__ __half v_s[128];
    __shared__ float w_s[4 * MAXT];

    const __half* __restrict__ row = QKV + (size_t)b * 6144;
    const uint8_t* cbase = (const uint8_t*)Cache;
    const int npages = (L + 63) >> 6;

    // Copy this KV head's page data into shared.
    {
        const int total = npages * 256;
        for (int i = tid; i < total; i += 512) {
            int p = i >> 8;
            int off = (i & 255) << 4;
            int pk = __ldg(&PageIds[(b * 2 + 0) * P + p]);
            int pv = __ldg(&PageIds[(b * 2 + 1) * P + p]);
            const uint4* sp = (const uint4*)(cbase + (size_t)pk * CACHE_BYTES + g * 4096 + off);
            *(uint4*)(kdata + p * 4096 + off) = *sp;
            sp = (const uint4*)(cbase + (size_t)pv * CACHE_BYTES + g * 4096 + off);
            *(uint4*)(vdata + p * 4096 + off) = *sp;
        }
    }

    // Per-token metadata for history tokens.
    if (tid < L) {
        int t = tid;
        int p = t >> 6;
        int tt = t & 63;
        int idx = g * 64 + tt;
        const uint8_t* pg = cbase + (size_t)__ldg(&PageIds[(b * 2 + 0) * P + p]) * CACHE_BYTES;
        scK[t] = *(const __half*)(pg + 32768 + 2 * idx);
        zK[t]  = *(const __half*)(pg + 33792 + 2 * idx);
        pg = cbase + (size_t)__ldg(&PageIds[(b * 2 + 1) * P + p]) * CACHE_BYTES;
        scV[t] = *(const __half*)(pg + 32768 + 2 * idx);
        zV[t]  = *(const __half*)(pg + 33792 + 2 * idx);
    }

    if (tid < 128) v_s[tid] = row[5120 + g * 128 + tid];

    // Rotate Q: 512 threads, one output half each.
    {
        int lh = tid >> 7;
        int jj = tid & 127;
        int base = jj & 63;
        int qh = g * 4 + lh;
        double a  = (double)__half2float(row[qh * 128 + base]);
        double bb = (double)__half2float(row[qh * 128 + base + 64]);
        double ang = (double)L * c_theta[base];
        double s, c;
        sincos(ang, &s, &c);
        double out = (jj < 64)
            ? __dsub_rn(__dmul_rn(a, c), __dmul_rn(bb, s))
            : __dadd_rn(__dmul_rn(bb, c), __dmul_rn(a, s));
        q_s[lh * 128 + jj] = __double2half(out);
    }

    // Rotate K: 128 threads, one output half each.
    if (tid < 128) {
        int base = tid & 63;
        double a  = (double)__half2float(row[4096 + g * 128 + base]);
        double bb = (double)__half2float(row[4096 + g * 128 + base + 64]);
        double ang = (double)L * c_theta[base];
        double s, c;
        sincos(ang, &s, &c);
        double out = (tid < 64)
            ? __dsub_rn(__dmul_rn(a, c), __dmul_rn(bb, s))
            : __dadd_rn(__dmul_rn(bb, c), __dmul_rn(a, s));
        k_s[tid] = __double2half(out);
    }

    __syncthreads();

    // ---- Logits ----
    {
        const int qpair = warp >> 3;
        const int w8 = warp & 7;
        const int sub = lane & 7;
        const int tk = lane >> 3;
        const int qh0 = qpair * 2;

        float qa[16], qb[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            qa[k] = __half2float(q_s[qh0 * 128 + sub * 16 + k]);
            qb[k] = __half2float(q_s[(qh0 + 1) * 128 + sub * 16 + k]);
        }

        for (int base = 0; base < T; base += 32) {
            int t = base + w8 * 4 + tk;
            float4 acc;
            acc.x = 0.f; acc.y = 0.f; acc.z = 0.f; acc.w = 0.f;

            if (t < T) {
                if (t == L) {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        float kk = __half2float(k_s[sub * 16 + k]);
                        acc.x = fmaf(kk, qa[k], acc.x);
                        acc.y = fmaf(kk, qb[k], acc.y);
                    }
                } else {
                    int p = t >> 6;
                    int tt = t & 63;
                    float sf = __half2float(scK[t]);
                    float zf = __half2float(zK[t]);
                    float term = __half2float(__float2half_rn(-sf * zf));
                    const uint2 d8 = *(const uint2*)(kdata + p * 4096 + tt * 64 + sub * 8);
                    #pragma unroll
                    for (int wi = 0; wi < 2; ++wi) {
                        unsigned int bbv = (wi == 0) ? d8.x : d8.y;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int byte = (int)((bbv >> (8 * k)) & 0xffu);
                            float v0 = decv(byte & 15, sf, term);
                            float v1 = decv((byte >> 4) & 15, sf, term);
                            int idx = wi * 8 + k * 2;
                            acc.x = fmaf(v0, qa[idx], acc.x);
                            acc.y = fmaf(v0, qb[idx], acc.y);
                            acc.z = fmaf(v1, qa[idx + 1], acc.z);
                            acc.w = fmaf(v1, qb[idx + 1], acc.w);
                        }
                    }
                }
            }

            acc.x += acc.z;
            acc.y += acc.w;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                acc.x += __shfl_xor_sync(0xffffffffu, acc.x, off);
                acc.y += __shfl_xor_sync(0xffffffffu, acc.y, off);
            }
            if (t < T && sub == 0) {
                w_s[qh0 * MAXT + t] = acc.x * 0.08838834764831845f;
                w_s[(qh0 + 1) * MAXT + t] = acc.y * 0.08838834764831845f;
            }
        }
    }

    __syncthreads();

    // ---- Softmax ----
    if (warp < 4) {
        float* wp = &w_s[warp * MAXT];
        float mx = -3.0e38f;
        for (int t = lane; t < T; t += 32) mx = fmaxf(mx, wp[t]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        float sum = 0.f;
        for (int t = lane; t < T; t += 32) {
            float e = __expf(wp[t] - mx);
            wp[t] = e;
            sum += e;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        float den = sum + 1.0e-6f;
        for (int t = lane; t < T; t += 32) wp[t] = wp[t] / den;
    }

    __syncthreads();

    // ---- Weighted V ----
    {
        int chunk = tid & 15;
        int db = (tid >> 4) & 15;
        int pair = tid >> 8;
        int qh0 = pair * 2;
        int hg0 = g * 4 + qh0;

        float acc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.f;

        for (int t = chunk; t < T; t += 16) {
            float v[8];
            if (t == L) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = __half2float(v_s[db * 8 + k]);
            } else {
                int p = t >> 6;
                int tt = t & 63;
                float sf = __half2float(scV[t]);
                float zf = __half2float(zV[t]);
                float term = __half2float(__float2half_rn(-sf * zf));
                unsigned int bbv = *(const unsigned int*)(vdata + p * 4096 + tt * 64 + db * 4);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int byte = (int)((bbv >> (8 * k)) & 0xffu);
                    v[2 * k] = decv(byte & 15, sf, term);
                    v[2 * k + 1] = decv((byte >> 4) & 15, sf, term);
                }
            }
            float w0 = w_s[qh0 * MAXT + t];
            float w1 = w_s[(qh0 + 1) * MAXT + t];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(w0, v[k], acc[k]);
                acc[8 + k] = fmaf(w1, v[k], acc[8 + k]);
            }
        }

        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], off);
        }

        if (chunk == 0) {
            int d0 = db * 8;
            __half* y0 = Y + (size_t)(b * 32 + hg0) * 128 + d0;
            __half* y1 = Y + (size_t)(b * 32 + hg0 + 1) * 128 + d0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                *(__half2*)(y0 + 2 * k) = __floats2half2_rn(acc[2 * k], acc[2 * k + 1]);
                *(__half2*)(y1 + 2 * k) = __floats2half2_rn(acc[8 + 2 * k], acc[8 + 2 * k + 1]);
            }
        }
    }

    // ---- Append current K / V ----
    if (warp >= 14) {
        int kv = warp - 14;
        const __half* xs = (kv == 0) ? k_s : v_s;
        int d0 = lane * 4;
        float v0 = __half2float(xs[d0]);
        float v1 = __half2float(xs[d0 + 1]);
        float v2 = __half2float(xs[d0 + 2]);
        float v3 = __half2float(xs[d0 + 3]);
        float lo = fminf(fminf(v0, v1), fminf(v2, v3));
        float hi = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off));
        }
        float range = hi - lo;
        __half hs = __float2half_rn(__fdiv_rn(range, 15.0f));
        __half hz = __float2half_rn(__fdiv_rn(__fmul_rn(-15.0f, lo), range));
        float sf = __half2float(hs);
        float zf = __half2float(hz);
        float invs = 1.0f / sf;
        int c0 = q4(__fadd_rn(__fmul_rn(v0, invs), zf));
        int c1 = q4(__fadd_rn(__fmul_rn(v1, invs), zf));
        int c2 = q4(__fadd_rn(__fmul_rn(v2, invs), zf));
        int c3 = q4(__fadd_rn(__fmul_rn(v3, invs), zf));
        uint8_t b0 = (uint8_t)(c0 | (c1 << 4));
        uint8_t b1 = (uint8_t)(c2 | (c3 << 4));

        int p = L >> 6;
        int tt = L & 63;
        int pid = __ldg(&PageIds[(b * 2 + kv) * P + p]);
        uint8_t* pg = (uint8_t*)Cache + (size_t)pid * CACHE_BYTES;
        int off2 = g * 4096 + tt * 64 + lane * 2;
        pg[off2] = b0;
        pg[off2 + 1] = b1;
        if (lane == 0) {
            int idx = g * 64 + tt;
            *(uint16_t*)(pg + 32768 + 2 * idx) = __half_as_ushort(hs);
            *(uint16_t*)(pg + 33792 + 2 * idx) = __half_as_ushort(hz);
        }
    }
}

static bool g_init = false;

torch::Tensor run(
    torch::Tensor QKV,
    torch::Tensor PageIds,
    torch::Tensor History,
    torch::Tensor Cache,
    torch::Tensor Y)
{
    const int M = (int)QKV.size(0);
    if (M == 0) return Y;

    if (!g_init) {
        double h[64];
        for (int j = 0; j < 64; ++j) h[j] = pow(500000.0, -(double)j / 64.0);
        cudaMemcpyToSymbol(c_theta, h, sizeof(h));
        g_init = true;
    }

    const int P = (int)PageIds.size(2);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    dim3 grid(8, M);
    kv4_kernel<<<grid, 512, 0, st>>>(
        (const __half*)QKV.data_ptr(),
        PageIds.data_ptr<int32_t>(),
        History.data_ptr<int32_t>(),
        Cache.data_ptr<int8_t>(),
        (__half*)Y.data_ptr(),
        P);
    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "kv4 decode");
}
