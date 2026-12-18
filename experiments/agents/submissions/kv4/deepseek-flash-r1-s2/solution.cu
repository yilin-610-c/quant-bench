#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>

#define N_CHUNKS 8
#define NTHREADS (4 * N_CHUNKS * 32)
#define MAX_TOK 200

__device__ __forceinline__ double wsum_d(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ double wmax_d(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

__global__ __launch_bounds__(NTHREADS, 1)
void qserve_kv4_decode_v2(
    const __half* __restrict__ QKV,
    const int* __restrict__ PageIds,
    const int* __restrict__ History,
    int8_t* __restrict__ Cache,
    __half* __restrict__ Y,
    int M, int P)
{
    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int L = History[b];
    const int NTOK = L + 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = warp / N_CHUNKS;
    const int c = warp % N_CHUNKS;

    __shared__ double s_cos[64];
    __shared__ double s_sin[64];
    __shared__ __half s_qrot[4][128];
    __shared__ __half s_kcur[128];
    __shared__ __half s_vcur[128];
    __shared__ double s_scores[4][MAX_TOK];
    __shared__ double s_maxp[4][N_CHUNKS];
    __shared__ double s_sump[4][N_CHUNKS];
    __shared__ double s_vp[4][N_CHUNKS][32][4];

    const __half* qkv_row = QKV + (size_t)b * 6144;

    if (tid < 64) {
        const int j = tid;
        const double theta = (double)L * pow(500000.0, -(double)j / 64.0);
        s_cos[j] = cos(theta);
        s_sin[j] = sin(theta);
    }
    __syncthreads();

    if (tid < 512) {
        const int qh = tid >> 7;
        const int cc = tid & 127;
        const __half* qptr = qkv_row + (qh + 4 * g) * 128;
        const double co = s_cos[cc & 63];
        const double si = s_sin[cc & 63];
        double val;
        if (cc < 64) {
            const double a = (double)__half2float(qptr[cc]);
            const double bb = (double)__half2float(qptr[cc + 64]);
            val = __dsub_rn(__dmul_rn(a, co), __dmul_rn(bb, si));
        } else {
            const double a = (double)__half2float(qptr[cc - 64]);
            const double bb = (double)__half2float(qptr[cc]);
            val = __dadd_rn(__dmul_rn(bb, co), __dmul_rn(a, si));
        }
        s_qrot[qh][cc] = __double2half(val);
    }
    if (tid < 128) {
        const int cc = tid;
        const __half* kptr = qkv_row + 4096 + g * 128;
        const __half* vptr = qkv_row + 5120 + g * 128;
        const double co = s_cos[cc & 63];
        const double si = s_sin[cc & 63];
        double val;
        if (cc < 64) {
            const double a = (double)__half2float(kptr[cc]);
            const double bb = (double)__half2float(kptr[cc + 64]);
            val = __dsub_rn(__dmul_rn(a, co), __dmul_rn(bb, si));
        } else {
            const double a = (double)__half2float(kptr[cc - 64]);
            const double bb = (double)__half2float(kptr[cc]);
            val = __dadd_rn(__dmul_rn(bb, co), __dmul_rn(a, si));
        }
        s_kcur[cc] = __double2half(val);
        s_vcur[cc] = vptr[cc];
    }
    __syncthreads();

    const int* pk = PageIds + (b * 2 + 0) * P;
    const int* pv = PageIds + (b * 2 + 1) * P;
    const int start = (c * NTOK) / N_CHUNKS;
    const int end = ((c + 1) * NTOK) / N_CHUNKS;
    const int base_c = lane * 4;
    const int meta_base = 128 * g;

    double qd[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qd[i] = (double)__half2float(s_qrot[q][base_c + i]);

    double local_max = -INFINITY;
    for (int t = start; t < end; ++t) {
        double sum = 0.0;
        if (t < L) {
            const int page = pk[t >> 6];
            const int pos = t & 63;
            const int8_t* p = Cache + (size_t)page * 34816;
            const int8_t* slot = p + g * 4096 + pos * 64;
            const uint16_t b16 = *reinterpret_cast<const uint16_t*>(slot + 2 * lane);
            const int meta = meta_base + 2 * pos;
            const __half s = *reinterpret_cast<const __half*>(p + 32768 + meta);
            const __half z = *reinterpret_cast<const __half*>(p + 33792 + meta);
            const __half offh = __hmul(__hneg(s), z);
            const float sf = __half2float(s);
            const float of = __half2float(offh);
            {
                const int cc = (b16) & 0xF;
                const double kk = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                sum = __dadd_rn(sum, __dmul_rn(qd[0], kk));
            }
            {
                const int cc = (b16 >> 4) & 0xF;
                const double kk = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                sum = __dadd_rn(sum, __dmul_rn(qd[1], kk));
            }
            {
                const int cc = (b16 >> 8) & 0xF;
                const double kk = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                sum = __dadd_rn(sum, __dmul_rn(qd[2], kk));
            }
            {
                const int cc = (b16 >> 12) & 0xF;
                const double kk = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                sum = __dadd_rn(sum, __dmul_rn(qd[3], kk));
            }
        } else {
            const double k0 = (double)__half2float(s_kcur[base_c + 0]);
            const double k1 = (double)__half2float(s_kcur[base_c + 1]);
            const double k2 = (double)__half2float(s_kcur[base_c + 2]);
            const double k3 = (double)__half2float(s_kcur[base_c + 3]);
            sum = __dadd_rn(sum, __dmul_rn(qd[0], k0));
            sum = __dadd_rn(sum, __dmul_rn(qd[1], k1));
            sum = __dadd_rn(sum, __dmul_rn(qd[2], k2));
            sum = __dadd_rn(sum, __dmul_rn(qd[3], k3));
        }
        sum = wsum_d(sum);
        const double sc = sum * 0.08838834764831845;
        if (lane == 0) s_scores[q][t] = sc;
        local_max = fmax(local_max, sc);
    }
    local_max = wmax_d(local_max);
    if (lane == 0) s_maxp[q][c] = local_max;
    __syncthreads();

    double gmax = s_maxp[q][0];
    #pragma unroll
    for (int cc2 = 1; cc2 < N_CHUNKS; ++cc2) gmax = fmax(gmax, s_maxp[q][cc2]);

    double local_sum = 0.0;
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (int t = start; t < end; ++t) {
        const double e = exp(s_scores[q][t] - gmax);
        local_sum += e;
        if (t < L) {
            const int page = pv[t >> 6];
            const int pos = t & 63;
            const int8_t* p = Cache + (size_t)page * 34816;
            const int8_t* slot = p + g * 4096 + pos * 64;
            const uint16_t b16 = *reinterpret_cast<const uint16_t*>(slot + 2 * lane);
            const int meta = meta_base + 2 * pos;
            const __half s = *reinterpret_cast<const __half*>(p + 32768 + meta);
            const __half z = *reinterpret_cast<const __half*>(p + 33792 + meta);
            const __half offh = __hmul(__hneg(s), z);
            const float sf = __half2float(s);
            const float of = __half2float(offh);
            {
                const int cc = (b16) & 0xF;
                const double vv = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                acc0 = __dadd_rn(acc0, __dmul_rn(e, vv));
            }
            {
                const int cc = (b16 >> 4) & 0xF;
                const double vv = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                acc1 = __dadd_rn(acc1, __dmul_rn(e, vv));
            }
            {
                const int cc = (b16 >> 8) & 0xF;
                const double vv = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                acc2 = __dadd_rn(acc2, __dmul_rn(e, vv));
            }
            {
                const int cc = (b16 >> 12) & 0xF;
                const double vv = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)cc, sf), of)));
                acc3 = __dadd_rn(acc3, __dmul_rn(e, vv));
            }
        } else {
            acc0 = __dadd_rn(acc0, __dmul_rn(e, (double)__half2float(s_vcur[base_c + 0])));
            acc1 = __dadd_rn(acc1, __dmul_rn(e, (double)__half2float(s_vcur[base_c + 1])));
            acc2 = __dadd_rn(acc2, __dmul_rn(e, (double)__half2float(s_vcur[base_c + 2])));
            acc3 = __dadd_rn(acc3, __dmul_rn(e, (double)__half2float(s_vcur[base_c + 3])));
        }
    }
    local_sum = wsum_d(local_sum);
    if (lane == 0) s_sump[q][c] = local_sum;
    s_vp[q][c][lane][0] = acc0;
    s_vp[q][c][lane][1] = acc1;
    s_vp[q][c][lane][2] = acc2;
    s_vp[q][c][lane][3] = acc3;
    __syncthreads();

    if (c == 0) {
        double total_sum = 1e-6;
        #pragma unroll
        for (int cc2 = 0; cc2 < N_CHUNKS; ++cc2) total_sum += s_sump[q][cc2];
        double t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        #pragma unroll
        for (int cc2 = 0; cc2 < N_CHUNKS; ++cc2) {
            t0 += s_vp[q][cc2][lane][0];
            t1 += s_vp[q][cc2][lane][1];
            t2 += s_vp[q][cc2][lane][2];
            t3 += s_vp[q][cc2][lane][3];
        }
        const double inv = 1.0 / total_sum;
        const __half y0 = __double2half(t0 * inv);
        const __half y1 = __double2half(t1 * inv);
        const __half y2 = __double2half(t2 * inv);
        const __half y3 = __double2half(t3 * inv);
        __half* yptr = Y + ((size_t)b * 32 + (4 * g + q)) * 128 + base_c;
        yptr[0] = y0;
        yptr[1] = y1;
        yptr[2] = y2;
        yptr[3] = y3;
    }

    if (warp == 0) {
        const int pos = L & 63;
        const int meta = meta_base + 2 * pos;
        const int cur_page_idx = L >> 6;

        {
            float x0 = __half2float(s_kcur[base_c + 0]);
            float x1 = __half2float(s_kcur[base_c + 1]);
            float x2 = __half2float(s_kcur[base_c + 2]);
            float x3 = __half2float(s_kcur[base_c + 3]);
            float mn = fminf(fminf(x0, x1), fminf(x2, x3));
            float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mn = fminf(mn, __shfl_xor_sync(0xffffffff, mn, o));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            }
            const float rng = mx - mn;
            const __half sh = __float2half_rn(rng / 15.0f);
            const __half zh = __float2half_rn((-15.0f * mn) / rng);
            const float sf = __half2float(sh);
            const float zf = __half2float(zh);
            const float rcp = 1.0f / sf;
            int q0 = __float2int_rn(__fadd_rn(__fmul_rn(x0, rcp), zf)); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            int q1 = __float2int_rn(__fadd_rn(__fmul_rn(x1, rcp), zf)); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            int q2 = __float2int_rn(__fadd_rn(__fmul_rn(x2, rcp), zf)); q2 = q2 < 0 ? 0 : (q2 > 15 ? 15 : q2);
            int q3 = __float2int_rn(__fadd_rn(__fmul_rn(x3, rcp), zf)); q3 = q3 < 0 ? 0 : (q3 > 15 ? 15 : q3);
            const uint8_t b0 = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
            const uint8_t b1 = (uint8_t)((q2 & 15) | ((q3 & 15) << 4));
            const uint16_t wv = (uint16_t)(b0 | (b1 << 8));
            const int page = pk[cur_page_idx];
            int8_t* p = Cache + (size_t)page * 34816;
            *reinterpret_cast<uint16_t*>(p + g * 4096 + pos * 64 + 2 * lane) = wv;
            if (lane == 0) {
                *reinterpret_cast<__half*>(p + 32768 + meta) = sh;
                *reinterpret_cast<__half*>(p + 33792 + meta) = zh;
            }
        }

        {
            float x0 = __half2float(s_vcur[base_c + 0]);
            float x1 = __half2float(s_vcur[base_c + 1]);
            float x2 = __half2float(s_vcur[base_c + 2]);
            float x3 = __half2float(s_vcur[base_c + 3]);
            float mn = fminf(fminf(x0, x1), fminf(x2, x3));
            float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mn = fminf(mn, __shfl_xor_sync(0xffffffff, mn, o));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            }
            const float rng = mx - mn;
            const __half sh = __float2half_rn(rng / 15.0f);
            const __half zh = __float2half_rn((-15.0f * mn) / rng);
            const float sf = __half2float(sh);
            const float zf = __half2float(zh);
            const float rcp = 1.0f / sf;
            int q0 = __float2int_rn(__fadd_rn(__fmul_rn(x0, rcp), zf)); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            int q1 = __float2int_rn(__fadd_rn(__fmul_rn(x1, rcp), zf)); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            int q2 = __float2int_rn(__fadd_rn(__fmul_rn(x2, rcp), zf)); q2 = q2 < 0 ? 0 : (q2 > 15 ? 15 : q2);
            int q3 = __float2int_rn(__fadd_rn(__fmul_rn(x3, rcp), zf)); q3 = q3 < 0 ? 0 : (q3 > 15 ? 15 : q3);
            const uint8_t b0 = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
            const uint8_t b1 = (uint8_t)((q2 & 15) | ((q3 & 15) << 4));
            const uint16_t wv = (uint16_t)(b0 | (b1 << 8));
            const int page = pv[cur_page_idx];
            int8_t* p = Cache + (size_t)page * 34816;
            *reinterpret_cast<uint16_t*>(p + g * 4096 + pos * 64 + 2 * lane) = wv;
            if (lane == 0) {
                *reinterpret_cast<__half*>(p + 32768 + meta) = sh;
                *reinterpret_cast<__half*>(p + 33792 + meta) = zh;
            }
        }
    }
}

void run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History, torch::Tensor Cache, torch::Tensor Y)
{
    const int M = (int)QKV.size(0);
    const int P = (int)PageIds.size(2);
    dim3 grid(M, 8);
    dim3 block(NTHREADS);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    qserve_kv4_decode_v2<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(QKV.data_ptr<at::Half>()),
        PageIds.data_ptr<int>(),
        History.data_ptr<int>(),
        Cache.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M, P);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve kv4 decode v2");
}
