#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>

#define NTHREADS 1024
#define NCH 8
#define MAXTOK 192

__global__ __launch_bounds__(NTHREADS, 1)
void qserve_kv4_decode_v4(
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
    const int q = warp >> 3;
    const int c = warp & 7;

    __shared__ double s_cos[64];
    __shared__ double s_sin[64];
    __shared__ __half s_qrot[4][128];
    __shared__ __half s_kcur[128];
    __shared__ __half s_vcur[128];
    __shared__ float s_scores[4][MAXTOK];
    __shared__ float s_maxp[4][NCH];
    __shared__ float s_sump[4][NCH];
    __shared__ float s_vp[4][NCH][32][4];

    const __half* row = QKV + (size_t)b * 6144;

    if (tid < 64) {
        const int j = tid;
        const double th = (double)L * pow(500000.0, -(double)j * (1.0/64.0));
        s_cos[j] = cos(th);
        s_sin[j] = sin(th);
    }
    __syncthreads();

    if (tid < 512) {
        const int qh = tid >> 7;
        const int cc = tid & 127;
        const __half* qp = row + (qh + 4*g) * 128;
        const double co = s_cos[cc & 63];
        const double si = s_sin[cc & 63];
        double val;
        if (cc < 64) {
            const double a = (double)__half2float(qp[cc]);
            const double bv = (double)__half2float(qp[cc+64]);
            val = __dsub_rn(__dmul_rn(a, co), __dmul_rn(bv, si));
        } else {
            const double a = (double)__half2float(qp[cc-64]);
            const double bv = (double)__half2float(qp[cc]);
            val = __dadd_rn(__dmul_rn(bv, co), __dmul_rn(a, si));
        }
        s_qrot[qh][cc] = __double2half(val);
    }
    if (tid < 128) {
        const int cc = tid;
        const __half* kp = row + 4096 + g*128;
        const __half* vp = row + 5120 + g*128;
        const double co = s_cos[cc & 63];
        const double si = s_sin[cc & 63];
        double val;
        if (cc < 64) {
            const double a = (double)__half2float(kp[cc]);
            const double bv = (double)__half2float(kp[cc+64]);
            val = __dsub_rn(__dmul_rn(a, co), __dmul_rn(bv, si));
        } else {
            const double a = (double)__half2float(kp[cc-64]);
            const double bv = (double)__half2float(kp[cc]);
            val = __dadd_rn(__dmul_rn(bv, co), __dmul_rn(a, si));
        }
        s_kcur[cc] = __double2half(val);
        s_vcur[cc] = vp[cc];
    }
    __syncthreads();

    const int* pk = PageIds + (b*2) * P;
    const int* pv = PageIds + (b*2+1) * P;
    const int start = (c * NTOK) / NCH;
    const int end = ((c+1) * NTOK) / NCH;
    const int base_c = lane * 4;
    const int mbase = 128 * g;

    const float qd0 = __half2float(s_qrot[q][base_c+0]);
    const float qd1 = __half2float(s_qrot[q][base_c+1]);
    const float qd2 = __half2float(s_qrot[q][base_c+2]);
    const float qd3 = __half2float(s_qrot[q][base_c+3]);

    float lmax = -INFINITY;
    for (int t = start; t < end; ++t) {
        float sum;
        if (t < L) {
            const int pg = pk[t >> 6];
            const int pos = t & 63;
            const int8_t* p = Cache + (size_t)pg * 34816;
            const int8_t* sl = p + g*4096 + pos*64;
            const uint16_t b16 = *reinterpret_cast<const uint16_t*>(sl + 2*lane);
            const int mt = mbase + 2*pos;
            const __half sv = *reinterpret_cast<const __half*>(p + 32768 + mt);
            const __half zv = *reinterpret_cast<const __half*>(p + 33792 + mt);
            const __half ofh = __hmul(__hneg(sv), zv);
            const float sf = __half2float(sv);
            const float of = __half2float(ofh);
            const float k0 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)(b16 & 0xF), sf), of)));
            const float k1 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b16>>4) & 0xF), sf), of)));
            const float k2 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b16>>8) & 0xF), sf), of)));
            const float k3 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b16>>12) & 0xF), sf), of)));
            sum = qd0*k0 + qd1*k1 + qd2*k2 + qd3*k3;
        } else {
            const float k0 = __half2float(s_kcur[base_c+0]);
            const float k1 = __half2float(s_kcur[base_c+1]);
            const float k2 = __half2float(s_kcur[base_c+2]);
            const float k3 = __half2float(s_kcur[base_c+3]);
            sum = qd0*k0 + qd1*k1 + qd2*k2 + qd3*k3;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float sc = sum * 0.08838834764831845f;
        if (lane == 0) s_scores[q][t] = sc;
        lmax = fmaxf(lmax, sc);
    }
    if (lane == 0) s_maxp[q][c] = lmax;
    __syncthreads();

    float gmax = s_maxp[q][0];
    #pragma unroll
    for (int cc2 = 1; cc2 < NCH; ++cc2) gmax = fmaxf(gmax, s_maxp[q][cc2]);

    float lsum = 0.f;
    for (int t = start; t < end; ++t) {
        const float e = __expf(s_scores[q][t] - gmax);
        if (lane == 0) s_scores[q][t] = e;
        lsum += e;
    }
    if (lane == 0) s_sump[q][c] = lsum;
    __syncthreads();

    float tsum = 1e-6f;
    #pragma unroll
    for (int cc2 = 0; cc2 < NCH; ++cc2) tsum += s_sump[q][cc2];
    const float inv = 1.0f / tsum;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int t = start; t < end; ++t) {
        const float w = s_scores[q][t] * inv;
        if (t < L) {
            const int pg = pv[t >> 6];
            const int pos = t & 63;
            const int8_t* p = Cache + (size_t)pg * 34816;
            const int8_t* sl = p + g*4096 + pos*64;
            const uint16_t b16 = *reinterpret_cast<const uint16_t*>(sl + 2*lane);
            const int mt = mbase + 2*pos;
            const __half sv = *reinterpret_cast<const __half*>(p + 32768 + mt);
            const __half zv = *reinterpret_cast<const __half*>(p + 33792 + mt);
            const __half ofh = __hmul(__hneg(sv), zv);
            const float sf = __half2float(sv);
            const float of = __half2float(ofh);
            const float v0 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)(b16 & 0xF), sf), of)));
            const float v1 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b16>>4) & 0xF), sf), of)));
            const float v2 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b16>>8) & 0xF), sf), of)));
            const float v3 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b16>>12) & 0xF), sf), of)));
            a0 += w*v0; a1 += w*v1; a2 += w*v2; a3 += w*v3;
        } else {
            a0 += w * __half2float(s_vcur[base_c+0]);
            a1 += w * __half2float(s_vcur[base_c+1]);
            a2 += w * __half2float(s_vcur[base_c+2]);
            a3 += w * __half2float(s_vcur[base_c+3]);
        }
    }
    s_vp[q][c][lane][0] = a0;
    s_vp[q][c][lane][1] = a1;
    s_vp[q][c][lane][2] = a2;
    s_vp[q][c][lane][3] = a3;
    __syncthreads();

    if (c == 0) {
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
        #pragma unroll
        for (int cc2 = 0; cc2 < NCH; ++cc2) {
            t0 += s_vp[q][cc2][lane][0];
            t1 += s_vp[q][cc2][lane][1];
            t2 += s_vp[q][cc2][lane][2];
            t3 += s_vp[q][cc2][lane][3];
        }
        __half* yp = Y + ((size_t)b * 32 + (4*g + q)) * 128 + base_c;
        yp[0] = __float2half_rn(t0);
        yp[1] = __float2half_rn(t1);
        yp[2] = __float2half_rn(t2);
        yp[3] = __float2half_rn(t3);
    }

    if (warp == 0) {
        const int pos = L & 63;
        const int mt = mbase + 2*pos;
        const int cur = L >> 6;

        {
            const float xk0 = __half2float(s_kcur[base_c+0]);
            const float xk1 = __half2float(s_kcur[base_c+1]);
            const float xk2 = __half2float(s_kcur[base_c+2]);
            const float xk3 = __half2float(s_kcur[base_c+3]);
            float mn = fminf(fminf(xk0, xk1), fminf(xk2, xk3));
            float mx = fmaxf(fmaxf(xk0, xk1), fmaxf(xk2, xk3));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float rng = mx - mn;
            const __half sh = __float2half_rn(rng / 15.0f);
            const __half zh = __float2half_rn((-15.0f * mn) / rng);
            const float sf = __half2float(sh);
            const float zf = __half2float(zh);
            const float rcp = 1.0f / sf;
            int q0 = __float2int_rn(__fadd_rn(__fmul_rn(xk0, rcp), zf)); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            int q1 = __float2int_rn(__fadd_rn(__fmul_rn(xk1, rcp), zf)); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            int q2 = __float2int_rn(__fadd_rn(__fmul_rn(xk2, rcp), zf)); q2 = q2 < 0 ? 0 : (q2 > 15 ? 15 : q2);
            int q3 = __float2int_rn(__fadd_rn(__fmul_rn(xk3, rcp), zf)); q3 = q3 < 0 ? 0 : (q3 > 15 ? 15 : q3);
            const uint8_t b0 = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
            const uint8_t b1 = (uint8_t)((q2 & 15) | ((q3 & 15) << 4));
            const int pg = pk[cur];
            int8_t* p = Cache + (size_t)pg * 34816;
            *reinterpret_cast<uint16_t*>(p + g*4096 + pos*64 + 2*lane) = (uint16_t)(b0 | (b1 << 8));
            if (lane == 0) {
                *reinterpret_cast<__half*>(p + 32768 + mt) = sh;
                *reinterpret_cast<__half*>(p + 33792 + mt) = zh;
            }
        }

        {
            const float xv0 = __half2float(s_vcur[base_c+0]);
            const float xv1 = __half2float(s_vcur[base_c+1]);
            const float xv2 = __half2float(s_vcur[base_c+2]);
            const float xv3 = __half2float(s_vcur[base_c+3]);
            float mn = fminf(fminf(xv0, xv1), fminf(xv2, xv3));
            float mx = fmaxf(fmaxf(xv0, xv1), fmaxf(xv2, xv3));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float rng = mx - mn;
            const __half sh = __float2half_rn(rng / 15.0f);
            const __half zh = __float2half_rn((-15.0f * mn) / rng);
            const float sf = __half2float(sh);
            const float zf = __half2float(zh);
            const float rcp = 1.0f / sf;
            int q0 = __float2int_rn(__fadd_rn(__fmul_rn(xv0, rcp), zf)); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            int q1 = __float2int_rn(__fadd_rn(__fmul_rn(xv1, rcp), zf)); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            int q2 = __float2int_rn(__fadd_rn(__fmul_rn(xv2, rcp), zf)); q2 = q2 < 0 ? 0 : (q2 > 15 ? 15 : q2);
            int q3 = __float2int_rn(__fadd_rn(__fmul_rn(xv3, rcp), zf)); q3 = q3 < 0 ? 0 : (q3 > 15 ? 15 : q3);
            const uint8_t b0 = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
            const uint8_t b1 = (uint8_t)((q2 & 15) | ((q3 & 15) << 4));
            const int pg = pv[cur];
            int8_t* p = Cache + (size_t)pg * 34816;
            *reinterpret_cast<uint16_t*>(p + g*4096 + pos*64 + 2*lane) = (uint16_t)(b0 | (b1 << 8));
            if (lane == 0) {
                *reinterpret_cast<__half*>(p + 32768 + mt) = sh;
                *reinterpret_cast<__half*>(p + 33792 + mt) = zh;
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
    qserve_kv4_decode_v4<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(QKV.data_ptr<at::Half>()),
        PageIds.data_ptr<int>(),
        History.data_ptr<int>(),
        Cache.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M, P);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve kv4 decode v4");
}
