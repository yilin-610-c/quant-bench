import torch
from torch.utils.cpp_extension import load_inline

_cuda_src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cmath>

#define BYTES 34816
#define WIDTH 6144
#define DIM 128
#define MAXT 192
#define NWARP 16
#define NTHREAD 512

__device__ __forceinline__ __half d2h(double x) {
    unsigned long long bits = __double_as_longlong(x);
    unsigned short sign = (unsigned short)((bits >> 63) & 1ULL);
    unsigned long long absb = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (absb == 0ULL) return __ushort_as_half((unsigned short)(sign << 15));
    unsigned int exp64 = (unsigned int)((absb >> 52) & 0x7FFULL);
    unsigned long long mant = absb & 0xFFFFFFFFFFFFFULL;
    if (exp64 == 0x7FFU) {
        if (mant != 0ULL) return __ushort_as_half((unsigned short)((sign << 15) | 0x7E00));
        return __ushort_as_half((unsigned short)((sign << 15) | 0x7C00));
    }
    int e = (int)exp64 - 1023;
    if (e > 15) return __ushort_as_half((unsigned short)((sign << 15) | 0x7C00));
    if (e < -14) {
        double ax = fabs(x);
        double scaled = ax * 16777216.0;
        long long m = (long long)rint(scaled);
        if (m <= 0) return __ushort_as_half((unsigned short)(sign << 15));
        if (m >= 1024) return __ushort_as_half((unsigned short)((sign << 15) | (1U << 10)));
        return __ushort_as_half((unsigned short)((sign << 15) | (unsigned short)m));
    }
    int he = e + 15;
    unsigned long long kept = mant >> 42;
    unsigned long long drop = mant & ((1ULL << 42) - 1ULL);
    unsigned long long halfb = 1ULL << 41;
    if (drop > halfb || (drop == halfb && (kept & 1ULL))) {
        kept++;
        if (kept == 1024ULL) { kept = 0ULL; he++; }
    }
    if (he >= 31) return __ushort_as_half((unsigned short)((sign << 15) | 0x7C00));
    return __ushort_as_half((unsigned short)((sign << 15) | ((unsigned short)he << 10) | (unsigned short)(kept & 0x3FFULL)));
}

__global__ void __launch_bounds__(NTHREAD) kv4_kernel(
    const __half* __restrict__ QKV,
    const int32_t* __restrict__ PageIds,
    const int32_t* __restrict__ History,
    int8_t* __restrict__ Cache,
    __half* __restrict__ Y,
    int M, int P)
{
    const int b = blockIdx.x >> 3;
    const int g = blockIdx.x & 7;
    const int L = History[b];
    const int T = L + 1;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ __half q4[4][DIM];
    __shared__ __half kcur[DIM];
    __shared__ __half vcur[DIM];
    __shared__ __align__(16) uint4 kcode4[MAXT*4];
    __shared__ __align__(16) uint4 vcode4[MAXT*4];
    __shared__ float ksf[MAXT], kbf[MAXT], vsf[MAXT], vbf[MAXT];
    __shared__ float logits[4][MAXT];
    __shared__ double ctab[64], stab[64];
    __shared__ __half s_h[2], z_h[2];
    __shared__ float wred[4*4];

    const __half* qbase = QKV + (size_t)b * WIDTH;
    const __half* kbase = qbase + 4096;
    const __half* vbase = qbase + 5120;

    // === Phase 1: parallel loads (page codes, Q/K raw, V, ctab) ===
    for (int kv = 0; kv < 2; ++kv) {
        uint4* cdst4 = (kv == 0) ? kcode4 : vcode4;
        float* sdst = (kv == 0) ? ksf : vsf;
        float* bdst = (kv == 0) ? kbf : vbf;
        int pbase = 0;
        for (int pi = 0; pi < P; ++pi) {
            if (pbase >= L) break;
            int cnt = L - pbase; if (cnt > 64) cnt = 64;
            int pid = PageIds[(b*2+kv)*P + pi];
            const uint8_t* page = (const uint8_t*)Cache + (size_t)pid * BYTES;
            const uint4* src4 = (const uint4*)(page + 64*64*g);
            uint4* dst4 = cdst4 + pbase * 4;
            int nvec = cnt * 4;
            for (int idx = tid; idx < nvec; idx += NTHREAD) {
                dst4[idx] = __ldg(&src4[idx]);
            }
            const __half* smeta = (const __half*)(page + 32768);
            const __half* zmeta = (const __half*)(page + 33792);
            const uint4* s4 = (const uint4*)(smeta + 64*g);
            const uint4* z4 = (const uint4*)(zmeta + 64*g);
            int nmv = cnt / 8;
            for (int idx = tid; idx < nmv; idx += NTHREAD) {
                uint4 sv = __ldg(&s4[idx]);
                uint4 zv = __ldg(&z4[idx]);
                const __half* sh = (const __half*)&sv;
                const __half* zh = (const __half*)&zv;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sf = __half2float(sh[j]);
                    float zf = __half2float(zh[j]);
                    int pos = pbase + idx * 8 + j;
                    sdst[pos] = sf;
                    bdst[pos] = __half2float(__float2half_rn(-sf * zf));
                }
            }
            int rem_start = nmv * 8;
            int rem = cnt - rem_start;
            if (tid < rem) {
                int j = rem_start + tid;
                int i = 64*g + j;
                float sf = __half2float(smeta[i]);
                float zf = __half2float(zmeta[i]);
                sdst[pbase + j] = sf;
                bdst[pbase + j] = __half2float(__float2half_rn(-sf * zf));
            }
            pbase += 64;
        }
    }

    float qrj = 0.f, qrj64 = 0.f, krj = 0.f, krj64 = 0.f;
    int qh_local = 0, qj_local = 0;
    const bool do_q = (tid < 256);
    const bool do_k = (tid < 64);
    if (do_q) {
        int h = tid >> 6;
        int j = tid & 63;
        const __half* qh = qbase + (size_t)(g*4 + h) * DIM;
        qrj = __half2float(qh[j]);
        qrj64 = __half2float(qh[j+64]);
        qh_local = h;
        qj_local = j;
    }
    if (do_k) {
        int j = tid;
        const __half* kh = kbase + (size_t)g * DIM;
        krj = __half2float(kh[j]);
        krj64 = __half2float(kh[j+64]);
    }
    if (tid < DIM) vcur[tid] = vbase[(size_t)g * DIM + tid];
    if (tid < 64) {
        int j = tid;
        double pw = -(double)j / 64.0;
        double freq = pow(500000.0, pw);
        double ang = (double)L * freq;
        double c, s;
        sincos(ang, &s, &c);
        ctab[j] = c;
        stab[j] = s;
    }
    __syncthreads();

    // === Phase 2: rotate Q, K ===
    if (do_q) {
        int j = qj_local;
        double c = ctab[j], s = stab[j];
        double a = (double)qrj, bb = (double)qrj64;
        q4[qh_local][j] = d2h(a*c - bb*s);
        q4[qh_local][j+64] = d2h(bb*c + a*s);
    }
    if (do_k) {
        int j = tid;
        double c = ctab[j], s = stab[j];
        double a = (double)krj, bb = (double)krj64;
        kcur[j] = d2h(a*c - bb*s);
        kcur[j+64] = d2h(bb*c + a*s);
    }
    __syncthreads();

    // === Phase 3: min/max and cache write ===
    if (warp < 4) {
        int i = tid;
        float kx = __half2float(kcur[i]);
        float vx = __half2float(vcur[i]);
        float kmn = kx, kmx = kx, vmn = vx, vmx = vx;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kmn = fminf(kmn, __shfl_down_sync(0xffffffffu, kmn, o));
            kmx = fmaxf(kmx, __shfl_down_sync(0xffffffffu, kmx, o));
            vmn = fminf(vmn, __shfl_down_sync(0xffffffffu, vmn, o));
            vmx = fmaxf(vmx, __shfl_down_sync(0xffffffffu, vmx, o));
        }
        if (lane == 0) {
            wred[warp*4+0] = kmn; wred[warp*4+1] = kmx;
            wred[warp*4+2] = vmn; wred[warp*4+3] = vmx;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float a0 = fminf(fminf(wred[0], wred[4]), fminf(wred[8], wred[12]));
        float a1 = fmaxf(fmaxf(wred[1], wred[5]), fmaxf(wred[9], wred[13]));
        float a2 = fminf(fminf(wred[2], wred[6]), fminf(wred[10], wred[14]));
        float a3 = fmaxf(fmaxf(wred[3], wred[7]), fmaxf(wred[11], wred[15]));
        float sk = (a1 - a0) / 15.0f;
        float zk = -15.0f * a0 / (a1 - a0);
        float sv = (a3 - a2) / 15.0f;
        float zv = -15.0f * a2 / (a3 - a2);
        s_h[0] = __float2half_rn(sk); z_h[0] = __float2half_rn(zk);
        s_h[1] = __float2half_rn(sv); z_h[1] = __float2half_rn(zv);
    }
    __syncthreads();

    if (tid < 64) {
        int slot = L & 63;
        int pi = L >> 6;
        int i = 64*g + slot;
        int pid_k = PageIds[(b*2+0)*P + pi];
        int pid_v = PageIds[(b*2+1)*P + pi];
        uint8_t* pk = (uint8_t*)Cache + (size_t)pid_k * BYTES;
        uint8_t* pv = (uint8_t*)Cache + (size_t)pid_v * BYTES;

        float invk = 1.0f / __half2float(s_h[0]);
        float zkf = __half2float(z_h[0]);
        float x0 = __half2float(kcur[2*tid]);
        float x1 = __half2float(kcur[2*tid+1]);
        int q0 = (int)rintf(__fadd_rn(__fmul_rn(x0, invk), zkf)); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        int q1 = (int)rintf(__fadd_rn(__fmul_rn(x1, invk), zkf)); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        pk[64*i + tid] = (uint8_t)(q0 | (q1 << 4));
        __half* mk = (__half*)(pk + 32768);
        mk[i] = s_h[0];
        mk[512 + i] = z_h[0];

        float invv = 1.0f / __half2float(s_h[1]);
        float zvf = __half2float(z_h[1]);
        float y0 = __half2float(vcur[2*tid]);
        float y1 = __half2float(vcur[2*tid+1]);
        int q2 = (int)rintf(__fadd_rn(__fmul_rn(y0, invv), zvf)); q2 = q2 < 0 ? 0 : (q2 > 15 ? 15 : q2);
        int q3 = (int)rintf(__fadd_rn(__fmul_rn(y1, invv), zvf)); q3 = q3 < 0 ? 0 : (q3 > 15 ? 15 : q3);
        pv[64*i + tid] = (uint8_t)(q2 | (q3 << 4));
        __half* mv = (__half*)(pv + 32768);
        mv[i] = s_h[1];
        mv[512 + i] = z_h[1];
    }

    // === Phase 4: QK logits in FP32 ===
    float qf[4][4];
    {
        int d0 = lane * 4;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            qf[h][0] = __half2float(q4[h][d0+0]);
            qf[h][1] = __half2float(q4[h][d0+1]);
            qf[h][2] = __half2float(q4[h][d0+2]);
            qf[h][3] = __half2float(q4[h][d0+3]);
        }
    }
    const uint8_t* kcode = (const uint8_t*)kcode4;
    const float invsqrt = 0.08838834764831845f;
    for (int p = warp; p < T; p += NWARP) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        if (p == L) {
            int d0 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float kv = __half2float(kcur[d0+k]);
                s0 = __fmaf_rn(qf[0][k], kv, s0);
                s1 = __fmaf_rn(qf[1][k], kv, s1);
                s2 = __fmaf_rn(qf[2][k], kv, s2);
                s3 = __fmaf_rn(qf[3][k], kv, s3);
            }
        } else {
            int b0 = kcode[p*64 + lane*2];
            int b1 = kcode[p*64 + lane*2 + 1];
            float scf = ksf[p], bf = kbf[p];
            float v0 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)(b0 & 15), scf), bf)));
            float v1 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b0>>4)&15), scf), bf)));
            float v2 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)(b1 & 15), scf), bf)));
            float v3 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)((b1>>4)&15), scf), bf)));
            s0 = qf[0][0]*v0 + qf[0][1]*v1 + qf[0][2]*v2 + qf[0][3]*v3;
            s1 = qf[1][0]*v0 + qf[1][1]*v1 + qf[1][2]*v2 + qf[1][3]*v3;
            s2 = qf[2][0]*v0 + qf[2][1]*v1 + qf[2][2]*v2 + qf[2][3]*v3;
            s3 = qf[3][0]*v0 + qf[3][1]*v1 + qf[3][2]*v2 + qf[3][3]*v3;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, o);
            s1 += __shfl_down_sync(0xffffffffu, s1, o);
            s2 += __shfl_down_sync(0xffffffffu, s2, o);
            s3 += __shfl_down_sync(0xffffffffu, s3, o);
        }
        if (lane == 0) {
            logits[0][p] = s0 * invsqrt;
            logits[1][p] = s1 * invsqrt;
            logits[2][p] = s2 * invsqrt;
            logits[3][p] = s3 * invsqrt;
        }
    }
    __syncthreads();

    // === Phase 5: softmax ===
    if (warp < 4) {
        int h = warp;
        float mx = -INFINITY;
        for (int p = lane; p < T; p += 32) mx = fmaxf(mx, logits[h][p]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sm = 0.f;
        for (int p = lane; p < T; p += 32) {
            float e = __expf(logits[h][p] - mx);
            logits[h][p] = e;
            sm += e;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        float inv = 1.0f / (sm + 1e-6f);
        for (int p = lane; p < T; p += 32) logits[h][p] *= inv;
    }
    __syncthreads();

    // === Phase 6: V accumulation + output ===
    const uint8_t* vcode = (const uint8_t*)vcode4;
    for (int idx = tid; idx < 4*DIM; idx += NTHREAD) {
        int h = idx >> 7;
        int d = idx & 127;
        int bi = d >> 1;
        int shf = (d & 1) ? 4 : 0;
        float acc = 0.f;
        for (int p = 0; p < T; ++p) {
            float val;
            if (p == L) val = __half2float(vcur[d]);
            else {
                int code = (vcode[p*64 + bi] >> shf) & 15;
                val = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)code, vsf[p]), vbf[p])));
            }
            acc = __fmaf_rn(logits[h][p], val, acc);
        }
        Y[(size_t)(b*32 + g*4 + h) * DIM + d] = __float2half_rn(acc);
    }
}

torch::Tensor run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History,
                  torch::Tensor Cache, torch::Tensor Y) {
    int M = (int)QKV.size(0);
    int P = (int)PageIds.size(2);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    kv4_kernel<<<M*8, NTHREAD, 0, stream>>>(
        reinterpret_cast<const __half*>(QKV.data_ptr<at::Half>()),
        PageIds.data_ptr<int32_t>(),
        History.data_ptr<int32_t>(),
        reinterpret_cast<int8_t*>(Cache.data_ptr<int8_t>()),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M, P);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}
'''

_cpp_src = r'''
#include <torch/extension.h>
torch::Tensor run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History,
                  torch::Tensor Cache, torch::Tensor Y);
'''

_mod = None

def _get():
    global _mod
    if _mod is None:
        _mod = load_inline(
            name="qserve_kv4_decode_v4",
            cpp_sources=_cpp_src,
            cuda_sources=_cuda_src,
            functions=["run"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _mod

def run(QKV, PageIds, History, Cache, Y):
    return _get().run(QKV, PageIds, History, Cache, Y)
