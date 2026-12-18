import torch
from torch.utils.cpp_extension import load_inline

_cuda = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math.h>

#define BYTES 34816
#define WIDTH 6144
#define HEADS 32
#define DIM 128
#define MAXT 200

__device__ __forceinline__ __half double_to_half_rn(double x) {
    uint64_t bits = (uint64_t)__double_as_longlong(x);
    uint16_t sign = (uint16_t)((bits >> 63) & 1ULL);
    uint64_t abs_bits = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (abs_bits == 0ULL) return __ushort_as_half((uint16_t)(sign << 15));
    uint32_t exp64 = (uint32_t)((bits >> 52) & 0x7FFULL);
    uint64_t mant64 = bits & 0xFFFFFFFFFFFFFULL;
    if (exp64 == 0x7FFU) {
        if (mant64 != 0ULL) return __ushort_as_half((uint16_t)((sign<<15)|0x7E00));
        return __ushort_as_half((uint16_t)((sign<<15)|0x7C00));
    }
    int e = (int)exp64 - 1023;
    if (e > 15) return __ushort_as_half((uint16_t)((sign<<15)|0x7C00));
    if (e < -14) {
        double ax = fabs(x);
        double scaled = ax * 16777216.0;
        long long m = (long long)rint(scaled);
        if (m <= 0) return __ushort_as_half((uint16_t)(sign<<15));
        if (m >= 1024) return __ushort_as_half((uint16_t)((sign<<15)|(1U<<10)));
        return __ushort_as_half((uint16_t)((sign<<15) | (uint16_t)m));
    }
    int half_exp = e + 15;
    uint64_t retained = mant64 >> 42;
    uint64_t dropped = mant64 & ((1ULL<<42)-1ULL);
    uint64_t half_bit = 1ULL<<41;
    if (dropped > half_bit || (dropped == half_bit && (retained & 1ULL))) {
        retained++;
        if (retained == 1024ULL) { retained = 0ULL; half_exp++; }
    }
    if (half_exp >= 31) return __ushort_as_half((uint16_t)((sign<<15)|0x7C00));
    return __ushort_as_half((uint16_t)((sign<<15)|((uint16_t)half_exp<<10)|(uint16_t)(retained&0x3FFULL)));
}

__global__ void __launch_bounds__(256) kv4_decode_kernel(
    const __half* __restrict__ QKV,
    const int32_t* __restrict__ PageIds,
    const int32_t* __restrict__ History,
    int8_t* __restrict__ Cache,
    __half* __restrict__ Y,
    int M, int P)
{
    int b = blockIdx.x >> 3;
    int g = blockIdx.x & 7;
    if (b >= M) return;

    int L = History[b];
    int T = L + 1;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ __half q_sh[4][128];
    __shared__ __half k_sh[128];
    __shared__ __half v_sh[128];
    __shared__ double ctab[64], stab[64];
    __shared__ float logits[4][MAXT];
    __shared__ float vpart[8][4][128];
    __shared__ float wred[32];
    __shared__ __half s_h[2], z_h[2];

    const __half* row = QKV + (int64_t)b * WIDTH;

    if (tid < 64) {
        int j = tid;
        float freq = exp2f(-(float)j * 0.2958057589f);
        float angle = (float)L * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        ctab[j] = (double)c;
        stab[j] = (double)s;
    }
    __syncthreads();

    {
        int h = tid >> 6;
        int j = tid & 63;
        double c = ctab[j], s = stab[j];
        const __half* qp = row + (int64_t)(g*4 + h) * DIM;
        double qa = (double)__half2float(qp[j]);
        double qb = (double)__half2float(qp[j+64]);
        double q0 = __dsub_rn(__dmul_rn(qa,c), __dmul_rn(qb,s));
        double q1 = __dadd_rn(__dmul_rn(qb,c), __dmul_rn(qa,s));
        q_sh[h][j] = double_to_half_rn(q0);
        q_sh[h][j+64] = double_to_half_rn(q1);
    }
    if (tid < 64) {
        int j = tid;
        double c = ctab[j], s = stab[j];
        const __half* kp = row + (int64_t)(32 + g) * DIM;
        double ka = (double)__half2float(kp[j]);
        double kb = (double)__half2float(kp[j+64]);
        double k0 = __dsub_rn(__dmul_rn(ka,c), __dmul_rn(kb,s));
        double k1 = __dadd_rn(__dmul_rn(kb,c), __dmul_rn(ka,s));
        k_sh[j] = double_to_half_rn(k0);
        k_sh[j+64] = double_to_half_rn(k1);
    }
    if (tid < 128) v_sh[tid] = row[(int64_t)(40 + g) * DIM + tid];
    __syncthreads();

    {
        float kmn, kmx, vmn, vmx;
        if (tid < 128) {
            float a = __half2float(k_sh[tid]);
            float c = __half2float(v_sh[tid]);
            kmn = kmx = a; vmn = vmx = c;
        } else { kmn = INFINITY; kmx = -INFINITY; vmn = INFINITY; vmx = -INFINITY; }
        #pragma unroll
        for (int o=16;o>0;o>>=1) {
            kmn = fminf(kmn, __shfl_down_sync(0xffffffff, kmn, o));
            kmx = fmaxf(kmx, __shfl_down_sync(0xffffffff, kmx, o));
            vmn = fminf(vmn, __shfl_down_sync(0xffffffff, vmn, o));
            vmx = fmaxf(vmx, __shfl_down_sync(0xffffffff, vmx, o));
        }
        if (lane == 0) {
            wred[warp*4+0] = kmn;
            wred[warp*4+1] = kmx;
            wred[warp*4+2] = vmn;
            wred[warp*4+3] = vmx;
        }
        __syncthreads();
        if (tid == 0) {
            float a0=wred[0], a1=wred[1], a2=wred[2], a3=wred[3];
            for (int w=1; w<8; ++w) {
                a0 = fminf(a0, wred[w*4+0]);
                a1 = fmaxf(a1, wred[w*4+1]);
                a2 = fminf(a2, wred[w*4+2]);
                a3 = fmaxf(a3, wred[w*4+3]);
            }
            float sk = (a1 - a0) / 15.0f;
            float zk = -15.0f * a0 / (a1 - a0);
            float sv = (a3 - a2) / 15.0f;
            float zv = -15.0f * a2 / (a3 - a2);
            s_h[0] = __float2half_rn(sk);
            z_h[0] = __float2half_rn(zk);
            s_h[1] = __float2half_rn(sv);
            z_h[1] = __float2half_rn(zv);
        }
        __syncthreads();
        if (tid < 64) {
            int slot = L & 63;
            int page_idx = L >> 6;
            int i = 64*g + slot;
            int pid_k = PageIds[(b*2+0)*P + page_idx];
            int pid_v = PageIds[(b*2+1)*P + page_idx];
            uint8_t* page_k = (uint8_t*)Cache + (int64_t)pid_k * BYTES;
            uint8_t* page_v = (uint8_t*)Cache + (int64_t)pid_v * BYTES;
            int d0 = tid*2, d1 = d0+1;

            float inv_k = 1.0f / __half2float(s_h[0]);
            float zkf = __half2float(z_h[0]);
            float x0 = __half2float(k_sh[d0]);
            float x1 = __half2float(k_sh[d1]);
            float qf0 = __fadd_rn(__fmul_rn(x0, inv_k), zkf);
            float qf1 = __fadd_rn(__fmul_rn(x1, inv_k), zkf);
            int q0 = (int)rintf(qf0); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            int q1 = (int)rintf(qf1); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            page_k[64*i + tid] = (uint8_t)(q0 | (q1<<4));
            __half* mk = (__half*)(page_k + 32768);
            mk[i] = s_h[0];
            mk[512+i] = z_h[0];

            float inv_v = 1.0f / __half2float(s_h[1]);
            float zvf = __half2float(z_h[1]);
            float y0 = __half2float(v_sh[d0]);
            float y1 = __half2float(v_sh[d1]);
            float qf2 = __fadd_rn(__fmul_rn(y0, inv_v), zvf);
            float qf3 = __fadd_rn(__fmul_rn(y1, inv_v), zvf);
            int q2 = (int)rintf(qf2); q2 = q2 < 0 ? 0 : (q2 > 15 ? 15 : q2);
            int q3 = (int)rintf(qf3); q3 = q3 < 0 ? 0 : (q3 > 15 ? 15 : q3);
            page_v[64*i + tid] = (uint8_t)(q2 | (q3<<4));
            __half* mv = (__half*)(page_v + 32768);
            mv[i] = s_h[1];
            mv[512+i] = z_h[1];
        }
    }

    float qreg[4][4];
    {
        int d = lane*4;
        #pragma unroll
        for (int h=0;h<4;h++) {
            qreg[h][0] = __half2float(q_sh[h][d+0]);
            qreg[h][1] = __half2float(q_sh[h][d+1]);
            qreg[h][2] = __half2float(q_sh[h][d+2]);
            qreg[h][3] = __half2float(q_sh[h][d+3]);
        }
    }

    for (int p = warp; p < T; p += 8) {
        float s0=0.f, s1=0.f, s2=0.f, s3=0.f;
        int dd = lane*4;
        if (p == L) {
            #pragma unroll
            for (int k=0;k<4;k++) {
                float kv = __half2float(k_sh[dd+k]);
                s0 = __fmaf_rn(qreg[0][k], kv, s0);
                s1 = __fmaf_rn(qreg[1][k], kv, s1);
                s2 = __fmaf_rn(qreg[2][k], kv, s2);
                s3 = __fmaf_rn(qreg[3][k], kv, s3);
            }
        } else {
            int page_idx = p >> 6;
            int slot = p & 63;
            int pid = PageIds[(b*2+0)*P + page_idx];
            const uint8_t* page = (const uint8_t*)Cache + (int64_t)pid * BYTES;
            int i = 64*g + slot;
            int off = 64*i;
            float s_f, bias_f;
            if (lane == 0) {
                const __half* meta = (const __half*)(page + 32768);
                float sc = __half2float(meta[i]);
                float z = __half2float(meta[512+i]);
                s_f = sc;
                bias_f = __half2float(__float2half_rn(-sc*z));
            }
            s_f = __shfl_sync(0xffffffff, s_f, 0);
            bias_f = __shfl_sync(0xffffffff, bias_f, 0);
            uint8_t b0 = page[off + lane*2];
            uint8_t b1 = page[off + lane*2 + 1];
            int c0 = b0 & 15, c1 = (b0>>4)&15, c2 = b1 & 15, c3 = (b1>>4)&15;
            float v0 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c0,s_f), bias_f)));
            float v1 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c1,s_f), bias_f)));
            float v2 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c2,s_f), bias_f)));
            float v3 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c3,s_f), bias_f)));
            s0 = qreg[0][0]*v0 + qreg[0][1]*v1 + qreg[0][2]*v2 + qreg[0][3]*v3;
            s1 = qreg[1][0]*v0 + qreg[1][1]*v1 + qreg[1][2]*v2 + qreg[1][3]*v3;
            s2 = qreg[2][0]*v0 + qreg[2][1]*v1 + qreg[2][2]*v2 + qreg[2][3]*v3;
            s3 = qreg[3][0]*v0 + qreg[3][1]*v1 + qreg[3][2]*v2 + qreg[3][3]*v3;
        }
        #pragma unroll
        for (int o=16;o>0;o>>=1) {
            s0 += __shfl_down_sync(0xffffffff, s0, o);
            s1 += __shfl_down_sync(0xffffffff, s1, o);
            s2 += __shfl_down_sync(0xffffffff, s2, o);
            s3 += __shfl_down_sync(0xffffffff, s3, o);
        }
        if (lane == 0) {
            const float inv = 0.08838834764831845f;
            logits[0][p] = s0*inv;
            logits[1][p] = s1*inv;
            logits[2][p] = s2*inv;
            logits[3][p] = s3*inv;
        }
    }
    __syncthreads();

    if (warp < 4) {
        int h = warp;
        float mx = -INFINITY;
        for (int p=lane; p<T; p+=32) mx = fmaxf(mx, logits[h][p]);
        #pragma unroll
        for (int o=16;o>0;o>>=1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        float sm = 0.f;
        for (int p=lane; p<T; p+=32) {
            float e = expf(logits[h][p] - mx);
            logits[h][p] = e;
            sm += e;
        }
        #pragma unroll
        for (int o=16;o>0;o>>=1) sm += __shfl_xor_sync(0xffffffff, sm, o);
        float inv = 1.0f / (sm + 1e-6f);
        for (int p=lane; p<T; p+=32) logits[h][p] *= inv;
    }
    __syncthreads();

    {
        float a0[4], a1[4], a2[4], a3[4];
        #pragma unroll
        for (int h=0;h<4;h++) { a0[h]=0.f; a1[h]=0.f; a2[h]=0.f; a3[h]=0.f; }
        int d0 = lane*4;
        for (int p=warp; p<T; p+=8) {
            float v0,v1,v2,v3;
            if (p == L) {
                v0 = __half2float(v_sh[d0+0]);
                v1 = __half2float(v_sh[d0+1]);
                v2 = __half2float(v_sh[d0+2]);
                v3 = __half2float(v_sh[d0+3]);
            } else {
                int page_idx = p >> 6;
                int slot = p & 63;
                int pid = PageIds[(b*2+1)*P + page_idx];
                const uint8_t* page = (const uint8_t*)Cache + (int64_t)pid * BYTES;
                int i = 64*g + slot;
                int off = 64*i;
                float s_f, bias_f;
                if (lane == 0) {
                    const __half* meta = (const __half*)(page + 32768);
                    float sc = __half2float(meta[i]);
                    float z = __half2float(meta[512+i]);
                    s_f = sc;
                    bias_f = __half2float(__float2half_rn(-sc*z));
                }
                s_f = __shfl_sync(0xffffffff, s_f, 0);
                bias_f = __shfl_sync(0xffffffff, bias_f, 0);
                uint8_t b0 = page[off + lane*2];
                uint8_t b1 = page[off + lane*2 + 1];
                int c0 = b0 & 15, c1 = (b0>>4)&15, c2 = b1 & 15, c3 = (b1>>4)&15;
                v0 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c0,s_f), bias_f)));
                v1 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c1,s_f), bias_f)));
                v2 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c2,s_f), bias_f)));
                v3 = __half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c3,s_f), bias_f)));
            }
            #pragma unroll
            for (int h=0;h<4;h++) {
                float w = logits[h][p];
                a0[h] = __fmaf_rn(w, v0, a0[h]);
                a1[h] = __fmaf_rn(w, v1, a1[h]);
                a2[h] = __fmaf_rn(w, v2, a2[h]);
                a3[h] = __fmaf_rn(w, v3, a3[h]);
            }
        }
        #pragma unroll
        for (int h=0;h<4;h++) {
            vpart[warp][h][d0+0] = a0[h];
            vpart[warp][h][d0+1] = a1[h];
            vpart[warp][h][d0+2] = a2[h];
            vpart[warp][h][d0+3] = a3[h];
        }
    }
    __syncthreads();

    for (int i = tid; i < 512; i += 256) {
        int h = i >> 7;
        int d = i & 127;
        float sm = 0.f;
        #pragma unroll
        for (int w=0; w<8; ++w) sm += vpart[w][h][d];
        Y[(int64_t)(b*32 + g*4 + h) * DIM + d] = __float2half_rn(sm);
    }
}

torch::Tensor run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History,
                  torch::Tensor Cache, torch::Tensor Y) {
    int M = (int)QKV.size(0);
    int P = (int)PageIds.size(2);
    dim3 grid((unsigned)(M * 8));
    dim3 block(256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    kv4_decode_kernel<<<grid, block, 0, stream>>>(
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

_cpp = r'''
#include <torch/extension.h>
torch::Tensor run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History,
                  torch::Tensor Cache, torch::Tensor Y);
'''

_mod = None

def _get():
    global _mod
    if _mod is None:
        _mod = load_inline(
            name="qserve_kv4_decode_v2",
            cpp_sources=_cpp,
            cuda_sources=_cuda,
            functions=["run"],
            extra_cuda_cflags=["-O3", "--use_fast_math=false"],
            verbose=False,
        )
    return _mod

def run(QKV, PageIds, History, Cache, Y):
    return _get().run(QKV, PageIds, History, Cache, Y)
