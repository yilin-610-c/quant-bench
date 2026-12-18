import torch
from torch.utils.cpp_extension import load_inline

cuda_source = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

#define BYTES 34816
#define WIDTH 6144
#define HEADS 32
#define DIM 128

__device__ __half double_to_half_rn(double x) {
    uint64_t bits = (uint64_t)__double_as_longlong(x);
    uint16_t sign = (uint16_t)((bits >> 63) & 1ULL);
    uint64_t abs_bits = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (abs_bits == 0ULL) {
        return __ushort_as_half((uint16_t)(sign << 15));
    }
    uint32_t exp64 = (uint32_t)((bits >> 52) & 0x7FFULL);
    uint64_t mant64 = bits & 0xFFFFFFFFFFFFFULL;
    if (exp64 == 0x7FFU) {
        if (mant64 != 0ULL) {
            return __ushort_as_half((uint16_t)((sign << 15) | 0x7E00));
        } else {
            return __ushort_as_half((uint16_t)((sign << 15) | 0x7C00));
        }
    }
    int e = (int)exp64 - 1023;
    if (e > 15) {
        return __ushort_as_half((uint16_t)((sign << 15) | 0x7C00));
    }
    if (e < -14) {
        double ax = fabs(x);
        double scaled = ax * 16777216.0; // 2^24
        long long m = (long long)rint(scaled);
        if (m <= 0) {
            return __ushort_as_half((uint16_t)(sign << 15));
        }
        if (m >= 1024) {
            return __ushort_as_half((uint16_t)((sign << 15) | (1U << 10)));
        }
        return __ushort_as_half((uint16_t)((sign << 15) | (uint16_t)m));
    }
    int half_exp = e + 15;
    uint64_t retained = mant64 >> 42;
    uint64_t dropped = mant64 & ((1ULL << 42) - 1ULL);
    uint64_t half_bit = 1ULL << 41;
    if (dropped > half_bit || (dropped == half_bit && (retained & 1ULL))) {
        retained++;
        if (retained == 1024ULL) {
            retained = 0ULL;
            half_exp++;
        }
    }
    if (half_exp >= 31) {
        return __ushort_as_half((uint16_t)((sign << 15) | 0x7C00));
    }
    uint16_t h = (uint16_t)((sign << 15) | ((uint16_t)half_exp << 10) | (uint16_t)(retained & 0x3FFULL));
    return __ushort_as_half(h);
}

__global__ void qserve_kv4_decode_kernel(
    const __half* __restrict__ QKV,
    const int32_t* __restrict__ PageIds,
    const int32_t* __restrict__ History,
    int8_t* __restrict__ Cache,
    __half* __restrict__ Y,
    int M, int P)
{
    int b = blockIdx.x >> 5;
    int qh = blockIdx.x & 31;
    if (b >= M) return;

    int g = qh >> 2;
    int L = History[b];
    int T = L + 1;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ __half q_sh[128];
    __shared__ __half k_sh[128];
    __shared__ __half v_sh[128];
    __shared__ double logits[192];
    __shared__ double red[256];
    __shared__ float wmin_k[8], wmax_k[8], wmin_v[8], wmax_v[8];
    __shared__ __half sk_h, zk_h, sv_h, zv_h;

    const __half* row = QKV + (int64_t)b * WIDTH;
    const __half* q_ptr = row + qh * DIM;
    const __half* k_ptr = row + (32 + g) * DIM;
    const __half* v_ptr = row + (40 + g) * DIM;

    if (tid < 64) {
        int j = tid;
        double power = (double)j / 64.0;
        double freq = pow(500000.0, -power);
        double angle = (double)L * freq;
        double c = cos(angle);
        double s = sin(angle);

        double qa = (double)__half2float(q_ptr[j]);
        double qb = (double)__half2float(q_ptr[j + 64]);
        double qr0 = __dsub_rn(__dmul_rn(qa, c), __dmul_rn(qb, s));
        double qr1 = __dadd_rn(__dmul_rn(qb, c), __dmul_rn(qa, s));
        q_sh[j] = double_to_half_rn(qr0);
        q_sh[j + 64] = double_to_half_rn(qr1);

        double ka = (double)__half2float(k_ptr[j]);
        double kb = (double)__half2float(k_ptr[j + 64]);
        double kr0 = __dsub_rn(__dmul_rn(ka, c), __dmul_rn(kb, s));
        double kr1 = __dadd_rn(__dmul_rn(kb, c), __dmul_rn(ka, s));
        k_sh[j] = double_to_half_rn(kr0);
        k_sh[j + 64] = double_to_half_rn(kr1);
    }
    if (tid < 128) {
        v_sh[tid] = v_ptr[tid];
    }
    __syncthreads();

    if ((qh & 3) == 0) {
        float kmin, kmax, vmin, vmax;
        if (tid < 128) {
            float kx = __half2float(k_sh[tid]);
            float vx = __half2float(v_sh[tid]);
            kmin = kmax = kx;
            vmin = vmax = vx;
        } else {
            kmin = INFINITY; kmax = -INFINITY;
            vmin = INFINITY; vmax = -INFINITY;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            kmin = fminf(kmin, __shfl_down_sync(0xffffffff, kmin, offset));
            kmax = fmaxf(kmax, __shfl_down_sync(0xffffffff, kmax, offset));
            vmin = fminf(vmin, __shfl_down_sync(0xffffffff, vmin, offset));
            vmax = fmaxf(vmax, __shfl_down_sync(0xffffffff, vmax, offset));
        }
        if (lane == 0) {
            wmin_k[warp] = kmin; wmax_k[warp] = kmax;
            wmin_v[warp] = vmin; wmax_v[warp] = vmax;
        }
        __syncthreads();

        if (tid == 0) {
            float gkmin = wmin_k[0], gkmax = wmax_k[0];
            float gvmin = wmin_v[0], gvmax = wmax_v[0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) {
                gkmin = fminf(gkmin, wmin_k[i]);
                gkmax = fmaxf(gkmax, wmax_k[i]);
                gvmin = fminf(gvmin, wmin_v[i]);
                gvmax = fmaxf(gvmax, wmax_v[i]);
            }
            float skf = (gkmax - gkmin) / 15.0f;
            float zkf = -15.0f * gkmin / (gkmax - gkmin);
            sk_h = __float2half_rn(skf);
            zk_h = __float2half_rn(zkf);

            float svf = (gvmax - gvmin) / 15.0f;
            float zvf = -15.0f * gvmin / (gvmax - gvmin);
            sv_h = __float2half_rn(svf);
            zv_h = __float2half_rn(zvf);
        }
        __syncthreads();

        if (tid < 64) {
            int byte_idx = tid;
            int d0 = byte_idx * 2;
            int d1 = d0 + 1;
            int slot = L & 63;
            int page_idx = L >> 6;
            int i = 64 * g + slot;

            int pid_k = PageIds[(b * 2 + 0) * P + page_idx];
            int pid_v = PageIds[(b * 2 + 1) * P + page_idx];
            uint8_t* page_k = (uint8_t*)Cache + (int64_t)pid_k * BYTES;
            uint8_t* page_v = (uint8_t*)Cache + (int64_t)pid_v * BYTES;

            float inv_k = 1.0f / __half2float(sk_h);
            float zk_f = __half2float(zk_h);
            float x0 = __half2float(k_sh[d0]);
            float x1 = __half2float(k_sh[d1]);
            float qf0 = __fadd_rn(__fmul_rn(x0, inv_k), zk_f);
            float qf1 = __fadd_rn(__fmul_rn(x1, inv_k), zk_f);
            int q0 = (int)rintf(qf0); q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            int q1 = (int)rintf(qf1); q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            page_k[64 * i + byte_idx] = (uint8_t)(q0 | (q1 << 4));
            __half* meta_k = (__half*)(page_k + 32768);
            meta_k[i] = sk_h;
            meta_k[512 + i] = zk_h;

            float inv_v = 1.0f / __half2float(sv_h);
            float zv_f = __half2float(zv_h);
            float y0 = __half2float(v_sh[d0]);
            float y1 = __half2float(v_sh[d1]);
            float qf2 = __fadd_rn(__fmul_rn(y0, inv_v), zv_f);
            float qf3 = __fadd_rn(__fmul_rn(y1, inv_v), zv_f);
            int q2 = (int)rintf(qf2); q2 = q2 < 0 ? 0 : (q2 > 15 ? 15 : q2);
            int q3 = (int)rintf(qf3); q3 = q3 < 0 ? 0 : (q3 > 15 ? 15 : q3);
            page_v[64 * i + byte_idx] = (uint8_t)(q2 | (q3 << 4));
            __half* meta_v = (__half*)(page_v + 32768);
            meta_v[i] = sv_h;
            meta_v[512 + i] = zv_h;
        }
    }

    for (int p = warp; p < T; p += 8) {
        double sum = 0.0;
        if (p == L) {
            int dbase = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int d = dbase + k;
                sum += (double)__half2float(q_sh[d]) * (double)__half2float(k_sh[d]);
            }
        } else {
            int page_idx = p >> 6;
            int slot = p & 63;
            int pid = PageIds[(b * 2 + 0) * P + page_idx];
            const uint8_t* page = (const uint8_t*)Cache + (int64_t)pid * BYTES;
            int i = 64 * g + slot;
            int off_data = 64 * i;

            float s_f = 0.f, bias_f = 0.f;
            if (lane == 0) {
                const __half* meta = (const __half*)(page + 32768);
                __half scale_h = meta[i];
                __half zero_h = meta[512 + i];
                s_f = __half2float(scale_h);
                float z_f = __half2float(zero_h);
                __half bias_h = __float2half_rn(-s_f * z_f);
                bias_f = __half2float(bias_h);
            }
            s_f = __shfl_sync(0xffffffff, s_f, 0);
            bias_f = __shfl_sync(0xffffffff, bias_f, 0);

            uint8_t byte0 = page[off_data + lane * 2];
            uint8_t byte1 = page[off_data + lane * 2 + 1];
            int codes[4];
            codes[0] = byte0 & 15;
            codes[1] = (byte0 >> 4) & 15;
            codes[2] = byte1 & 15;
            codes[3] = (byte1 >> 4) & 15;

            int dbase = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int d = dbase + k;
                float val_f = __fadd_rn(__fmul_rn((float)codes[k], s_f), bias_f);
                __half val_h = __float2half_rn(val_f);
                sum += (double)__half2float(q_sh[d]) * (double)__half2float(val_h);
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (lane == 0) {
            logits[p] = sum / 11.313708498984761;
        }
    }
    __syncthreads();

    double local_max = -INFINITY;
    for (int p = tid; p < T; p += blockDim.x) {
        local_max = fmax(local_max, logits[p]);
    }
    red[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmax(red[tid], red[tid + s]);
        __syncthreads();
    }
    double maxv = red[0];
    __syncthreads();

    double local_sum = 0.0;
    for (int p = tid; p < T; p += blockDim.x) {
        double e = exp(logits[p] - maxv);
        logits[p] = e;
        local_sum += e;
    }
    red[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    double sumv = red[0];
    __syncthreads();

    double denom = sumv + 1e-6;
    for (int p = tid; p < T; p += blockDim.x) {
        logits[p] = logits[p] / denom;
    }
    __syncthreads();

    if (tid < 128) {
        int d = tid;
        double acc = 0.0;
        for (int p = 0; p < T; ++p) {
            double w = logits[p];
            double val;
            if (p == L) {
                val = (double)__half2float(v_sh[d]);
            } else {
                int page_idx = p >> 6;
                int slot = p & 63;
                int pid = PageIds[(b * 2 + 1) * P + page_idx];
                const uint8_t* page = (const uint8_t*)Cache + (int64_t)pid * BYTES;
                int i = 64 * g + slot;
                int off_data = 64 * i;

                float s_f = 0.f, bias_f = 0.f;
                if (lane == 0) {
                    const __half* meta = (const __half*)(page + 32768);
                    __half scale_h = meta[i];
                    __half zero_h = meta[512 + i];
                    s_f = __half2float(scale_h);
                    float z_f = __half2float(zero_h);
                    __half bias_h = __float2half_rn(-s_f * z_f);
                    bias_f = __half2float(bias_h);
                }
                s_f = __shfl_sync(0xffffffff, s_f, 0);
                bias_f = __shfl_sync(0xffffffff, bias_f, 0);

                int byte_idx = d >> 1;
                uint8_t byte = page[off_data + byte_idx];
                int code = (d & 1) ? ((byte >> 4) & 15) : (byte & 15);
                float val_f = __fadd_rn(__fmul_rn((float)code, s_f), bias_f);
                __half val_h = __float2half_rn(val_f);
                val = (double)__half2float(val_h);
            }
            acc = __dadd_rn(acc, __dmul_rn(w, val));
        }
        Y[(int64_t)b * (HEADS * DIM) + qh * DIM + d] = double_to_half_rn(acc);
    }
}

torch::Tensor run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History, torch::Tensor Cache, torch::Tensor Y) {
    int M = (int)QKV.size(0);
    int P = (int)PageIds.size(2);
    dim3 grid((unsigned)(M * 32));
    dim3 block(256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    qserve_kv4_decode_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(QKV.data_ptr<at::Half>()),
        PageIds.data_ptr<int32_t>(),
        History.data_ptr<int32_t>(),
        reinterpret_cast<int8_t*>(Cache.data_ptr<int8_t>()),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M, P
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}
'''

cpp_source = r'''
#include <torch/extension.h>
torch::Tensor run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History, torch::Tensor Cache, torch::Tensor Y);
'''

_module = None

def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="qserve_kv4_decode_final_v1",
            cpp_sources=cpp_source,
            cuda_sources=cuda_source,
            functions=["run"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _module

def run(QKV, PageIds, History, Cache, Y):
    return _get_module().run(QKV, PageIds, History, Cache, Y)
