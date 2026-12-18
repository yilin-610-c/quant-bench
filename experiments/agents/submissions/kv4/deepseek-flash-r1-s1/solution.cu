#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>

__global__ void qserve_kv4_decode_kernel(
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

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ double s_cos[64];
    __shared__ double s_sin[64];
    __shared__ double s_scores[4][192];

    if (tid < 64) {
        const int j = tid;
        const double theta = (double)L * pow(500000.0, -(double)j / 64.0);
        s_cos[j] = cos(theta);
        s_sin[j] = sin(theta);
    }
    __syncthreads();

    const __half* qkv_row = QKV + (size_t)b * 6144;
    const int h = 4 * g + warp;
    const __half* qptr = qkv_row + h * 128;
    const __half* kptr = qkv_row + 4096 + g * 128;
    const __half* vptr = qkv_row + 5120 + g * 128;

    double qd[4];
    __half kcur_h[4];
    double kd[4];
    __half vcur_h[4];
    double vd[4];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = lane * 4 + i;
        const int j = c & 63;
        const double co = s_cos[j];
        const double si = s_sin[j];

        double a, b, valq, valk;
        if (c < 64) {
            a = (double)__half2float(qptr[c]);
            b = (double)__half2float(qptr[c + 64]);
            valq = __dsub_rn(__dmul_rn(a, co), __dmul_rn(b, si));

            a = (double)__half2float(kptr[c]);
            b = (double)__half2float(kptr[c + 64]);
            valk = __dsub_rn(__dmul_rn(a, co), __dmul_rn(b, si));
        } else {
            a = (double)__half2float(qptr[c - 64]);
            b = (double)__half2float(qptr[c]);
            valq = __dadd_rn(__dmul_rn(b, co), __dmul_rn(a, si));

            a = (double)__half2float(kptr[c - 64]);
            b = (double)__half2float(kptr[c]);
            valk = __dadd_rn(__dmul_rn(b, co), __dmul_rn(a, si));
        }

        const __half qh = __double2half(valq);
        qd[i] = (double)__half2float(qh);

        const __half kh = __double2half(valk);
        kcur_h[i] = kh;
        kd[i] = (double)__half2float(kh);

        vcur_h[i] = vptr[c];
        vd[i] = (double)__half2float(vcur_h[i]);
    }

    const int* page_ids_k = PageIds + (b * 2 + 0) * P;
    const int* page_ids_v = PageIds + (b * 2 + 1) * P;

    double local_max = -INFINITY;

    for (int t = 0; t <= L; ++t) {
        double sum = 0.0;

        if (t < L) {
            const int page = page_ids_k[t >> 6];
            const int pos = t & 63;
            const int8_t* p = Cache + (size_t)page * 34816;
            const int8_t* slot = p + g * 4096 + pos * 64;

            const uint16_t b16 = *reinterpret_cast<const uint16_t*>(slot + 2 * lane);
            const int c0 = b16 & 0xF;
            const int c1 = (b16 >> 4) & 0xF;
            const int c2 = (b16 >> 8) & 0xF;
            const int c3 = (b16 >> 12) & 0xF;

            const int meta = 128 * g + 2 * pos;
            const __half s = *reinterpret_cast<const __half*>(p + 32768 + meta);
            const __half z = *reinterpret_cast<const __half*>(p + 33792 + meta);
            const __half offh = __hmul(__hneg(s), z);

            const float sf = __half2float(s);
            const float of = __half2float(offh);

            const double k0 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c0, sf), of)));
            const double k1 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c1, sf), of)));
            const double k2 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c2, sf), of)));
            const double k3 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c3, sf), of)));

            sum = __dadd_rn(sum, __dmul_rn(qd[0], k0));
            sum = __dadd_rn(sum, __dmul_rn(qd[1], k1));
            sum = __dadd_rn(sum, __dmul_rn(qd[2], k2));
            sum = __dadd_rn(sum, __dmul_rn(qd[3], k3));
        } else {
            sum = __dadd_rn(sum, __dmul_rn(qd[0], kd[0]));
            sum = __dadd_rn(sum, __dmul_rn(qd[1], kd[1]));
            sum = __dadd_rn(sum, __dmul_rn(qd[2], kd[2]));
            sum = __dadd_rn(sum, __dmul_rn(qd[3], kd[3]));
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum = __dadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
        }

        if (lane == 0) {
            const double score = sum / sqrt(128.0);
            s_scores[warp][t] = score;
            if (score > local_max) local_max = score;
        }
    }

    __syncwarp();

    const double maxv = __shfl_sync(0xffffffff, local_max, 0);

    double local_sum = 0.0;
    for (int t = lane; t <= L; t += 32) {
        const double e = exp(s_scores[warp][t] - maxv);
        s_scores[warp][t] = e;
        local_sum = __dadd_rn(local_sum, e);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum = __dadd_rn(local_sum, __shfl_down_sync(0xffffffff, local_sum, offset));
    }

    const double denom = __shfl_sync(0xffffffff, local_sum, 0) + 1e-6;

    for (int t = lane; t <= L; t += 32) {
        s_scores[warp][t] = s_scores[warp][t] / denom;
    }

    __syncwarp();

    double out0 = 0.0, out1 = 0.0, out2 = 0.0, out3 = 0.0;

    for (int t = 0; t <= L; ++t) {
        const double w = s_scores[warp][t];

        if (t < L) {
            const int page = page_ids_v[t >> 6];
            const int pos = t & 63;
            const int8_t* p = Cache + (size_t)page * 34816;
            const int8_t* slot = p + g * 4096 + pos * 64;

            const uint16_t b16 = *reinterpret_cast<const uint16_t*>(slot + 2 * lane);
            const int c0 = b16 & 0xF;
            const int c1 = (b16 >> 4) & 0xF;
            const int c2 = (b16 >> 8) & 0xF;
            const int c3 = (b16 >> 12) & 0xF;

            const int meta = 128 * g + 2 * pos;
            const __half s = *reinterpret_cast<const __half*>(p + 32768 + meta);
            const __half z = *reinterpret_cast<const __half*>(p + 33792 + meta);
            const __half offh = __hmul(__hneg(s), z);

            const float sf = __half2float(s);
            const float of = __half2float(offh);

            const double v0 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c0, sf), of)));
            const double v1 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c1, sf), of)));
            const double v2 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c2, sf), of)));
            const double v3 = (double)__half2float(__float2half_rn(__fadd_rn(__fmul_rn((float)c3, sf), of)));

            out0 = __dadd_rn(out0, __dmul_rn(w, v0));
            out1 = __dadd_rn(out1, __dmul_rn(w, v1));
            out2 = __dadd_rn(out2, __dmul_rn(w, v2));
            out3 = __dadd_rn(out3, __dmul_rn(w, v3));
        } else {
            out0 = __dadd_rn(out0, __dmul_rn(w, vd[0]));
            out1 = __dadd_rn(out1, __dmul_rn(w, vd[1]));
            out2 = __dadd_rn(out2, __dmul_rn(w, vd[2]));
            out3 = __dadd_rn(out3, __dmul_rn(w, vd[3]));
        }
    }

    const __half y0 = __double2half(out0);
    const __half y1 = __double2half(out1);
    const __half y2 = __double2half(out2);
    const __half y3 = __double2half(out3);

    __half* yptr = Y + ((size_t)b * 32 + h) * 128 + lane * 4;
    yptr[0] = y0;
    yptr[1] = y1;
    yptr[2] = y2;
    yptr[3] = y3;

    __syncthreads();

    if (warp == 0) {
        const int cur_page_idx = L >> 6;
        const int pos = L & 63;
        const int meta = 128 * g + 2 * pos;

        {
            const int page = page_ids_k[cur_page_idx];
            int8_t* p = Cache + (size_t)page * 34816;
            int8_t* slot = p + g * 4096 + pos * 64;

            float x[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = __half2float(kcur_h[i]);

            float local_min = fminf(fminf(x[0], x[1]), fminf(x[2], x[3]));
            float local_max2 = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_min = fminf(local_min, __shfl_down_sync(0xffffffff, local_min, offset));
                local_max2 = fmaxf(local_max2, __shfl_down_sync(0xffffffff, local_max2, offset));
            }

            local_min = __shfl_sync(0xffffffff, local_min, 0);
            local_max2 = __shfl_sync(0xffffffff, local_max2, 0);

            const float range = local_max2 - local_min;
            const __half scale_h = __float2half_rn(range / 15.0f);
            const __half zero_h = __float2half_rn((-15.0f * local_min) / range);

            const float sf = __half2float(scale_h);
            const float zf = __half2float(zero_h);
            const float recip = 1.0f / sf;

            int q[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float val = __fadd_rn(__fmul_rn(x[i], recip), zf);
                int qi = __float2int_rn(val);
                qi = qi < 0 ? 0 : (qi > 15 ? 15 : qi);
                q[i] = qi;
            }

            const uint8_t b0 = (uint8_t)((q[0] & 15) | ((q[1] & 15) << 4));
            const uint8_t b1 = (uint8_t)((q[2] & 15) | ((q[3] & 15) << 4));
            *reinterpret_cast<uint16_t*>(slot + 2 * lane) = (uint16_t)(b0 | (b1 << 8));

            if (lane == 0) {
                *reinterpret_cast<__half*>(p + 32768 + meta) = scale_h;
                *reinterpret_cast<__half*>(p + 33792 + meta) = zero_h;
            }
        }

        {
            const int page = page_ids_v[cur_page_idx];
            int8_t* p = Cache + (size_t)page * 34816;
            int8_t* slot = p + g * 4096 + pos * 64;

            float x[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = __half2float(vcur_h[i]);

            float local_min = fminf(fminf(x[0], x[1]), fminf(x[2], x[3]));
            float local_max2 = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_min = fminf(local_min, __shfl_down_sync(0xffffffff, local_min, offset));
                local_max2 = fmaxf(local_max2, __shfl_down_sync(0xffffffff, local_max2, offset));
            }

            local_min = __shfl_sync(0xffffffff, local_min, 0);
            local_max2 = __shfl_sync(0xffffffff, local_max2, 0);

            const float range = local_max2 - local_min;
            const __half scale_h = __float2half_rn(range / 15.0f);
            const __half zero_h = __float2half_rn((-15.0f * local_min) / range);

            const float sf = __half2float(scale_h);
            const float zf = __half2float(zero_h);
            const float recip = 1.0f / sf;

            int q[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float val = __fadd_rn(__fmul_rn(x[i], recip), zf);
                int qi = __float2int_rn(val);
                qi = qi < 0 ? 0 : (qi > 15 ? 15 : qi);
                q[i] = qi;
            }

            const uint8_t b0 = (uint8_t)((q[0] & 15) | ((q[1] & 15) << 4));
            const uint8_t b1 = (uint8_t)((q[2] & 15) | ((q[3] & 15) << 4));
            *reinterpret_cast<uint16_t*>(slot + 2 * lane) = (uint16_t)(b0 | (b1 << 8));

            if (lane == 0) {
                *reinterpret_cast<__half*>(p + 32768 + meta) = scale_h;
                *reinterpret_cast<__half*>(p + 33792 + meta) = zero_h;
            }
        }
    }
}

void run(torch::Tensor QKV,
         torch::Tensor PageIds,
         torch::Tensor History,
         torch::Tensor Cache,
         torch::Tensor Y)
{
    const int M = (int)QKV.size(0);
    const int P = (int)PageIds.size(2);

    dim3 grid(M, 8);
    dim3 block(128);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    qserve_kv4_decode_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(QKV.data_ptr<at::Half>()),
        PageIds.data_ptr<int>(),
        History.data_ptr<int>(),
        Cache.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M, P);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve kv4 decode");
}
