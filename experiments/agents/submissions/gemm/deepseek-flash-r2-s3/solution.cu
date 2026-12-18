#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int KCH = 128;

template<int BM, int BN, int NTILES, int NTHREADS>
__global__ void __launch_bounds__(NTHREADS)
qserve_kernel(const int8_t* __restrict__ A,
              const int8_t* __restrict__ qweight,
              const int8_t* __restrict__ s2_zeros,
              const int8_t* __restrict__ s2_scales,
              const __half* __restrict__ s1_scales,
              const __half* __restrict__ ascales,
              __half* __restrict__ Y,
              int M, int N, int K, int G)
{
    extern __shared__ __align__(16) int8_t smem[];
    int8_t* sA = smem;
    int8_t* sW = sA + BM*KCH;
    int32_t* sC = reinterpret_cast<int32_t*>(sW + BN*KCH);

    __shared__ uint8_t sScale[BN];
    __shared__ uint8_t sOff[BN];
    __shared__ int     sDelta[32];
    __shared__ int     sRem[32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int Kbytes = K >> 1;

    constexpr int NTN = BN / 16;
    const int wmi = warp / NTN;
    const int wni = warp % NTN;

    const int nIntJ      = BN / 2;
    const int totalInts  = nIntJ * 32;

    wmma::fragment<wmma::matrix_a, 16,16,16, signed char, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16,16,16, signed char, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16,16,16, int> c_frag;
    wmma::fill_fragment(c_frag, 0);

    const bool doMMA = (warp < NTILES);

    for (int g = 0; g < G; ++g) {
        if (tid < 32) {
            int ci = tid >> 3;
            int w  = tid & 7;
            int q0 = 32*g + 8*ci + w;
            int dr = q0 / G;
            sDelta[tid] = dr;
            sRem[tid]   = q0 - dr * G;
        }
        if (tid < BN) {
            int64_t off = (int64_t)g * N + n0 + tid;
            sScale[tid] = (uint8_t)s2_scales[off];
            sOff[tid]   = (uint8_t)s2_zeros[off];
        }
        __syncthreads();

        // Load A tile: rows [m0, m0+BM), cols [g*128, g*128+128)
        {
            int total = BM * 8;
            for (int idx = tid; idx < total; idx += NTHREADS) {
                int mi = idx >> 3;
                int kv = idx & 7;
                int m  = m0 + mi;
                int4 val;
                if (m < M) {
                    val = *reinterpret_cast<const int4*>(
                        A + (int64_t)m * K + g * KCH + kv * 16);
                } else {
                    val = make_int4(0,0,0,0);
                }
                *reinterpret_cast<int4*>(sA + mi*KCH + kv*16) = val;
            }
        }

        // Dequantize weights into shared int8 tile
        for (int idx = tid; idx < totalInts; idx += NTHREADS) {
            int j = idx >> 5;
            int q = idx & 31;
            int ci = q >> 3;
            int x  = (q >> 2) & 1;
            int y  = q & 3;

            int b_local = j >> 4;
            int v = (j >> 3) & 1;
            int w = j & 7;

            int mapp = ci*8 + w;
            int deltaRow = sDelta[mapp];
            int rem      = sRem[mapp];

            int physrow = n0 + b_local*32 + deltaRow;
            int byteOff = (rem << 6) + (y << 4) + (x << 3) + (v << 2);

            uint32_t raw = *reinterpret_cast<const uint32_t*>(
                qweight + (int64_t)physrow * Kbytes + byteOff);

            int n_low  = b_local*32 + v*8 + w;
            int mcol_l = b_local*32 + 4*w + v;
            int s_l = sScale[mcol_l];     int o_l = sOff[mcol_l];
            int s_h = sScale[mcol_l + 2]; int o_h = sOff[mcol_l + 2];

            int kbase = (ci << 5) + (x << 4) + (y << 2);

            uint32_t wl = 0, wh = 0;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int byte = (raw >> (t*8)) & 255;
                int ql = byte & 15;
                int qh = byte >> 4;
                int vlt = ql*s_l + o_l;
                int vht = qh*s_h + o_h;
                wl |= (uint32_t)(uint8_t)vlt << (t*8);
                wh |= (uint32_t)(uint8_t)vht << (t*8);
            }
            *reinterpret_cast<uint32_t*>(sW + n_low*KCH + kbase) = wl;
            *reinterpret_cast<uint32_t*>(sW + (n_low+16)*KCH + kbase) = wh;
        }
        __syncthreads();

        if (doMMA) {
            int arow = wmi*16*KCH;
            int bcol = wni*16*KCH;
            #pragma unroll
            for (int kk = 0; kk < KCH; kk += 16) {
                wmma::load_matrix_sync(a_frag, sA + arow + kk, KCH);
                wmma::load_matrix_sync(b_frag, sW + bcol + kk, KCH);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
        }
        __syncthreads();
    }

    if (doMMA) {
        wmma::store_matrix_sync(sC + wmi*16*BN + wni*16,
                                c_frag, BN, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < BM*BN; idx += NTHREADS) {
        int mi = idx / BN;
        int ni = idx - mi*BN;
        int m  = m0 + mi;
        if (m < M) {
            int n = n0 + ni;
            if (n < N) {
                int d = sC[idx];
                float gain = __half2float(ascales[m]) * __half2float(s1_scales[n]);
                Y[(int64_t)m * N + n] = __float2half_rn((float)d * gain);
            }
        }
    }
}

template<int BM, int BN, int NTILES, int NTHREADS>
static void launch_cfg(const int8_t* A, const int8_t* qweight,
                       const int8_t* s2_zeros, const int8_t* s2_scales,
                       const __half* s1_scales, const __half* ascales,
                       __half* Y, int M, int N, int K, int G, cudaStream_t stream)
{
    size_t shm = (size_t)BM*KCH + (size_t)BN*KCH + (size_t)BM*BN*4;
    static bool inited = false;
    if (!inited) {
        cudaFuncSetAttribute(qserve_kernel<BM,BN,NTILES,NTHREADS>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)shm);
        inited = true;
    }
    dim3 grid((N + BN - 1)/BN, (M + BM - 1)/BM);
    qserve_kernel<BM,BN,NTILES,NTHREADS><<<grid, NTHREADS, shm, stream>>>(
        A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y, M, N, K, G);
}

} // namespace

void run(torch::Tensor A,
         torch::Tensor qweight,
         torch::Tensor s2_zeros,
         torch::Tensor s2_scales,
         torch::Tensor s1_scales,
         torch::Tensor ascales,
         torch::Tensor Y)
{
    const int M = (int)A.size(0);
    const int K = (int)A.size(1);
    const int N = (int)qweight.size(0);
    const int G = K / 128;

    const int8_t* pA  = A.data_ptr<int8_t>();
    const int8_t* pQW = qweight.data_ptr<int8_t>();
    const int8_t* pZ  = s2_zeros.data_ptr<int8_t>();
    const int8_t* pS  = s2_scales.data_ptr<int8_t>();
    const __half* pS1 = reinterpret_cast<const __half*>(s1_scales.data_ptr<at::Half>());
    const __half* pAs = reinterpret_cast<const __half*>(ascales.data_ptr<at::Half>());
    __half* pY = reinterpret_cast<__half*>(Y.data_ptr<at::Half>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (M <= 16) {
        launch_cfg<16,32,2,256>(pA,pQW,pZ,pS,pS1,pAs,pY,M,N,K,G,stream);
    } else if (M <= 32) {
        launch_cfg<32,32,4,256>(pA,pQW,pZ,pS,pS1,pAs,pY,M,N,K,G,stream);
    } else if (M <= 64) {
        launch_cfg<64,32,8,256>(pA,pQW,pZ,pS,pS1,pAs,pY,M,N,K,G,stream);
    } else if (M <= 128) {
        launch_cfg<128,32,16,512>(pA,pQW,pZ,pS,pS1,pAs,pY,M,N,K,G,stream);
    } else {
        launch_cfg<256,32,32,1024>(pA,pQW,pZ,pS,pS1,pAs,pY,M,N,K,G,stream);
    }

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve W4A8 G128 GEMM");
}
