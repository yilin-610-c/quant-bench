#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int KCH = 128;

template<int BM, int BN, int NTHREADS, int SPLITK, bool DIRECT>
__global__ void __launch_bounds__(NTHREADS)
gemm_kernel(const int8_t* __restrict__ A,
            const int8_t* __restrict__ qw,
            const int8_t* __restrict__ s2z,
            const int8_t* __restrict__ s2s,
            const __half* __restrict__ s1,
            const __half* __restrict__ asc,
            int32_t* __restrict__ tmp,
            __half* __restrict__ Y,
            int M, int N, int K, int G)
{
    extern __shared__ __align__(16) int8_t smem[];
    int8_t*  sA = smem;
    int8_t*  sW = sA + BM*KCH;
    int32_t* sC = reinterpret_cast<int32_t*>(sW + BN*KCH);

    __shared__ uint8_t sScale[BN];
    __shared__ uint8_t sOff[BN];
    __shared__ int     sDelta[32];
    __shared__ int     sRem[32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int n0   = blockIdx.x * BN;
    const int m0   = blockIdx.y * BM;
    const int sp   = DIRECT ? 0 : blockIdx.z;
    const int Kbytes = K >> 1;

    constexpr int NTN    = BN / 16;
    constexpr int NTILES = (BM/16) * (BN/16);
    const int wmi = warp / NTN;
    const int wni = warp % NTN;

    const int per = (G + SPLITK - 1) / SPLITK;
    int g0 = sp * per;
    int g1 = g0 + per; if (g1 > G) g1 = G;

    wmma::fragment<wmma::matrix_a, 16,16,16, signed char, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16,16,16, signed char, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16,16,16, int> c_frag;
    wmma::fill_fragment(c_frag, 0);

    for (int g = g0; g < g1; ++g) {
        if (tid < 32) {
            const int d = tid >> 3;
            const int w = tid & 7;
            const int q0 = 32*g + 8*d + w;
            const int dr = q0 / G;
            sDelta[tid] = dr;
            sRem[tid]   = q0 - dr*G;
        }
        if (tid < BN) {
            const int64_t off = (int64_t)g * N + n0 + tid;
            sScale[tid] = (uint8_t)s2s[off];
            sOff[tid]   = (uint8_t)s2z[off];
        }
        __syncthreads();

        // A tile (BM x 128)
        for (int idx = tid; idx < BM*8; idx += NTHREADS) {
            const int mi = idx >> 3;
            const int kv = idx & 7;
            const int m  = m0 + mi;
            int4 v;
            if (m < M)
                v = *reinterpret_cast<const int4*>(A + (int64_t)m*K + g*KCH + kv*16);
            else
                v = make_int4(0,0,0,0);
            *reinterpret_cast<int4*>(sA + mi*KCH + kv*16) = v;
        }

        // Decode weights into sW (BN x 128) as signed int8
        const int total = (BN/2) * 32;
        for (int idx = tid; idx < total; idx += NTHREADS) {
            const int j = idx >> 5;
            const int q = idx & 31;
            const int d = q >> 3;
            const int x = (q >> 2) & 1;
            const int y = q & 3;

            const int bl = j >> 4;
            const int v  = (j >> 3) & 1;
            const int w  = j & 7;

            const int mapp = d*8 + w;
            const int dr   = sDelta[mapp];
            const int rem  = sRem[mapp];

            const int physrow = n0 + bl*32 + dr;
            const int byteOff = (rem << 6) + (y << 4) + (x << 3) + (v << 2);

            const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                qw + (int64_t)physrow * Kbytes + byteOff);

            const int n_low = bl*32 + v*8 + w;
            const int mcol  = bl*32 + 4*w + v;
            const int sl = sScale[mcol],     ol = sOff[mcol];
            const int sh = sScale[mcol + 2], oh = sOff[mcol + 2];

            const int kbase = (d << 5) + (x << 4) + (y << 2);

            uint32_t wl = 0, wh = 0;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int byte = (raw >> (t*8)) & 255;
                const int ql = byte & 15;
                const int qh = byte >> 4;
                wl |= (uint32_t)(uint8_t)(ql*sl + ol) << (t*8);
                wh |= (uint32_t)(uint8_t)(qh*sh + oh) << (t*8);
            }
            *reinterpret_cast<uint32_t*>(sW + n_low*KCH + kbase) = wl;
            *reinterpret_cast<uint32_t*>(sW + (n_low+16)*KCH + kbase) = wh;
        }
        __syncthreads();

        if (warp < NTILES) {
            const int arow = wmi*16*KCH;
            const int bcol = wni*16*KCH;
            #pragma unroll
            for (int kk = 0; kk < KCH; kk += 16) {
                wmma::load_matrix_sync(a_frag, sA + arow + kk, KCH);
                wmma::load_matrix_sync(b_frag, sW + bcol + kk, KCH);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
        }
        __syncthreads();
    }

    if (warp < NTILES) {
        wmma::store_matrix_sync(sC + wmi*16*BN + wni*16,
                                c_frag, BN, wmma::mem_row_major);
    }
    __syncthreads();

    if (DIRECT) {
        for (int idx = tid; idx < BM*BN; idx += NTHREADS) {
            const int mi = idx / BN;
            const int ni = idx - mi*BN;
            const int m  = m0 + mi;
            const int n  = n0 + ni;
            if (m < M && n < N) {
                const float gain = __half2float(asc[m]) * __half2float(s1[n]);
                Y[(int64_t)m*N + n] = __float2half_rn((float)sC[idx] * gain);
            }
        }
    } else {
        int32_t* out = tmp + (int64_t)sp * M * N;
        for (int idx = tid; idx < BM*BN; idx += NTHREADS) {
            const int mi = idx / BN;
            const int ni = idx - mi*BN;
            const int m  = m0 + mi;
            const int n  = n0 + ni;
            if (m < M && n < N)
                out[(int64_t)m*N + n] = sC[idx];
        }
    }
}

__global__ void finalize_kernel(const int32_t* __restrict__ tmp,
                                const __half* __restrict__ asc,
                                const __half* __restrict__ s1,
                                __half* __restrict__ Y,
                                int M, int N, int SPLITK)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M*N) return;
    const int m = idx / N;
    const int n = idx - m*N;
    int32_t acc = 0;
    for (int s = 0; s < SPLITK; ++s)
        acc += tmp[(int64_t)s * M * N + idx];
    const float gain = __half2float(asc[m]) * __half2float(s1[n]);
    Y[idx] = __float2half_rn((float)acc * gain);
}

template<int BM, int BN, int NTHREADS, int SPLITK, bool DIRECT>
static void launch_one(const int8_t* pA, const int8_t* pQW,
                       const int8_t* pZ, const int8_t* pS,
                       const __half* pS1, const __half* pAs,
                       int32_t* tmp, __half* pY,
                       int M, int N, int K, int G, cudaStream_t stream)
{
    const size_t shm = (size_t)BM*KCH + (size_t)BN*KCH + (size_t)BM*BN*4;
    static bool inited = false;
    if (!inited) {
        cudaFuncSetAttribute(gemm_kernel<BM,BN,NTHREADS,SPLITK,DIRECT>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)shm);
        inited = true;
    }
    dim3 grid((N + BN - 1)/BN, (M + BM - 1)/BM, DIRECT ? 1 : SPLITK);
    gemm_kernel<BM,BN,NTHREADS,SPLITK,DIRECT><<<grid, NTHREADS, shm, stream>>>(
        pA, pQW, pZ, pS, pS1, pAs, tmp, pY, M, N, K, G);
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

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(A.device());

    if (M <= 16) {
        int sk = (G >= 8) ? 8 : (G >= 4 ? 4 : (G >= 2 ? 2 : 1));
        auto tmp = torch::empty({(int64_t)sk, (int64_t)M, (int64_t)N}, opts_i32);
        int32_t* pT = tmp.data_ptr<int32_t>();
        if (sk == 8)      launch_one<16,64,128,8,false>(pA,pQW,pZ,pS,pS1,pAs,pT,pY,M,N,K,G,stream);
        else if (sk == 4) launch_one<16,64,128,4,false>(pA,pQW,pZ,pS,pS1,pAs,pT,pY,M,N,K,G,stream);
        else if (sk == 2) launch_one<16,64,128,2,false>(pA,pQW,pZ,pS,pS1,pAs,pT,pY,M,N,K,G,stream);
        else              launch_one<16,64,128,1,false>(pA,pQW,pZ,pS,pS1,pAs,pT,pY,M,N,K,G,stream);
        const int total = M*N;
        const int nb = (total + 255) / 256;
        finalize_kernel<<<nb, 256, 0, stream>>>(pT, pAs, pS1, pY, M, N, sk);
    } else if (M <= 32) {
        int sk = (G >= 4) ? 4 : (G >= 2 ? 2 : 1);
        auto tmp = torch::empty({(int64_t)sk, (int64_t)M, (int64_t)N}, opts_i32);
        int32_t* pT = tmp.data_ptr<int32_t>();
        if (sk == 4)      launch_one<32,64,256,4,false>(pA,pQW,pZ,pS,pS1,pAs,pT,pY,M,N,K,G,stream);
        else if (sk == 2) launch_one<32,64,256,2,false>(pA,pQW,pZ,pS,pS1,pAs,pT,pY,M,N,K,G,stream);
        else              launch_one<32,64,256,1,false>(pA,pQW,pZ,pS,pS1,pAs,pT,pY,M,N,K,G,stream);
        const int total = M*N;
        const int nb = (total + 255) / 256;
        finalize_kernel<<<nb, 256, 0, stream>>>(pT, pAs, pS1, pY, M, N, sk);
    } else if (M <= 64) {
        launch_one<64,64,512,1,true>(pA,pQW,pZ,pS,pS1,pAs,nullptr,pY,M,N,K,G,stream);
    } else {
        launch_one<128,64,1024,1,true>(pA,pQW,pZ,pS,pS1,pAs,nullptr,pY,M,N,K,G,stream);
    }

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve W4A8 G128 GEMM");
}
