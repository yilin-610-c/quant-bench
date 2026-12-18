#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int BM = 256;
constexpr int BN = 32;
constexpr int KCH = 128;
constexpr int NWARPS = (BM / 16) * (BN / 16);
constexpr int NTHREADS = NWARPS * 32;
constexpr int SHARED_BYTES = BM * KCH + BN * KCH + BM * BN * (int)sizeof(int32_t);

__global__ void __launch_bounds__(NTHREADS, 1)
qserve_w4a8_g128_gemm_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ qweight,
    const int8_t* __restrict__ s2_zeros,
    const int8_t* __restrict__ s2_scales,
    const __half* __restrict__ s1_scales,
    const __half* __restrict__ ascales,
    __half* __restrict__ Y,
    int M, int N, int K)
{
    extern __shared__ __align__(32) int8_t smem_raw[];
    signed char* sA = reinterpret_cast<signed char*>(smem_raw);
    signed char* sW = sA + BM * KCH;
    int32_t* sC = reinterpret_cast<int32_t*>(sW + BN * KCH);

    __shared__ int sMapRow[32];
    __shared__ int sMapRem[32];
    __shared__ uint8_t sScale[32];
    __shared__ uint8_t sOff[32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;

    const int block64 = (n0 >> 6) << 6;
    const int localStart = n0 & 63;
    const int bTile = localStart >> 5;

    const int wn = warp & 1;
    const int wm = warp >> 1;
    const bool activeWarp = (m0 + wm * 16 < M);

    const int G = K >> 7;                 // K / 128
    const int Kbytes = K >> 1;            // qweight row width in bytes

    // Zero the A tile once. Rows beyond M remain zero for all K groups.
    {
        int4 zero = make_int4(0, 0, 0, 0);
        int4* sA4 = reinterpret_cast<int4*>(sA);
        const int nvec = (BM * KCH) / 16;
        for (int i = tid; i < nvec; i += blockDim.x) {
            sA4[i] = zero;
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> c_frag;
    wmma::fill_fragment(c_frag, 0);

    const int validRows = min(BM, M - m0);
    const int avec_count = validRows * (KCH / 16);

    for (int g = 0; g < G; ++g) {
        // Row/remainder map for the four 32-wide K sub-blocks of this G128 group.
        if (tid < 32) {
            const int ci = tid >> 3;
            const int w = tid & 7;
            const int q0 = 32 * g + 8 * ci + w;
            const int d = q0 / G;
            sMapRow[tid] = d;
            sMapRem[tid] = q0 - d * G;
        }

        // Metadata for all 32 logical output channels in this N tile.
        if (tid >= 32 && tid < 64) {
            const int nloc = tid - 32;
            const int u = nloc >> 4;
            const int r = nloc & 15;
            const int v = r >> 3;
            const int w = r & 7;
            const int mcol = block64 + bTile * 32 + 4 * w + 2 * u + v;
            const int64_t off = (int64_t)g * N + mcol;
            sScale[nloc] = static_cast<uint8_t>(s2_scales[off]);
            sOff[nloc] = static_cast<uint8_t>(s2_zeros[off]);
        }

        // Load A rows for this K group. The A tile is row-major BM x 128.
        for (int vv = tid; vv < avec_count; vv += blockDim.x) {
            const int mi = vv >> 3;
            const int kv = vv & 7;
            const int m = m0 + mi;
            const int4 val = *reinterpret_cast<const int4*>(
                A + (int64_t)m * K + g * KCH + kv * 16);
            *reinterpret_cast<int4*>(sA + mi * KCH + kv * 16) = val;
        }
        __syncthreads();

        // Decode one G128 group into a 32 x 128 signed-int8 weight tile.
        // A physical byte supplies both u=0 and u=1 logical output channels.
        for (int idx = tid; idx < (BN / 2) * KCH; idx += blockDim.x) {
            const int j = idx >> 7;       // 0..15: (v * 8 + w)
            const int kk = idx & 127;     // 0..127 within the G128 group

            const int v = j >> 3;
            const int w = j & 7;

            const int ci = kk >> 5;
            const int x = (kk >> 4) & 1;
            const int y = (kk >> 2) & 3;
            const int t = kk & 3;

            const int mapidx = (ci << 3) | w;
            const int deltaRow = sMapRow[mapidx];
            const int rem = sMapRem[mapidx];

            const int physrow = block64 + bTile * 32 + deltaRow;
            const int byteIdx = (rem << 6) + (y << 4) + (x << 3) + (v << 2) + t;

            const uint8_t bv = static_cast<uint8_t>(
                qweight[(int64_t)physrow * Kbytes + byteIdx]);

            const int nloc = (v << 3) | w;

            const int q0 = bv & 15;
            const int q1 = bv >> 4;

            const int raw0 = (q0 * (int)sScale[nloc] + (int)sOff[nloc]) & 255;
            const int raw1 = (q1 * (int)sScale[nloc + 16] + (int)sOff[nloc + 16]) & 255;

            sW[nloc * KCH + kk] = static_cast<signed char>(raw0);
            sW[(nloc + 16) * KCH + kk] = static_cast<signed char>(raw1);
        }
        __syncthreads();

        if (activeWarp) {
            const int arow = wm * 16 * KCH;
            const int bcol = wn * 16 * KCH;
            #pragma unroll
            for (int kk = 0; kk < KCH; kk += 16) {
                wmma::load_matrix_sync(a_frag, sA + arow + kk, KCH);
                wmma::load_matrix_sync(b_frag, sW + bcol + kk, KCH);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
        }
        __syncthreads();
    }

    if (activeWarp) {
        wmma::store_matrix_sync(
            sC + (wm * 16) * BN + wn * 16,
            c_frag,
            BN,
            wmma::mem_row_major);
    }
    __syncthreads();

    const int outCount = validRows * BN;
    for (int idx = tid; idx < outCount; idx += blockDim.x) {
        const int mi = idx / BN;
        const int ni = idx - mi * BN;
        const int m = m0 + mi;
        const int n = n0 + ni;
        if (n < N && m < M) {
            const int d = sC[mi * BN + ni];
            const float gain =
                __half2float(ascales[m]) * __half2float(s1_scales[n]);
            const float val = (float)d * gain;
            Y[(int64_t)m * N + n] = __float2half_rn(val);
        }
    }
}

} // namespace

void run(
    torch::Tensor A,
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

    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(
            qserve_w4a8_g128_gemm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            SHARED_BYTES);
        configured = true;
    }

    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    qserve_w4a8_g128_gemm_kernel<<<grid, NTHREADS, SHARED_BYTES, stream>>>(
        A.data_ptr<int8_t>(),
        qweight.data_ptr<int8_t>(),
        s2_zeros.data_ptr<int8_t>(),
        s2_scales.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(s1_scales.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(ascales.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
        M, N, K);

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "qserve W4A8 G128 GEMM");
}
