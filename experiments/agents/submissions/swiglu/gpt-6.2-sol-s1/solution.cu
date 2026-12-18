#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ float from_half(unsigned x) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(x)));
}

__device__ __forceinline__ float reciprocal(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float silu(float g) {
    float e;
    float t = __fmul_rn(-1.4426950408889634f, g);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    return __fmul_rn(g, reciprocal(__fadd_rn(1.0f, e)));
}

__device__ __forceinline__ unsigned product2(unsigned g, unsigned u) {
    float lo = silu(from_half(g));
    float hi = silu(from_half(g >> 16));
    unsigned h, v;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v) : "r"(h), "r"(u));
    return v;
}

__device__ __forceinline__ unsigned max2(unsigned a, unsigned b) {
    unsigned r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ unsigned abs2(unsigned v) {
    return v & 0x7fff7fffu;
}

__device__ __forceinline__ float quant_multiplier(float peak) {
    float r = reciprocal(peak);
    float q = __fmul_rn(127.0f, r);
    float err = __fmaf_rn(-peak, q, 127.0f);
    return __fmaf_rn(err, r, q);
}

__device__ __forceinline__ int quant(float v, float d) {
    return __float2int_rn(__fmul_rn(v, d));
}

__device__ __forceinline__ unsigned pack2(int lo, int hi, unsigned top) {
    unsigned r;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;"
        : "=r"(r) : "r"(hi), "r"(lo), "r"(top));
    return r;
}

__device__ __forceinline__ unsigned pack4(unsigned a, unsigned b, float d) {
    unsigned high = pack2(quant(from_half(b), d), quant(from_half(b >> 16), d), 0);
    return pack2(quant(from_half(a), d), quant(from_half(a >> 16), d), high);
}

template<int W, int C>
__device__ __forceinline__ unsigned row_peak(
        unsigned a, unsigned* warps, unsigned* block_peak) {
    unsigned lane = threadIdx.x & 31;
    unsigned warp = threadIdx.x >> 5;
    a = __reduce_max_sync(0xffffffffu, a);
    if constexpr (W == 1 && C == 1) {
        return a;
    } else {
        if (lane == 0) warps[warp] = a;
        __syncthreads();
        if constexpr (C == 1) {
            return __reduce_max_sync(0xffffffffu, lane < W ? warps[lane] : 0u);
        } else {
            if (warp == 0) {
                unsigned b = __reduce_max_sync(0xffffffffu, lane < W ? warps[lane] : 0u);
                if (lane == 0) *block_peak = b;
            }
            auto cluster = cg::this_cluster();
            cluster.sync();
            unsigned b = 0;
            if (lane < C) b = *cluster.map_shared_rank(block_peak, lane);
            return __reduce_max_sync(0xffffffffu, b);
        }
    }
}

template<int I, int T, int C>
__global__ __launch_bounds__(T) void aligned_kernel(
        const __half* __restrict__ x, int8_t* __restrict__ y,
        __half* __restrict__ scales) {
    constexpr int Part = I / C;
    constexpr int Step = T * 8;
    constexpr int K = (Part + Step - 1) / Step;
    static_assert(Part % 8 == 0, "");
    __shared__ unsigned warp_peaks[T / 32];
    __shared__ unsigned block_peak;
    unsigned row = blockIdx.x / C;
    unsigned rank = blockIdx.x % C;
    int start = rank * Part;
    int tid8 = threadIdx.x * 8;
    const __half* base = x + static_cast<int64_t>(row) * (2 * I) + start;
    int8_t* dest = y + static_cast<int64_t>(row) * I + start;

    uint4 v[K];
    unsigned m = 0;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int i = tid8 + k * Step;
        if ((k + 1) * Step <= Part || i < Part) {
            uint4 g = *reinterpret_cast<const uint4*>(base + i);
            uint4 u = *reinterpret_cast<const uint4*>(base + I + i);
            uint4 h;
            h.x = product2(g.x, u.x);
            h.y = product2(g.y, u.y);
            h.z = product2(g.z, u.z);
            h.w = product2(g.w, u.w);
            v[k] = h;
            unsigned p = max2(max2(abs2(h.x), abs2(h.y)),
                              max2(abs2(h.z), abs2(h.w)));
            m = max2(m, p);
        }
    }
    unsigned a = max(m & 0xffffu, m >> 16);
    float peak = from_half(row_peak<T / 32, C>(a, warp_peaks, &block_peak));
    if (threadIdx.x == 0 && rank == 0)
        scales[row] = __float2half_rn(__fmul_rn(peak, 1.0f / 127.0f));
    float d = quant_multiplier(peak);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int i = tid8 + k * Step;
        if ((k + 1) * Step <= Part || i < Part) {
            uint4 h = v[k];
            uint2 out = make_uint2(pack4(h.x, h.y, d), pack4(h.z, h.w, d));
            *reinterpret_cast<uint2*>(dest + i) = out;
        }
    }
    if constexpr (C > 1) cg::this_cluster().sync();
}

__device__ __forceinline__ unsigned product1(__half g, __half u) {
    __half h = __float2half_rn(silu(__half2float(g)));
    return __half_as_ushort(__hmul(h, u));
}

template<int T, bool Small>
__global__ __launch_bounds__(T) void generic_kernel(
        const __half* __restrict__ x, int8_t* __restrict__ y,
        __half* __restrict__ scales, int64_t rows, int64_t width) {
    __shared__ unsigned warp_peaks[T / 32];
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const __half* g = x + r * (2 * width);
        const __half* u = g + width;
        int8_t* dst = y + r * width;
        unsigned p = 0;
        unsigned value = 0;
        if constexpr (Small) {
            if (threadIdx.x < width) value = product1(g[threadIdx.x], u[threadIdx.x]);
            p = value & 0x7fffu;
        } else {
            for (int64_t i = threadIdx.x; i < width; i += T)
                p = max(p, product1(g[i], u[i]) & 0x7fffu);
        }
        float peak = from_half(row_peak<T / 32, 1>(p, warp_peaks, nullptr));
        if (threadIdx.x == 0)
            scales[r] = __float2half_rn(__fmul_rn(peak, 1.0f / 127.0f));
        float d = quant_multiplier(peak);
        if constexpr (Small) {
            if (threadIdx.x < width)
                dst[threadIdx.x] = static_cast<int8_t>(quant(from_half(value), d));
        } else {
            for (int64_t i = threadIdx.x; i < width; i += T)
                dst[i] = static_cast<int8_t>(quant(from_half(product1(g[i], u[i])), d));
        }
        if (r + gridDim.x < rows) __syncthreads();
    }
}

template<int I, int T, int C>
void launch_aligned(int m, const __half* x, int8_t* y, __half* s, cudaStream_t stream) {
    if constexpr (C == 1) {
        aligned_kernel<I, T, C><<<m, T, 0, stream>>>(x, y, s);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim.x = C;
        attr.val.clusterDim.y = 1;
        attr.val.clusterDim.z = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(m * C);
        config.blockDim = dim3(T);
        config.stream = stream;
        config.attrs = &attr;
        config.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&config, aligned_kernel<I, T, C>, x, y, s));
    }
}

template<int I, int ClusterThreads>
void dispatch_aligned(int m, const __half* x, int8_t* y, __half* s, cudaStream_t stream) {
    if (m <= 4)
        launch_aligned<I, ClusterThreads, 8>(m, x, y, s, stream);
    else if (m <= 48)
        launch_aligned<I, ClusterThreads, 4>(m, x, y, s, stream);
    else
        launch_aligned<I, 256, 1>(m, x, y, s, stream);
}

void run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales) {
    const c10::cuda::CUDAGuard guard(X.device());
    cudaStream_t stream = c10::cuda::getDefaultCUDAStream(X.get_device()).stream();
    auto x = reinterpret_cast<const __half*>(X.data_ptr<at::Half>());
    auto y = codes.data_ptr<int8_t>();
    auto s = reinterpret_cast<__half*>(scales.data_ptr<at::Half>());
    const int64_t m = X.size(0);
    const int64_t i = X.size(1) / 2;

    if (m <= 65535) {
        switch (i) {
            case 8192: dispatch_aligned<8192, 128>(m, x, y, s, stream); return;
            case 11008: dispatch_aligned<11008, 192>(m, x, y, s, stream); return;
            case 14336: dispatch_aligned<14336, 224>(m, x, y, s, stream); return;
        }
    }
    unsigned b = static_cast<unsigned>(m < 65535 ? m : 65535);
    if (i <= 32)
        generic_kernel<32, true><<<b, 32, 0, stream>>>(x, y, s, m, i);
    else if (i <= 128)
        generic_kernel<128, true><<<b, 128, 0, stream>>>(x, y, s, m, i);
    else
        generic_kernel<256, false><<<b, 256, 0, stream>>>(x, y, s, m, i);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
