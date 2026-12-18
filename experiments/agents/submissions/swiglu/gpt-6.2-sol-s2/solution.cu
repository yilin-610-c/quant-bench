#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ float half_float(unsigned x) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(x)));
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float silu(float g) {
    float e;
    const float t = __fmul_rn(g, -1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    return __fmul_rn(g, rcp_approx(__fadd_rn(1.f, e)));
}

__device__ __forceinline__ unsigned product2(unsigned g, unsigned u) {
    const float lo = silu(half_float(g));
    const float hi = silu(half_float(g >> 16));
    unsigned v;
    asm("{ .reg .b32 h;"
        " cvt.rn.f16x2.f32 h, %2, %1;"
        " mul.rn.f16x2 %0, h, %3; }"
        : "=r"(v) : "f"(lo), "f"(hi), "r"(u));
    return v;
}

__device__ __forceinline__ unsigned max2(unsigned a, unsigned b) {
    unsigned r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ float multiplier(float peak) {
    const float r = rcp_approx(peak);
    const float q = __fmul_rn(127.f, r);
    return __fmaf_rn(__fmaf_rn(-peak, q, 127.f), r, q);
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
    const unsigned hi = pack2(quant(half_float(b), d),
                              quant(half_float(b >> 16), d), 0);
    return pack2(quant(half_float(a), d), quant(half_float(a >> 16), d), hi);
}

__device__ __forceinline__ uint4 load8(const __half* p) {
    uint4 v;
    asm("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template<int W, int C>
__device__ __forceinline__ unsigned reduce_peak(
        unsigned p, unsigned* warp_peaks, unsigned* cta_peak) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    p = __reduce_max_sync(0xffffffffu, p);
    if constexpr (W == 1 && C == 1) {
        return p;
    } else {
        if (lane == 0) warp_peaks[warp] = p;
        __syncthreads();
        if constexpr (C == 1) {
            return __reduce_max_sync(0xffffffffu, lane < W ? warp_peaks[lane] : 0u);
        } else {
            if (warp == 0) {
                unsigned q = __reduce_max_sync(0xffffffffu, lane < W ? warp_peaks[lane] : 0u);
                if (lane == 0) *cta_peak = q;
            }
            const auto cluster = cg::this_cluster();
            cluster.sync();
            unsigned q = 0;
            if (lane < C) q = *cluster.map_shared_rank(cta_peak, lane);
            return __reduce_max_sync(0xffffffffu, q);
        }
    }
}

template<int I, int T, int C>
__device__ __forceinline__ void aligned_body(
        const __half* __restrict__ x, int8_t* __restrict__ y,
        __half* __restrict__ scales, unsigned* warp_peaks, unsigned* cta_peak) {
    constexpr int Part = I / C;
    constexpr int Step = T * 8;
    constexpr int K = (Part + Step - 1) / Step;
    static_assert(Part % 8 == 0);
    const unsigned row = blockIdx.x / C;
    const unsigned rank = blockIdx.x % C;
    const unsigned first = rank * Part;
    const unsigned thread_col = threadIdx.x * 8;
    const __half* g = x + static_cast<int64_t>(row) * (2 * I) + first;
    const __half* u = g + I;
    int8_t* dest = y + static_cast<int64_t>(row) * I + first;

    uint4 values[K];
    unsigned p = 0;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const unsigned i = thread_col + k * Step;
        if ((k + 1) * Step <= Part || i < Part) {
            const uint4 gi = load8(g + i);
            const uint4 ui = load8(u + i);
            uint4 v;
            v.x = product2(gi.x, ui.x);
            v.y = product2(gi.y, ui.y);
            v.z = product2(gi.z, ui.z);
            v.w = product2(gi.w, ui.w);
            values[k] = v;
            constexpr unsigned A = 0x7fff7fffu;
            p = max2(p, max2(max2(v.x & A, v.y & A), max2(v.z & A, v.w & A)));
        }
    }

    const float peak = half_float(reduce_peak<T / 32, C>(
        max(p & 0xffffu, p >> 16), warp_peaks, cta_peak));
    if ((rank | threadIdx.x) == 0)
        scales[row] = __float2half_rn(__fmul_rn(peak, 1.f / 127.f));
    const float d = multiplier(peak);

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const unsigned i = thread_col + k * Step;
        if ((k + 1) * Step <= Part || i < Part) {
            const uint4 v = values[k];
            *reinterpret_cast<uint2*>(dest + i) =
                make_uint2(pack4(v.x, v.y, d), pack4(v.z, v.w, d));
        }
    }
    if constexpr (C > 1) cg::this_cluster().sync();
}

template<int I, int T>
__global__ __launch_bounds__(T) void aligned_cta(
        const __half* x, int8_t* y, __half* s) {
    __shared__ unsigned warp_peaks[T / 32];
    aligned_body<I, T, 1>(x, y, s, warp_peaks, nullptr);
}

template<int I, int T, int C>
__global__ __launch_bounds__(T) __cluster_dims__(C, 1, 1) void aligned_cluster(
        const __half* x, int8_t* y, __half* s) {
    __shared__ unsigned warp_peaks[T / 32];
    __shared__ unsigned cta_peak;
    aligned_body<I, T, C>(x, y, s, warp_peaks, &cta_peak);
}

__device__ __forceinline__ unsigned scalar_product(__half g, __half u) {
    const __half h = __float2half_rn(silu(__half2float(g)));
    return __half_as_ushort(__hmul(h, u));
}

template<int T, bool Single>
__global__ __launch_bounds__(T) void generic(
        const __half* __restrict__ x, int8_t* __restrict__ y,
        __half* __restrict__ s, int64_t rows, int64_t width) {
    __shared__ unsigned warp_peaks[T / 32];
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const __half* g = x + row * (2 * width);
        const __half* u = g + width;
        int8_t* dest = y + row * width;
        unsigned p = 0;
        unsigned v = 0;
        if constexpr (Single) {
            if (threadIdx.x < width) v = scalar_product(g[threadIdx.x], u[threadIdx.x]);
            p = v & 0x7fffu;
        } else {
            for (int64_t i = threadIdx.x; i < width; i += T)
                p = max(p, scalar_product(g[i], u[i]) & 0x7fffu);
        }
        const float peak = half_float(reduce_peak<T / 32, 1>(p, warp_peaks, nullptr));
        if (threadIdx.x == 0)
            s[row] = __float2half_rn(__fmul_rn(peak, 1.f / 127.f));
        const float d = multiplier(peak);
        if constexpr (Single) {
            if (threadIdx.x < width)
                dest[threadIdx.x] = static_cast<int8_t>(quant(half_float(v), d));
        } else {
            for (int64_t i = threadIdx.x; i < width; i += T)
                dest[i] = static_cast<int8_t>(quant(half_float(scalar_product(g[i], u[i])), d));
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template<int I, int T>
inline void launch_aligned(unsigned m, const __half* x, int8_t* y, __half* s) {
    if (m <= 4)
        aligned_cluster<I, T, 8><<<m * 8, T>>>(x, y, s);
    else if (m <= 48)
        aligned_cluster<I, T, 4><<<m * 4, T>>>(x, y, s);
    else
        aligned_cta<I, 256><<<m, 256>>>(x, y, s);
}

inline void dispatch(const at::Tensor& X, const at::Tensor& Y, const at::Tensor& S) {
    const auto* x = static_cast<const __half*>(X.const_data_ptr());
    auto* y = static_cast<int8_t*>(Y.data_ptr());
    auto* s = static_cast<__half*>(S.data_ptr());
    const int64_t m = X.size(0);
    const int64_t i = X.size(1) / 2;
    if (m <= 65535) {
        switch (i) {
            case 8192: launch_aligned<8192, 128>(m, x, y, s); return;
            case 11008: launch_aligned<11008, 192>(m, x, y, s); return;
            case 14336: launch_aligned<14336, 224>(m, x, y, s); return;
        }
    }
    const unsigned blocks = m <= 65535 ? static_cast<unsigned>(m) : 65535u;
    if (i <= 32)
        generic<32, true><<<blocks, 32>>>(x, y, s, m, i);
    else if (i <= 128)
        generic<128, true><<<blocks, 128>>>(x, y, s, m, i);
    else
        generic<256, false><<<blocks, 256>>>(x, y, s, m, i);
}

PyObject* run_fast(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3 || !THPVariable_Check(args[0]) ||
        !THPVariable_Check(args[1]) || !THPVariable_Check(args[2])) {
        PyErr_SetString(PyExc_TypeError, "run expects X, codes, scales tensors");
        return nullptr;
    }
    try {
        const auto& x = THPVariable_Unpack(args[0]);
        const auto& y = THPVariable_Unpack(args[1]);
        const auto& s = THPVariable_Unpack(args[2]);
        int current;
        C10_CUDA_CHECK(cudaGetDevice(&current));
        if (current == x.get_device()) {
            dispatch(x, y, s);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            const c10::cuda::CUDAGuard guard(x.device());
            dispatch(x, y, s);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

PyMethodDef run_def = {
    "run", reinterpret_cast<PyCFunction>(run_fast), METH_FASTCALL, nullptr
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    PyObject* fn = PyCFunction_NewEx(&run_def, nullptr, nullptr);
    if (!fn) throw pybind11::error_already_set();
    m.add_object("run", pybind11::reinterpret_steal<pybind11::object>(fn));
}
