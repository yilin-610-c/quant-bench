#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float swiglu_value(
    const __half* x, int64_t row_base, int64_t i, int64_t width) {
    float g = __half2float(x[row_base + i]);
    float u = __half2float(x[row_base + width + i]);
    float h = __fdividef(g, 1.0f + __expf(-g));
    h = __half2float(__float2half_rn(h));
    return __half2float(__float2half_rn(__fmul_rn(h, u)));
}

template <bool CACHE_VALUES>
__global__ void quantize_kernel(
    const __half* __restrict__ x,
    int8_t* __restrict__ codes,
    __half* __restrict__ scales,
    int64_t width) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int64_t row = blockIdx.x;
    const int64_t base = row * (2 * width);

    extern __shared__ __half values[];
    __shared__ float warp_max[32];
    __shared__ float multiplier;

    float local_max = 0.0f;
    for (int64_t i = tid; i < width; i += blockDim.x) {
        float v = swiglu_value(x, base, i, width);
        if (CACHE_VALUES) {
            values[i] = __float2half_rn(v);
        }
        local_max = fmaxf(local_max, fabsf(v));
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float peak = lane < warps ? warp_max[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, offset));
        }
        if (lane == 0) {
            scales[row] = __float2half_rn(__fdiv_rn(peak, 127.0f));
            multiplier = __fdiv_rn(127.0f, peak);
        }
    }
    __syncthreads();

    float d = multiplier;
    for (int64_t i = tid; i < width; i += blockDim.x) {
        float v;
        if (CACHE_VALUES) {
            v = __half2float(values[i]);
        } else {
            v = swiglu_value(x, base, i, width);
        }
        int q = __float2int_rn(__fmul_rn(v, d));
        q = max(-128, min(127, q));
        codes[row * width + i] = static_cast<int8_t>(q);
    }
}

void run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales) {
    c10::cuda::CUDAGuard guard(X.device());
    const int64_t rows = X.size(0);
    const int64_t width = X.size(1) / 2;
    const auto stream = c10::cuda::getDefaultCUDAStream(X.get_device()).stream();

    const __half* x = reinterpret_cast<const __half*>(X.data_ptr<at::Half>());
    auto* c = reinterpret_cast<int8_t*>(codes.data_ptr<int8_t>());
    auto* s = reinterpret_cast<__half*>(scales.data_ptr<at::Half>());

    int threads = rows == 1 && width >= 4096 ? 1024 : 256;
    if (width <= 16384) {
        quantize_kernel<true><<<static_cast<unsigned int>(rows), threads,
                                width * sizeof(__half), stream>>>(x, c, s, width);
    } else {
        quantize_kernel<false><<<static_cast<unsigned int>(rows), threads,
                                 0, stream>>>(x, c, s, width);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
