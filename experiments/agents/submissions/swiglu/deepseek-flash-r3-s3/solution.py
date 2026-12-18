import torch
from torch.utils.cpp_extension import load_inline

_cpp_src = r"""
#include <torch/extension.h>
void swiglu_quant_run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <unordered_map>

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float warp_max[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    if (lane == 0) warp_max[warp] = val;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float v = (lane < nwarps) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();
    return warp_max[0];
}

__device__ __forceinline__ __half2 compute_middle_half2(__half2 gh, __half2 uh) {
    const float2 gf = __half22float2(gh);
    const float2 uf = __half22float2(uh);
    const float e0 = __expf(-gf.x);
    const float e1 = __expf(-gf.y);
    const __half2 sh = __floats2half2_rn(
        __fdividef(gf.x, 1.0f + e0),
        __fdividef(gf.y, 1.0f + e1)
    );
    const float2 shf = __half22float2(sh);
    return __floats2half2_rn(shf.x * uf.x, shf.y * uf.y);
}

__device__ __forceinline__ __half compute_middle_half(__half gh, __half uh) {
    const float g = __half2float(gh);
    const float e = __expf(-g);
    const float s = __fdividef(g, 1.0f + e);
    const __half sh = __float2half_rn(s);
    const float u = __half2float(uh);
    return __float2half_rn(__half2float(sh) * u);
}

template<int ITERS>
__global__ void vec_kernel(const __half* __restrict__ X,
                           int8_t* __restrict__ codes,
                           __half* __restrict__ scales,
                           int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const __half* gate = X + (size_t)m * (size_t)(2 * I);
    const __half* up = gate + I;
    __half2 reg[ITERS * 4];
    float mx = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int base = (it * stride + tid) * 8;
        if (base < I) {
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + base));
            const uint4 uv = __ldg(reinterpret_cast<const uint4*>(up + base));
            const __half2* gp = reinterpret_cast<const __half2*>(&gv);
            const __half2* up2 = reinterpret_cast<const __half2*>(&uv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 v = compute_middle_half2(gp[j], up2[j]);
                reg[it * 4 + j] = v;
                const float2 f = __half22float2(v);
                mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
    const float peak = block_reduce_max(mx);
    if (tid == 0) scales[m] = __float2half_rn(peak / 127.0f);
    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int base = (it * stride + tid) * 8;
        if (base < I) {
            uint32_t w0 = 0, w1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(reg[it * 4 + j]);
                int c0 = __float2int_rn(f.x * d);
                int c1 = __float2int_rn(f.y * d);
                c0 = c0 < -128 ? -128 : (c0 > 127 ? 127 : c0);
                c1 = c1 < -128 ? -128 : (c1 > 127 ? 127 : c1);
                const uint32_t pair = ((uint32_t)(uint8_t)c0) | (((uint32_t)(uint8_t)c1) << 8);
                if (j < 2) w0 |= pair << (j * 16);
                else w1 |= pair << ((j - 2) * 16);
            }
            *reinterpret_cast<uint2*>(out + base) = make_uint2(w0, w1);
        }
    }
}

__global__ void recompute_kernel(const __half* __restrict__ X,
                                 int8_t* __restrict__ codes,
                                 __half* __restrict__ scales,
                                 int I) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const __half* gate = X + (size_t)m * (size_t)(2 * I);
    const __half* up = gate + I;
    float local_max = 0.0f;
    for (int i = tid; i < I; i += nthreads) {
        const __half vh = compute_middle_half(gate[i], up[i]);
        local_max = fmaxf(local_max, fabsf(__half2float(vh)));
    }
    const float peak = block_reduce_max(local_max);
    if (tid == 0) scales[m] = __float2half_rn(peak / 127.0f);
    const float d = (peak > 0.0f) ? (127.0f / peak) : 0.0f;
    int8_t* out = codes + (size_t)m * (size_t)I;
    for (int i = tid; i < I; i += nthreads) {
        const __half vh = compute_middle_half(gate[i], up[i]);
        int c = __float2int_rn(__half2float(vh) * d);
        c = c < -128 ? -128 : (c > 127 ? 127 : c);
        out[i] = (int8_t)c;
    }
}

struct GraphState {
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t node = nullptr;
    const void* kernel_ptr = nullptr;
    void* args[4];
    const __half* x = nullptr;
    int8_t* c = nullptr;
    __half* s = nullptr;
    int I_val = 0;
    int M = 0, I = 0;
    int grid = 0, block = 0, smem = 0;
    int iters = 0;
    bool have_graph = false;
};

static std::unordered_map<uint64_t, GraphState> g_cache;

static void direct_launch(GraphState& st, const __half* x, int8_t* c, __half* s,
                          cudaStream_t stream) {
    if (st.iters == 0) {
        recompute_kernel<<<st.grid, st.block, 0, stream>>>(x, c, s, st.I);
    } else if (st.iters == 1) {
        vec_kernel<1><<<st.grid, st.block, 0, stream>>>(x, c, s, st.I);
    } else if (st.iters == 2) {
        vec_kernel<2><<<st.grid, st.block, 0, stream>>>(x, c, s, st.I);
    } else if (st.iters == 3) {
        vec_kernel<3><<<st.grid, st.block, 0, stream>>>(x, c, s, st.I);
    } else {
        vec_kernel<4><<<st.grid, st.block, 0, stream>>>(x, c, s, st.I);
    }
}

static void build_graph(GraphState& st, int M, int I) {
    st.M = M; st.I = I;
    st.x = nullptr; st.c = nullptr; st.s = nullptr;
    st.I_val = I;
    st.args[0] = (void*)&st.x;
    st.args[1] = (void*)&st.c;
    st.args[2] = (void*)&st.s;
    st.args[3] = (void*)&st.I_val;
    st.grid = M;

    const bool vec_ok = ((I & 7) == 0) && (I >= 8);
    if (vec_ok) {
        int block = 1024;
        int iters = (I + block * 8 - 1) / (block * 8);
        if (iters <= 0) iters = 1;
        if (iters > 4) iters = 4;
        st.block = block;
        st.smem = 0;
        st.iters = iters;
        st.kernel_ptr = (iters == 1) ? (const void*)vec_kernel<1>
                      : (iters == 2) ? (const void*)vec_kernel<2>
                      : (iters == 3) ? (const void*)vec_kernel<3>
                                     : (const void*)vec_kernel<4>;
    } else {
        int block = 512;
        if (I < 512) block = 256;
        if (I < 256) block = 128;
        if (I < 128) block = 64;
        if (I < 64) block = 32;
        st.block = block;
        st.smem = 0;
        st.iters = 0;
        st.kernel_ptr = (const void*)recompute_kernel;
    }

    cudaGraph_t graph = nullptr;
    if (cudaGraphCreate(&graph, 0) != cudaSuccess) return;

    cudaKernelNodeParams p = {};
    p.func = const_cast<void*>(st.kernel_ptr);
    p.gridDim = dim3(st.grid, 1, 1);
    p.blockDim = dim3(st.block, 1, 1);
    p.sharedMemBytes = st.smem;
    p.kernelParams = st.args;
    p.extra = nullptr;

    if (cudaGraphAddKernelNode(&st.node, graph, nullptr, 0, &p) != cudaSuccess) {
        cudaGraphDestroy(graph);
        return;
    }
    if (cudaGraphInstantiate(&st.exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        return;
    }
    cudaGraphDestroy(graph);
    st.have_graph = true;
}

void swiglu_quant_run(torch::Tensor X, torch::Tensor codes, torch::Tensor scales) {
    const int M = (int)X.size(0);
    const int I = (int)(X.size(1) >> 1);
    if (M == 0 || I == 0) return;

    const __half* xp = (const __half*)X.data_ptr();
    int8_t* cp = (int8_t*)codes.data_ptr();
    __half* sp = (__half*)scales.data_ptr();

    const uint64_t key = ((uint64_t)(uint32_t)M << 32) | (uint32_t)I;
    auto it = g_cache.find(key);
    if (it == g_cache.end()) {
        GraphState st = {};
        build_graph(st, M, I);
        g_cache.emplace(key, std::move(st));
        it = g_cache.find(key);
    }
    GraphState& st = it->second;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (!st.have_graph) {
        direct_launch(st, xp, cp, sp, stream);
        return;
    }

    if (st.x != xp || st.c != cp || st.s != sp) {
        st.x = xp; st.c = cp; st.s = sp;
        cudaKernelNodeParams p = {};
        p.func = const_cast<void*>(st.kernel_ptr);
        p.gridDim = dim3(st.grid, 1, 1);
        p.blockDim = dim3(st.block, 1, 1);
        p.sharedMemBytes = st.smem;
        p.kernelParams = st.args;
        p.extra = nullptr;
        cudaGraphExecKernelNodeSetParams(st.exec, st.node, &p);
    }
    cudaGraphLaunch(st.exec, stream);
}
"""

_module = load_inline(
    name="swiglu_quant_v3",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["swiglu_quant_run"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def run(X, codes, scales):
    _module.swiglu_quant_run(X, codes, scales)
