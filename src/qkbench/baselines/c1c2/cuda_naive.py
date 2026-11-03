"""Naive but contract-exact CUDA C++ solution for C1/C2 (smoke test for the CUDA C++ path).

One block per row quantizes X with correctly rounded division (__fdiv_rn) and
round-half-even (rintf); one thread per output computes the exact integer dot
product in int64 and applies the outer scales in float64 before rounding to float32.
"""
import torch
from torch.utils.cpp_extension import load_inline

_CUDA = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

__global__ void qk_quant_kernel(const __half* X, signed char* A, float* sA, int K) {
    extern __shared__ float red[];
    const long row = blockIdx.x;
    float mx = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) mx = fmaxf(mx, fabsf(__half2float(X[row * K + k])));
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    const float a = red[0];
    const float scale = (a == 0.f) ? 1.f : __fdiv_rn(a, 127.f);
    if (threadIdx.x == 0) sA[row] = scale;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float q = (a == 0.f) ? 0.f : rintf(__fdiv_rn(__half2float(X[row * K + k]), scale));
        A[row * K + k] = (signed char)fminf(127.f, fmaxf(-127.f, q));
    }
}

__global__ void qk_dot_kernel(const unsigned char* qW, const unsigned char* b, const unsigned char* z,
                              const float* sW, const signed char* A, const float* sA, float* Y,
                              int M, int N, int K) {
    const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= (long)M * N) return;
    const long m = idx / N, n = idx % N, H = K / 128;
    long long acc = 0;
    for (int k = 0; k < K; ++k) {
        const int byte = qW[n * (K / 2) + k / 2];
        const int q = (k & 1) ? (byte >> 4) : (byte & 15);
        const int g = k / 128;
        const int r = (int)b[n * H + g] * (q - (int)z[n * H + g]);
        acc += (long long)A[m * K + k] * r;
    }
    Y[idx] = (float)(((double)acc * (double)sA[m]) * (double)sW[n]);
}

void quantize(torch::Tensor X, torch::Tensor A, torch::Tensor sA) {
    const int M = X.size(0), K = X.size(1), threads = 256;
    qk_quant_kernel<<<M, threads, threads * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(X.data_ptr<at::Half>()), A.data_ptr<int8_t>(), sA.data_ptr<float>(), K);
}

void dot(torch::Tensor qW, torch::Tensor b, torch::Tensor z, torch::Tensor sW,
         torch::Tensor A, torch::Tensor sA, torch::Tensor Y) {
    const int M = Y.size(0), N = Y.size(1), K = A.size(1), threads = 256;
    const long total = (long)M * N;
    qk_dot_kernel<<<(total + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        qW.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), z.data_ptr<uint8_t>(), sW.data_ptr<float>(),
        A.data_ptr<int8_t>(), sA.data_ptr<float>(), Y.data_ptr<float>(), M, N, K);
}
'''

_CPP = '''
void quantize(torch::Tensor X, torch::Tensor A, torch::Tensor sA);
void dot(torch::Tensor qW, torch::Tensor b, torch::Tensor z, torch::Tensor sW,
         torch::Tensor A, torch::Tensor sA, torch::Tensor Y);
'''


def prepare(weights, static_spec):
    ext = load_inline('qk_cuda_naive', cpp_sources=_CPP, cuda_sources=_CUDA, functions=['quantize', 'dot'])
    m, k = static_spec['M'], static_spec['K']
    device = weights['qW'].device
    return dict(ext=ext, w=weights, task=static_spec['task_id'],
                A=torch.empty((m, k), dtype=torch.int8, device=device),
                sA=torch.empty((m,), dtype=torch.float32, device=device))


def run(ctx, inputs, out):
    w = ctx['w']
    if ctx['task'] == 'c2':
        ctx['ext'].quantize(inputs['X'], ctx['A'], ctx['sA'])
        a, sa = ctx['A'], ctx['sA']
    else:
        a, sa = inputs['A'], inputs['sA']
    ctx['ext'].dot(w['qW'], w['b'], w['z'], w['sW'], a, sa, out)


def release(ctx):
    pass
