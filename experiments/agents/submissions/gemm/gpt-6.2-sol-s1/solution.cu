#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

using U = uint32_t;

struct Params {
    const int8_t* a;
    const int8_t* q;
    const int8_t* z;
    const int8_t* s;
    const __half* ns;
    const __half* ms;
    __half* y;
    int* partial;
    int m, n, k, splits;
};

struct Meta {
    U s[4], lo[4], hi[4];
};

__device__ __forceinline__ U load_word(const int8_t* p) {
    return __ldg(reinterpret_cast<const U*>(p));
}

__device__ __forceinline__ Meta load_meta(const int8_t* s, const int8_t* z) {
    U sw = load_word(s);
    U zw = load_word(z);
    Meta h;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        h.s[j] = (sw >> (8*j)) & 255u;
        U r = __byte_perm(zw, 0, 0x1111u*j);
        h.lo[j] = r & 0x7f7f7f7fu;
        h.hi[j] = r & 0x80808080u;
    }
    return h;
}

__device__ __forceinline__ U unpack(U q, const Meta& h, int j) {
    U v = ((q >> (4*(j/2))) & 0x0f0f0f0fu) * h.s[j];
    return ((v & 0x7f7f7f7fu) + h.lo[j]) ^ (v & 0x80808080u) ^ h.hi[j];
}

__device__ __forceinline__ __half scale_one(int v, float a, float b) {
    return __float2half_rn(__fmul_rn(__int2float_rn(v), __fmul_rn(a, b)));
}

__device__ __forceinline__ __half2 scale_pair(int v0, int v1, float a, float2 b) {
    float x = __fmul_rn(__int2float_rn(v0), __fmul_rn(a, b.x));
    float y = __fmul_rn(__int2float_rn(v1), __fmul_rn(a, b.y));
    return __floats2half2_rn(x, y);
}

template<int W>
__global__ __launch_bounds__(32*W) void gemv(Params p) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int w = lane >> 2;
    int t = lane & 3;
    int nb = blockIdx.x;
    int n0 = 32*nb;
    int acc[4] = {0, 0, 0, 0};
    const int8_t* qbase = p.q + nb*(16*p.k) + lane*16;
    #pragma unroll 1
    for (int g = warp; g < p.k/128; g += W) {
        int mi = g*p.n + n0 + 4*w;
        Meta h = load_meta(p.s + mi, p.z + mi);
        const int8_t* qa = qbase + g*2048;
        const int8_t* aa = p.a + g*128 + 4*t;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa + 512*c));
            U a0 = load_word(aa + 32*c);
            U a1 = load_word(aa + 32*c + 16);
            U q0[2] = {qv.x, qv.y};
            U q1[2] = {qv.z, qv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                U b0 = unpack(q0[j & 1], h, j);
                U b1 = unpack(q1[j & 1], h, j);
                acc[j] = __dp4a(static_cast<int>(a0), static_cast<int>(b0), acc[j]);
                acc[j] = __dp4a(static_cast<int>(a1), static_cast<int>(b1), acc[j]);
            }
        }
    }

    __shared__ int sums[W][32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int a = acc[j];
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        if (t == 0) sums[warp][8*j + w] = a;
    }
    __syncthreads();
    if (warp == 0) {
        int a = 0;
        #pragma unroll
        for (int i = 0; i < W; ++i) a += sums[i][lane];
        int n = n0 + lane;
        p.y[n] = scale_one(a, __half2float(p.ms[0]), __half2float(p.ns[n]));
    }
}

__device__ __forceinline__ void immaa(int (&d)[4], U a0, U a1, U a2, U a3, U b0, U b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int R, int W, bool FULL, bool SPLIT, int FIX_K>
__global__ __launch_bounds__(32*W) void gemm(Params p) {
    const int k = FIX_K == 0 ? p.k : FIX_K;
    const int lane = threadIdx.x & 31;
    const int w = lane >> 2;
    const int t = lane & 3;
    const int nb = blockIdx.x*W + (threadIdx.x >> 5);
    const int n0 = 32*nb;
    const int m0 = blockIdx.y*(16*R) + w;
    const int G = k/128;
    int gb = 0, ge = G;
    if constexpr (SPLIT) {
        gb = (blockIdx.z*G)/p.splits;
        ge = ((blockIdx.z+1)*G)/p.splits;
    }

    int acc[4][R][4] = {};
    const int8_t* abase = p.a + m0*k + 4*t;
    const int8_t* qbase = p.q + nb*(16*k) + lane*16;
    #pragma unroll 1
    for (int g = gb; g < ge; ++g) {
        int mi = g*p.n + n0 + 4*w;
        Meta h = load_meta(p.s + mi, p.z + mi);
        const int8_t* qa = qbase + g*2048;
        const int8_t* aa = abase + g*128;
        #pragma unroll 2
        for (int c = 0; c < 4; ++c) {
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa + 512*c));
            U aa0[R], aa1[R], aa2[R], aa3[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int8_t* ap = aa + (16*r)*k + 32*c;
                if (FULL || m0+16*r < p.m) {
                    aa0[r] = load_word(ap);
                    aa2[r] = load_word(ap + 16);
                } else {
                    aa0[r] = aa2[r] = 0;
                }
                if (FULL || m0+16*r+8 < p.m) {
                    aa1[r] = load_word(ap + 8*k);
                    aa3[r] = load_word(ap + 8*k + 16);
                } else {
                    aa1[r] = aa3[r] = 0;
                }
            }
            U q0[2] = {qv.x, qv.y};
            U q1[2] = {qv.z, qv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                U b0 = unpack(q0[j & 1], h, j);
                U b1 = unpack(q1[j & 1], h, j);
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    immaa(acc[j][r], aa0[r], aa1[r], aa2[r], aa3[r], b0, b1);
            }
        }
    }

    if constexpr (SPLIT) {
        int* sink = p.partial + blockIdx.z*p.m*p.n;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int m = m0 + 16*r;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int n = n0 + 8*j + 2*t;
                if (FULL || m < p.m)
                    *reinterpret_cast<int2*>(sink + m*p.n + n) =
                        make_int2(acc[j][r][0], acc[j][r][1]);
                if (FULL || m+8 < p.m)
                    *reinterpret_cast<int2*>(sink + (m+8)*p.n + n) =
                        make_int2(acc[j][r][2], acc[j][r][3]);
            }
        }
    } else {
        float2 ns[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            ns[j] = __half22float2(*reinterpret_cast<const __half2*>(p.ns + n0 + 8*j + 2*t));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int m = m0 + 16*r;
            if (FULL || m < p.m) {
                float a = __half2float(p.ms[m]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int n = n0 + 8*j + 2*t;
                    *reinterpret_cast<__half2*>(p.y + m*p.n + n) =
                        scale_pair(acc[j][r][0], acc[j][r][1], a, ns[j]);
                }
            }
            if (FULL || m+8 < p.m) {
                float a = __half2float(p.ms[m+8]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int n = n0 + 8*j + 2*t;
                    *reinterpret_cast<__half2*>(p.y + (m+8)*p.n + n) =
                        scale_pair(acc[j][r][2], acc[j][r][3], a, ns[j]);
                }
            }
        }
    }
}

template<int S>
__global__ void finish(Params p) {
    int m = blockIdx.y;
    int n = 512*blockIdx.x + 4*threadIdx.x;
    if (n >= p.n) return;
    int ld = p.m*p.n;
    const int* in = p.partial + m*p.n + n;
    int4 v = *reinterpret_cast<const int4*>(in);
    #pragma unroll
    for (int i = 1; i < S; ++i) {
        int4 a = *reinterpret_cast<const int4*>(in + i*ld);
        v.x += a.x;
        v.y += a.y;
        v.z += a.z;
        v.w += a.w;
    }
    float a = __half2float(p.ms[m]);
    const __half2* ns = reinterpret_cast<const __half2*>(p.ns + n);
    __half2* dst = reinterpret_cast<__half2*>(p.y + m*p.n + n);
    dst[0] = scale_pair(v.x, v.y, a, __half22float2(ns[0]));
    dst[1] = scale_pair(v.z, v.w, a, __half22float2(ns[1]));
}

template<int R, int W, bool FULL, bool SPLIT>
void launch_gemm(Params p, cudaStream_t stream) {
    dim3 grid(p.n/(32*W), (p.m+16*R-1)/(16*R), p.splits);
    if (p.k == 4096)
        gemm<R,W,FULL,SPLIT,4096><<<grid,32*W,0,stream>>>(p);
    else if (p.k == 14336)
        gemm<R,W,FULL,SPLIT,14336><<<grid,32*W,0,stream>>>(p);
    else
        gemm<R,W,FULL,SPLIT,0><<<grid,32*W,0,stream>>>(p);
}

template<int R, int W>
void dispatch_gemm(Params p, cudaStream_t stream) {
    bool full = p.m % (16*R) == 0;
    if (p.splits > 1) {
        if (full) launch_gemm<R,W,true,true>(p, stream);
        else launch_gemm<R,W,false,true>(p, stream);
    } else {
        if (full) launch_gemm<R,W,true,false>(p, stream);
        else launch_gemm<R,W,false,false>(p, stream);
    }
}

void run(torch::Tensor A, torch::Tensor qweight,
         torch::Tensor s2_zeros, torch::Tensor s2_scales,
         torch::Tensor s1_scales, torch::Tensor ascales, torch::Tensor Y) {
    auto default_stream = c10::cuda::getDefaultCUDAStream(A.get_device());
    c10::cuda::CUDAStreamGuard guard(default_stream);
    cudaStream_t stream = default_stream.stream();

    int m = A.size(0), n = qweight.size(0), k = A.size(1);
    Params p{A.data_ptr<int8_t>(), qweight.data_ptr<int8_t>(),
             s2_zeros.data_ptr<int8_t>(), s2_scales.data_ptr<int8_t>(),
             reinterpret_cast<const __half*>(s1_scales.data_ptr<at::Half>()),
             reinterpret_cast<const __half*>(ascales.data_ptr<at::Half>()),
             reinterpret_cast<__half*>(Y.data_ptr<at::Half>()),
             nullptr, m, n, k, 1};
    if (m == 1) {
        if (k >= 2048) gemv<16><<<n/32,512,0,stream>>>(p);
        else if (k >= 1024) gemv<8><<<n/32,256,0,stream>>>(p);
        else gemv<4><<<n/32,128,0,stream>>>(p);
        return;
    }

    int r = m <= 16 ? 1 : m <= 48 ? 2 : 4;
    int w = n % 128 == 0 ? 4 : 2;
    int tiles = ((m+16*r-1)/(16*r))*(n/(32*w));
    if (m <= 64) {
        while (p.splits < 8 && tiles*p.splits < 320 &&
               k/128 >= 4*p.splits)
            p.splits *= 2;
    } else if (tiles < 260 && k >= 1024) {
        p.splits = 2;
    }

    torch::Tensor partial;
    if (p.splits > 1) {
        partial = torch::empty({p.splits, m, n}, A.options().dtype(torch::kInt32));
        p.partial = partial.data_ptr<int>();
    }

    if (w == 4) {
        if (r == 1) dispatch_gemm<1,4>(p, stream);
        else if (r == 2) dispatch_gemm<2,4>(p, stream);
        else dispatch_gemm<4,4>(p, stream);
    } else {
        if (r == 1) dispatch_gemm<1,2>(p, stream);
        else if (r == 2) dispatch_gemm<2,2>(p, stream);
        else dispatch_gemm<4,2>(p, stream);
    }

    if (p.splits > 1) {
        dim3 grid((n+511)/512, m);
        if (p.splits == 2) finish<2><<<grid,128,0,stream>>>(p);
        else if (p.splits == 4) finish<4><<<grid,128,0,stream>>>(p);
        else finish<8><<<grid,128,0,stream>>>(p);
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
