#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {
using U = uint32_t;
using D = unsigned long long;

struct Params {
    const int8_t *a, *q, *z, *s;
    const __half *ns, *ms;
    __half* y;
    int* partial;
    int m, n, k, splits;
};

struct Meta {
    U s[4], lo[4], hi[4];
};

__device__ __forceinline__ U word(const int8_t* p) {
    return __ldg(reinterpret_cast<const U*>(p));
}

__device__ __forceinline__ Meta meta(const int8_t* s, const int8_t* z) {
    U sw = word(s), zw = word(z);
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

__device__ __forceinline__ __half2 scaled(int x, int y, float a, float2 b) {
    return __floats2half2_rn(
        __fmul_rn(__int2float_rn(x), __fmul_rn(a,b.x)),
        __fmul_rn(__int2float_rn(y), __fmul_rn(a,b.y)));
}

template<int W>
__global__ __launch_bounds__(32*W) void gemv(Params p) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int w = lane >> 2, t = lane & 3;
    int nb = blockIdx.x, n0 = 32*nb;
    int acc[4] = {};
    const int8_t* qbase = p.q + nb*(16*p.k) + lane*16;
    #pragma unroll 1
    for (int g = warp; g < p.k/128; g += W) {
        int mi = g*p.n + n0 + 4*w;
        Meta h = meta(p.s + mi, p.z + mi);
        const int8_t* qa = qbase + g*2048;
        const int8_t* aa = p.a + g*128 + 4*t;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa + 512*c));
            U a0 = word(aa + 32*c), a1 = word(aa + 32*c + 16);
            U q0[2] = {qv.x, qv.y}, q1[2] = {qv.z, qv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __dp4a(int(a0), int(unpack(q0[j&1], h, j)), acc[j]);
                acc[j] = __dp4a(int(a1), int(unpack(q1[j&1], h, j)), acc[j]);
            }
        }
    }
    __shared__ int sums[W][32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int a = acc[j];
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        if (t == 0) sums[warp][8*j+w] = a;
    }
    __syncthreads();
    if (warp == 0) {
        int a = 0;
        #pragma unroll
        for (int i = 0; i < W; ++i) a += sums[i][lane];
        int n = n0 + lane;
        float gain = __fmul_rn(__half2float(p.ms[0]), __half2float(p.ns[n]));
        p.y[n] = __float2half_rn(__fmul_rn(__int2float_rn(a), gain));
    }
}

__device__ __forceinline__ void warp_mma(int (&d)[4], U a0, U a1, U a2, U a3, U b0, U b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ __launch_bounds__(64) void tail_gemm(Params p) {
    int lane = threadIdx.x & 31, w = lane >> 2, t = lane & 3;
    int nb = 2*blockIdx.x + (threadIdx.x >> 5);
    int n0 = 32*nb, m0 = 16*blockIdx.y+w;
    int acc[4][4] = {};
    const int8_t* qb = p.q + nb*(16*p.k) + lane*16;
    const int8_t* ab = p.a + m0*p.k + 4*t;
    bool v0 = m0 < p.m, v1 = m0+8 < p.m;
    #pragma unroll 1
    for (int g = 0; g < p.k/128; ++g) {
        int mi = g*p.n+n0+4*w;
        Meta h = meta(p.s+mi,p.z+mi);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(qb+g*2048+512*c));
            const int8_t* a = ab+128*g+32*c;
            U a0 = v0 ? word(a) : 0, a2 = v0 ? word(a+16) : 0;
            U a1 = v1 ? word(a+8*p.k) : 0, a3 = v1 ? word(a+8*p.k+16) : 0;
            U q0[2] = {qv.x,qv.y}, q1[2] = {qv.z,qv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                warp_mma(acc[j],a0,a1,a2,a3,unpack(q0[j&1],h,j),unpack(q1[j&1],h,j));
        }
    }
    float a0 = v0 ? __half2float(p.ms[m0]) : 0.0f;
    float a1 = v1 ? __half2float(p.ms[m0+8]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int n = n0+8*j+2*t;
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(p.ns+n));
        if (v0) *reinterpret_cast<__half2*>(p.y+m0*p.n+n) =
            scaled(acc[j][0],acc[j][1],a0,b);
        if (v1) *reinterpret_cast<__half2*>(p.y+(m0+8)*p.n+n) =
            scaled(acc[j][2],acc[j][3],a1,b);
    }
}

__device__ __forceinline__ D descriptor(const void* p) {
    U a = static_cast<U>(__cvta_generic_to_shared(p));
    return D((a & 0x3ffffu) >> 4) | (D(8) << 16) | (D(64) << 32);
}

#define OUT16 \
    [r0] "+r"(r[0]), [r1] "+r"(r[1]), [r2] "+r"(r[2]), [r3] "+r"(r[3]), \
    [r4] "+r"(r[4]), [r5] "+r"(r[5]), [r6] "+r"(r[6]), [r7] "+r"(r[7]), \
    [r8] "+r"(r[8]), [r9] "+r"(r[9]), [r10] "+r"(r[10]), [r11] "+r"(r[11]), \
    [r12] "+r"(r[12]), [r13] "+r"(r[13]), [r14] "+r"(r[14]), [r15] "+r"(r[15])
#define OUT32 \
    OUT16, \
    [r16] "+r"(r[16]), [r17] "+r"(r[17]), [r18] "+r"(r[18]), [r19] "+r"(r[19]), \
    [r20] "+r"(r[20]), [r21] "+r"(r[21]), [r22] "+r"(r[22]), [r23] "+r"(r[23]), \
    [r24] "+r"(r[24]), [r25] "+r"(r[25]), [r26] "+r"(r[26]), [r27] "+r"(r[27]), \
    [r28] "+r"(r[28]), [r29] "+r"(r[29]), [r30] "+r"(r[30]), [r31] "+r"(r[31])
#define REGS16 \
    "%[r0],%[r1],%[r2],%[r3],%[r4],%[r5],%[r6],%[r7]," \
    "%[r8],%[r9],%[r10],%[r11],%[r12],%[r13],%[r14],%[r15]"
#define REGS32 \
    REGS16 ",%[r16],%[r17],%[r18],%[r19],%[r20],%[r21],%[r22],%[r23]," \
    "%[r24],%[r25],%[r26],%[r27],%[r28],%[r29],%[r30],%[r31]"
#define ISSUE_GROUP(OP) \
    "{ .reg .pred yes; .reg .b64 aa, bb;\n" \
    "setp.eq.u32 yes, 0, 0;\n" \
    "wgmma.fence.sync.aligned;\n" \
    OP "%[ad], %[bd], yes;\n" \
    "add.u64 aa, %[ad], 16; add.u64 bb, %[bd], 16;\n" \
    OP "aa, bb, yes;\n" \
    "add.u64 aa, aa, 16; add.u64 bb, bb, 16;\n" \
    OP "aa, bb, yes;\n" \
    "add.u64 aa, aa, 16; add.u64 bb, bb, 16;\n" \
    OP "aa, bb, yes;\n" \
    "wgmma.commit_group.sync.aligned;\n }"

template<int C>
__device__ __forceinline__ void group_mma(int (&r)[C/2], D a, D b) {
    if constexpr (C == 32) {
        asm volatile(
            ISSUE_GROUP("wgmma.mma_async.sync.aligned.m64n32k32.s32.s8.s8 {" REGS16 "}, ")
            : OUT16 : [ad] "l"(a), [bd] "l"(b) : "memory");
    } else {
        asm volatile(
            ISSUE_GROUP("wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {" REGS32 "}, ")
            : OUT32 : [ad] "l"(a), [bd] "l"(b) : "memory");
    }
}

#undef OUT16
#undef OUT32
#undef REGS16
#undef REGS32
#undef ISSUE_GROUP

__device__ __forceinline__ void copy16(void* to, const void* from) {
    U address = static_cast<U>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(from) : "memory");
}

template<int MROWS, int FIX_K>
__device__ __forceinline__ void stage(const Params& p, int k, int m0, int n0, int g,
                                      int8_t* ash, int8_t* bsh) {
    const int tid = threadIdx.x;
    const int l = tid & 31, warp = tid >> 5;
    const int nb = warp >> 1;
    const int w = l >> 2, t = l & 3;

    #pragma unroll
    for (int i = 0; i < MROWS/16; ++i) {
        int row = (tid >> 3) + 16*i;
        int chunk = tid & 7;
        copy16(ash + (row >> 3)*1024 + chunk*128 + (row & 7)*16,
               p.a + (m0 + row)*k + g*128 + 16*chunk);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    int mi = g*p.n + n0 + nb*32 + 4*w;
    Meta h = meta(p.s+mi,p.z+mi);
    const int8_t* q = p.q + (n0/32+nb)*(16*k) + g*2048 +
                      (warp&1)*512 + 16*l;
    uint4 qv0 = __ldg(reinterpret_cast<const uint4*>(q));
    uint4 qv1 = __ldg(reinterpret_cast<const uint4*>(q+1024));
    int8_t* b = bsh + nb*4096 + (warp&1)*256 + w*16 + t*4;
    U u0[2] = {qv0.x,qv0.y}, u1[2] = {qv0.z,qv0.w};
    U u2[2] = {qv1.x,qv1.y}, u3[2] = {qv1.z,qv1.w};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        U* dst = reinterpret_cast<U*>(b+1024*j);
        dst[0]   = unpack(u0[j&1],h,j);
        dst[32]  = unpack(u1[j&1],h,j);
        dst[128] = unpack(u2[j&1],h,j);
        dst[160] = unpack(u3[j&1],h,j);
    }
}

__device__ __forceinline__ void stage_wait() {
    asm volatile("cp.async.wait_group 0;\n"
                 "fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
}

template<bool TRANS, bool SPLIT, int FIX_K>
__global__ __launch_bounds__(128) void packed_gemm(Params p) {
    constexpr int MROWS = TRANS ? 32 : 64;
    constexpr int ABYTES = MROWS*128;
    constexpr int BBYTES = 64*128;
    constexpr int STAGE = ABYTES+BBYTES;
    __shared__ __align__(128) int8_t buffer[2*STAGE];
    const int k = FIX_K ? FIX_K : p.k;
    int m0, n0;
    if constexpr (TRANS) {
        m0 = 0;
        n0 = blockIdx.x*64;
    } else {
        m0 = blockIdx.x*64;
        n0 = blockIdx.y*64;
    }

    int g0 = 0, g1 = k/128;
    if constexpr (SPLIT) {
        g0 = blockIdx.z*(k/128)/p.splits;
        g1 = (blockIdx.z+1)*(k/128)/p.splits;
    }

    int r[MROWS/2] = {};
    stage<MROWS,FIX_K>(p,k,m0,n0,g0,buffer,buffer+ABYTES);
    stage_wait();
    int parity = 0;
    #pragma unroll 1
    for (int g = g0; g < g1; ++g) {
        int8_t* current = buffer + parity*STAGE;
        D ad = descriptor(current), bd = descriptor(current+ABYTES);
        if constexpr (TRANS) group_mma<32>(r,bd,ad);
        else group_mma<64>(r,ad,bd);
        parity ^= 1;
        if (g+1 < g1) {
            int8_t* next = buffer + parity*STAGE;
            stage<MROWS,FIX_K>(p,k,m0,n0,g+1,next,next+ABYTES);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            stage_wait();
        } else {
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        }
    }

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = warp*16 + (lane >> 2), col = (lane & 3)*2;
    if constexpr (TRANS) {
        int* sm = reinterpret_cast<int*>(buffer);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = 8*i+col;
            sm[c*68+row] = r[4*i];
            sm[(c+1)*68+row] = r[4*i+1];
            sm[c*68+row+8] = r[4*i+2];
            sm[(c+1)*68+row+8] = r[4*i+3];
        }
        __syncthreads();

        int n = (threadIdx.x & 15)*4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int m = (threadIdx.x >> 4)+8*i;
            int4 v = *reinterpret_cast<const int4*>(sm+m*68+n);
            if constexpr (SPLIT) {
                *reinterpret_cast<int4*>(p.partial + (blockIdx.z*p.m+m)*p.n+n0+n) = v;
            } else {
                float a = __half2float(p.ms[m]);
                const __half2* b = reinterpret_cast<const __half2*>(p.ns+n0+n);
                __half2* y = reinterpret_cast<__half2*>(p.y+m*p.n+n0+n);
                y[0] = scaled(v.x,v.y,a,__half22float2(b[0]));
                y[1] = scaled(v.z,v.w,a,__half22float2(b[1]));
            }
        }
    } else {
        int m = m0+row;
        if constexpr (SPLIT) {
            int* y = p.partial + blockIdx.z*p.m*p.n + m*p.n+n0+col;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                *reinterpret_cast<int2*>(y+8*i) = make_int2(r[4*i],r[4*i+1]);
                *reinterpret_cast<int2*>(y+8*p.n+8*i) = make_int2(r[4*i+2],r[4*i+3]);
            }
        } else {
            float a0 = __half2float(p.ms[m]), a1 = __half2float(p.ms[m+8]);
            const __half2* b = reinterpret_cast<const __half2*>(p.ns+n0+col);
            __half2* y = reinterpret_cast<__half2*>(p.y+m*p.n+n0+col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 b0 = __half22float2(b[4*i]);
                y[4*i] = scaled(r[4*i],r[4*i+1],a0,b0);
                y[4*p.n+4*i] = scaled(r[4*i+2],r[4*i+3],a1,b0);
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
    dst[0] = scaled(v.x,v.y,a,__half22float2(ns[0]));
    dst[1] = scaled(v.z,v.w,a,__half22float2(ns[1]));
}

template<bool TRANS, bool SPLIT>
void launch(Params p, cudaStream_t stream) {
    dim3 grid = TRANS ? dim3(p.n/64,1,p.splits) : dim3(p.m/64,p.n/64,p.splits);
    if (p.k == 4096) packed_gemm<TRANS,SPLIT,4096><<<grid,128,0,stream>>>(p);
    else if (p.k == 14336) packed_gemm<TRANS,SPLIT,14336><<<grid,128,0,stream>>>(p);
    else packed_gemm<TRANS,SPLIT,0><<<grid,128,0,stream>>>(p);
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
             nullptr,m,n,k,1};

    if (m == 1) {
        if (k >= 2048) gemv<16><<<n/32,512,0,stream>>>(p);
        else if (k >= 1024) gemv<8><<<n/32,256,0,stream>>>(p);
        else gemv<4><<<n/32,128,0,stream>>>(p);
        return;
    }
    if ((m != 32 && m % 64) || k < 1024) {
        tail_gemm<<<dim3(n/64,(m+15)/16),64,0,stream>>>(p);
        return;
    }

    int tiles = (n/64)*(m == 32 ? 1 : m/64);
    while (tiles*p.splits < (m == 32 ? 240 : 128) &&
           p.splits < (m == 32 ? 4 : 8) && k/128 >= 8*p.splits)
        p.splits *= 2;

    torch::Tensor partial;
    if (p.splits > 1) {
        partial = torch::empty({p.splits,m,n}, A.options().dtype(torch::kInt32));
        p.partial = partial.data_ptr<int>();
        if (m == 32) launch<true,true>(p,stream);
        else launch<false,true>(p,stream);
        dim3 grid((n+511)/512,m);
        if (p.splits == 2) finish<2><<<grid,128,0,stream>>>(p);
        else if (p.splits == 4) finish<4><<<grid,128,0,stream>>>(p);
        else finish<8><<<grid,128,0,stream>>>(p);
    } else {
        if (m == 32) launch<true,false>(p,stream);
        else launch<false,false>(p,stream);
    }
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
