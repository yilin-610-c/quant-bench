#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr double frequency(int i) {
    long double x = -13.122363377404328794690716606648L * i / 1024.0L;
    long double sum = 1, term = 1;
    for (int k = 1; k <= 24; ++k) {
        term *= x / k;
        sum += term;
    }
    for (int k = 0; k < 4; ++k) sum *= sum;
    return static_cast<double>(sum);
}

#define F8(i) frequency(i), frequency(i+1), frequency(i+2), frequency(i+3), \
              frequency(i+4), frequency(i+5), frequency(i+6), frequency(i+7)
__device__ const double frequencies[64] = {
    F8(0), F8(8), F8(16), F8(24), F8(32), F8(40), F8(48), F8(56)
};
#undef F8

constexpr int page_bytes = 34816;
constexpr int warps = 8;
constexpr unsigned full = 0xffffffffu;

struct Quad {
    float a, b, c, d;
};

struct Angles {
    double s0, c0, s1, c1;
};

__device__ __forceinline__ Angles angles(int j, int n) {
    Angles r;
    sincos(double(n) * __ldg(frequencies + j), &r.s0, &r.c0);
    sincos(double(n) * __ldg(frequencies + j + 1), &r.s1, &r.c1);
    return r;
}

__device__ __forceinline__ float half_round(float x) {
    return __half2float(__float2half_rn(x));
}

__device__ __forceinline__ Quad load_quad(const __half* x, int j) {
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(x + j));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(x + j + 64));
    return {a.x, a.y, b.x, b.y};
}

__device__ __forceinline__ Quad rotate_quad(Quad x, const Angles& t) {
    double ac0 = __dmul_rn(x.a, t.c0);
    double bs0 = __dmul_rn(x.c, t.s0);
    double bc0 = __dmul_rn(x.c, t.c0);
    double as0 = __dmul_rn(x.a, t.s0);
    double ac1 = __dmul_rn(x.b, t.c1);
    double bs1 = __dmul_rn(x.d, t.s1);
    double bc1 = __dmul_rn(x.d, t.c1);
    double as1 = __dmul_rn(x.b, t.s1);
    return {
        __half2float(__double2half(__dsub_rn(ac0, bs0))),
        __half2float(__double2half(__dsub_rn(ac1, bs1))),
        __half2float(__double2half(__dadd_rn(bc0, as0))),
        __half2float(__double2half(__dadd_rn(bc1, as1)))
    };
}

__device__ __forceinline__ Quad read_quad(const uint8_t* page, int slot, int lane) {
    const uint16_t* data = reinterpret_cast<const uint16_t*>(page + slot * 64);
    unsigned lo = data[lane];
    unsigned hi = data[lane + 16];
    __half s = reinterpret_cast<const __half*>(page + 32768)[slot];
    __half z = reinterpret_cast<const __half*>(page + 33792)[slot];
    float scale = __half2float(s);
    float bias = half_round(-scale * __half2float(z));
    return {
        half_round(fmaf(float(lo & 15u), scale, bias)),
        half_round(fmaf(float((lo >> 4) & 15u), scale, bias)),
        half_round(fmaf(float(hi & 15u), scale, bias)),
        half_round(fmaf(float((hi >> 4) & 15u), scale, bias))
    };
}

__device__ __forceinline__ double warp_sum(double x) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
        x += __shfl_down_sync(full, x, delta);
    return x;
}

__device__ __forceinline__ double logit(Quad q, Quad k) {
    double a = double(q.a) * double(k.a) + double(q.b) * double(k.b);
    double b = double(q.c) * double(k.c) + double(q.d) * double(k.d);
    return warp_sum(a + b) * 0.08838834764831843;
}

__device__ __forceinline__ int code(float x, float inv, float z) {
    float f = __fadd_rn(__fmul_rn(x, inv), z);
    return max(0, min(15, __float2int_rn(f)));
}

__device__ __forceinline__ void append_quad(
    uint8_t* page, int slot, int lane, Quad x
) {
    float low = fminf(fminf(x.a, x.b), fminf(x.c, x.d));
    float high = fmaxf(fmaxf(x.a, x.b), fmaxf(x.c, x.d));
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        low = fminf(low, __shfl_xor_sync(full, low, delta));
        high = fmaxf(high, __shfl_xor_sync(full, high, delta));
    }

    float range = __fsub_rn(high, low);
    __half s = __float2half_rn(__fmul_rn(range, 1.0f / 15.0f));
    __half z = __float2half_rn(__fdiv_rn(__fmul_rn(-15.0f, low), range));
    float inv = __fdiv_rn(1.0f, __half2float(s));
    float zero = __half2float(z);

    uint8_t* packed = page + slot * 64;
    packed[lane] = code(x.a, inv, zero) | (code(x.b, inv, zero) << 4);
    packed[lane + 32] = code(x.c, inv, zero) | (code(x.d, inv, zero) << 4);
    if (lane == 0) {
        reinterpret_cast<__half*>(page + 32768)[slot] = s;
        reinterpret_cast<__half*>(page + 33792)[slot] = z;
    }
}

template<int P>
__global__ __launch_bounds__(256) void decode(
    const __half* __restrict__ input,
    const int* __restrict__ page_ids,
    const int* __restrict__ history,
    uint8_t* __restrict__ cache,
    __half* __restrict__ output
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int j = lane * 2;
    const __half* row = input + m * 6144;
    const int* ids = page_ids + m * (2 * P);
    int n = history[m];

    if (h >= 32) {
        if (warp < 2) {
            int g = h - 32;
            Quad x = load_quad(row + 4096 + warp * 1024 + g * 128, j);
            if (warp == 0 && n != 0)
                x = rotate_quad(x, angles(j, n));
            int p = ids[warp * P + n / 64];
            append_quad(cache + p * page_bytes, g * 64 + (n & 63), lane, x);
        }
        return;
    }

    int g = h >> 2;
    const __half* current_v = row + 5120 + g * 128;
    __half* y = output + (m * 32 + h) * 128;
    if (n == 0) {
        if (tid < 128) {
            double v = __half2float(current_v[tid]);
            y[tid] = __double2half(v * (1.0 / 1.000001));
        }
        return;
    }

    __shared__ Quad query[32];
    __shared__ double scores[P * 64];
    __shared__ double maxima[warps];
    __shared__ double sums[warps];
    __shared__ double partial[warps][128];

    if (warp == 0) {
        Angles t = angles(j, n);
        Quad q = rotate_quad(load_quad(row + h * 128, j), t);
        Quad k = rotate_quad(load_quad(row + 4096 + g * 128, j), t);
        query[lane] = q;
        double z = logit(q, k);
        if (lane == 0) scores[n] = z;
    }
    __syncthreads();

    Quad q = query[lane];
    double mx = warp == 0 ? scores[n] : -CUDART_INF;
    int np = (n + 63) / 64;
    for (int p = 0; p < np; ++p) {
        const uint8_t* page = cache + ids[p] * page_bytes;
        int count = min(64, n - 64 * p);
        for (int t = warp; t < count; t += warps) {
            Quad k = read_quad(page, g * 64 + t, lane);
            double z = logit(q, k);
            if (lane == 0) {
                scores[p * 64 + t] = z;
                mx = fmax(mx, z);
            }
        }
    }
    if (lane == 0) maxima[warp] = mx;
    __syncthreads();

    double z = tid <= n ? scores[tid] : -CUDART_INF;
    double max_logit = maxima[0];
    #pragma unroll
    for (int w = 1; w < warps; ++w) max_logit = fmax(max_logit, maxima[w]);
    double weight = tid <= n ? exp(z - max_logit) : 0.0;
    if (tid <= n) scores[tid] = weight;
    double ws = warp_sum(weight);
    if (lane == 0) sums[warp] = ws;
    __syncthreads();

    double a = 0, b = 0, c = 0, d = 0;
    for (int p = 0; p < np; ++p) {
        const uint8_t* page = cache + ids[P + p] * page_bytes;
        int count = min(64, n - 64 * p);
        for (int t = warp; t < count; t += warps) {
            Quad v = read_quad(page, g * 64 + t, lane);
            double w = scores[p * 64 + t];
            a = fma(w, double(v.a), a);
            b = fma(w, double(v.b), b);
            c = fma(w, double(v.c), c);
            d = fma(w, double(v.d), d);
        }
    }
    if (warp == (n & (warps - 1))) {
        Quad v = load_quad(current_v, j);
        double w = scores[n];
        a = fma(w, double(v.a), a);
        b = fma(w, double(v.b), b);
        c = fma(w, double(v.c), c);
        d = fma(w, double(v.d), d);
    }
    partial[warp][j] = a;
    partial[warp][j + 1] = b;
    partial[warp][j + 64] = c;
    partial[warp][j + 65] = d;
    __syncthreads();

    if (tid < 128) {
        double total = partial[0][tid];
        double denom = sums[0];
        #pragma unroll
        for (int w = 1; w < warps; ++w) {
            total += partial[w][tid];
            denom += sums[w];
        }
        y[tid] = __double2half(total / (denom + 1.0e-6));
    }
}

} // namespace

void run(torch::Tensor QKV, torch::Tensor PageIds, torch::Tensor History,
         torch::Tensor Cache, torch::Tensor Y) {
    const c10::cuda::CUDAGuard guard(QKV.device());
    auto stream = c10::cuda::getDefaultCUDAStream(QKV.get_device());
    dim3 grid(40, static_cast<unsigned>(QKV.size(0)));
    const auto* x = reinterpret_cast<const __half*>(QKV.data_ptr<at::Half>());
    const auto* ids = PageIds.data_ptr<int32_t>();
    const auto* lens = History.data_ptr<int32_t>();
    auto* cache = reinterpret_cast<uint8_t*>(Cache.data_ptr<int8_t>());
    auto* y = reinterpret_cast<__half*>(Y.data_ptr<at::Half>());
    switch (PageIds.size(2)) {
        case 1: decode<1><<<grid, 256, 0, stream.stream()>>>(x, ids, lens, cache, y); break;
        case 2: decode<2><<<grid, 256, 0, stream.stream()>>>(x, ids, lens, cache, y); break;
        case 3: decode<3><<<grid, 256, 0, stream.stream()>>>(x, ids, lens, cache, y); break;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
}
