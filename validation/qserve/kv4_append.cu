// Standalone KV4 append only. 64 threads per head pair the two RoPE halves.
// FP64 angles, FP32 coefficients, separately rounded FP32 products and sums.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void write_heads(const half *qkv, const int *ids, const int *history,
                            int p, unsigned char *cache, half *trace) {
    const int r=blockIdx.x, g=blockIdx.y, j=threadIdx.x, n=history[r];
    const half *src=qkv+r*6144+4096+128*g;
    __shared__ float x[128],lo[64],hi[64];
    const float a=__half2float(src[j]), b=__half2float(src[j+64]);
    float l=a,h=b;
    if (g<8) {
        double phase=double(n)*pow(500000.0, -double(j)/64.0);
        float c=__double2float_rn(cos(phase)), s=__double2float_rn(sin(phase));
        l=__fsub_rn(__fmul_rn(a,c),__fmul_rn(b,s));
        h=__fadd_rn(__fmul_rn(b,c),__fmul_rn(a,s));
    }
    half *dst=trace+(r*16+g)*128;
    dst[j]=__float2half_rn(l);
    dst[j+64]=__float2half_rn(h);
    x[j]=__half2float(dst[j]);
    x[j+64]=__half2float(dst[j+64]);
    lo[j]=fminf(x[j],x[j+64]);
    hi[j]=fmaxf(x[j],x[j+64]);
    __syncthreads();
    for(int step=32;step;step>>=1){
        if(j<step){
            lo[j]=fminf(lo[j],lo[j+step]);
            hi[j]=fmaxf(hi[j],hi[j+step]);
        }
        __syncthreads();
    }
    const int id=ids[(r*2+(g/8))*p+n/64];
    unsigned char *page=cache+id*34816;
    int slot=(g%8)*64+n%64;
    float width=hi[0]-lo[0];
    half scale=__float2half_rn(__fdiv_rn(width,15.0f));
    half zero=__float2half_rn(__fdiv_rn(-15.0f*lo[0],width));
    if(j==0){
        reinterpret_cast<half*>(page+32768)[slot]=scale;
        reinterpret_cast<half*>(page+33792)[slot]=zero;
    }
    float inv=__fdiv_rn(1.0f,__half2float(scale));
    int byte=0;
    for(int i=0;i<2;i++){
        int q=__float2int_rn(__fadd_rn(__fmul_rn(x[2*j+i],inv),__half2float(zero)));
        byte|=max(0,min(15,q))<<(4*i);
    }
    page[slot*64+j]=static_cast<unsigned char>(byte);
}

extern "C" int append(int rows,int p,const half *x,const int *ids,const int *n,
                      unsigned char *cache,half *trace) {
    write_heads<<<dim3(rows,16),64>>>(x,ids,n,p,cache,trace);
    return int(cudaDeviceSynchronize());
}
