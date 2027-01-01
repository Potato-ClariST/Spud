// Standalone controls. Reuse GGUF decoding across T, never across different scales.
#include "codes.hip"
#include "prompt16.hip"

namespace reuse {
using namespace codes;
struct Weight { Pair lo, hi; float d0, d1; };
template<U Q> constexpr bool halves=Q==6 || Q==11 || Q==21 || Q==23;
template<U Q> constexpr bool affine=Q==4 || Q==5;

template<U Q>
__device__ __forceinline__ Weight fetch(const Byte* w, size_t row, U k, U j, U h) {
    auto a=unpack<Q>(w,row,k,j,h), b=unpack<Q>(w,row,k,j,h+2);
    return {a.q,b.q,a.d,halves<Q> ? b.d : a.m};
}

struct Input { Pair lo,hi; Vec scale,sum; };
template<U Q>
__device__ __forceinline__ Input activation(const block_q8_1& a, U h) {
    Input x;
    x.lo=load8(a.qs+8*h);
    x.hi=load8(a.qs+16+8*h);
    float d=__low2float(a.ds), s=0;
    if constexpr (affine<Q>) {
        int z=0;
#pragma unroll
        for(int p=0;p<2;++p) {
            z=ggml_cuda_dp4a(0x01010101,x.lo[p],z);
            z=ggml_cuda_dp4a(0x01010101,x.hi[p],z);
        }
        z+=__shfl_xor(z,16,32);
        s=float(z)*d;
    }
#pragma unroll
    for (U e=0;e<8;++e) {
        x.scale[e]=__shfl(d,h*8+e,32);
        x.sum[e]=affine<Q> ? __shfl(s,h*8+e,32) : 0.f;
    }
    return x;
}

template<U Q>
__device__ __forceinline__ Vec update(Vec result, Input x, Weight w) {
    Acc lo=dot(x.lo,w.lo,Acc{});
    Vec raw;
    if constexpr (halves<Q>)
        raw=__builtin_convertvector(lo,Vec)*w.d0+__builtin_convertvector(dot(x.hi,w.hi,Acc{}),Vec)*w.d1;
    else
        raw=__builtin_convertvector(dot(x.hi,w.hi,lo),Vec)*w.d0;
    result+=raw*x.scale;
    if constexpr (affine<Q>) result+=w.d1*x.sum;
    return result;
}

__device__ __forceinline__ void store_result(Vec value, float* y, U first, U row, U n, U r) {
#pragma unroll
    for(U e=0;e<8;++e) {
        U token=first+e;
        if (token<n) y[size_t(token)*r+row]=value[e];
    }
}

// One wave keeps one 16-row weight fragment live over consecutive token tiles.
template<U Q, U Tiles>
__device__ void registers(const Byte* w,const block_q8_1* x,float* y,U k,U r,U n) {
    U lane=threadIdx.x%32, h=lane/16, l=lane%16;
    U row=blockIdx.x*64+(threadIdx.x/32)*16+l, first=blockIdx.y*(16*Tiles);
    Vec result[Tiles]={};
#pragma unroll 1
    for (U j=0;j<k/32;++j) {
        Weight b=fetch<Q>(w,row,k,j,h);
#pragma unroll
        for(U t=0;t<Tiles;++t) {
            size_t pos=size_t(min(first+t*16+l,n-1))*(k/32)+j;
            result[t]=update<Q>(result[t],activation<Q>(x[pos],h),b);
        }
    }
#pragma unroll
    for (U t=0;t<Tiles;++t)
        store_result(result[t],y,first+16*t+8*h,row,n,r);
}

// A 64x128 output tile. Decode 64x128 weights into a 12 KiB shared buffer.
// A wave consumes all four row tiles for its 16 tokens. No global scratch.
template<U Q>
__device__ void shared_tile(const Byte* w,const block_q8_1* x,float* y,U k,U r,U n) {
    __shared__ Weight decoded[4][4][32];
    U wave=threadIdx.x/32, lane=threadIdx.x%32, h=lane/16, l=lane%16;
    U row=blockIdx.x*64+l, first=blockIdx.y*128+wave*16;
    Vec result[4]={};
    const block_q8_1* input=x+size_t(min(first+l,n-1))*(k/32);
#pragma unroll 1
    for (U j=0;j<k/32;j+=4) {
        if(j) __syncthreads();
#pragma unroll
        for(U a=0;a<2;++a) {
            U g=2*a+wave/4, u=wave%4;
            decoded[g][u][lane]=fetch<Q>(w,row+16*u,k,j+g,h);
        }
        __syncthreads();
#pragma unroll 1
        for(U g=0;g<4;++g) {
            auto p=activation<Q>(input[j+g],h);
#pragma unroll
            for(U u=0;u<4;++u)
                result[u]=update<Q>(result[u],p,decoded[g][u][lane]);
        }
    }
#pragma unroll
    for(U u=0;u<4;++u)
        store_result(result[u],y,first+8*h,row+16*u,n,r);
}
}

#define REUSE_ARGS (const unsigned char* w,const block_q8_1* x,float* y,U k,U r,U n)
#define REUSE(q) \
KERNEL __launch_bounds__(128) void reuse_ref_##q REUSE_ARGS { codes::run<q,codes::Integer>(w,x,y,k,r,n); } \
KERNEL __launch_bounds__(128) void reuse_r2_##q REUSE_ARGS { reuse::registers<q,2>(w,x,y,k,r,n); } \
KERNEL __launch_bounds__(128) void reuse_r4_##q REUSE_ARGS { reuse::registers<q,4>(w,x,y,k,r,n); } \
KERNEL __launch_bounds__(256) void reuse_lds_##q REUSE_ARGS { reuse::shared_tile<q>(w,x,y,k,r,n); }

#define IQ(q) REUSE(q) \
KERNEL void reuse_half_##q(const unsigned char* w,const _Float16* x,float* y,U r,U k,U n,U first) { \
    p16::dense<p16::AnyDecoder<q,64,256,256>,4,4,8,256>(w,x,y,r,k,n,first); }
#define OBS(qid) KERNEL void observe_##qid(const unsigned char* w,signed char* out,float* d,float* m,U k) { \
    U pos=blockIdx.x*256+threadIdx.x, b=pos%(k/8); \
    auto f=codes::unpack<qid>(w,pos/(k/8),k,b/4,b%4); \
    *reinterpret_cast<codes::Pair*>(out+size_t(pos)*8)=f.q; d[pos]=f.d; m[pos]=f.m; }
REUSE(3)
REUSE(4)
REUSE(5) OBS(5)
REUSE(6) OBS(6)
IQ(7)
IQ(10)
IQ(11)
IQ(12)
IQ(20)
IQ(21) OBS(21)
IQ(23) OBS(23)
#undef OBS
#undef IQ
#undef REUSE
#undef REUSE_ARGS
