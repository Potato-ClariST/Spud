// Isolated IQ3 controls. The two integer variants keep the linked math kernel.
#include "schedule.hip"
#include "fair_half.hpp"
#include "iq_half_fast.hpp"

namespace compact {
using namespace tiles;

// K=2048. Neighbouring lane halves read both fragments of one K32.
// No projection using this layout has an offset, so no sum is needed.
// The K-major destination keeps the same pitch as order_panels. sum is dead.
struct alignas(32) Row {
    tiles::Fragment q[64][2];
    _Float16 d[64];
};
static_assert(sizeof(Row)==2176 && sizeof(Panel)==640);

KERNEL __launch_bounds__(512) void pack_rows(const float* __restrict__ x,
        Row* __restrict__ y, U k, U tokens) {
    const U wave=threadIdx.x/32, lane=threadIdx.x%32;
    const U token=16*blockIdx.y+wave, group=8*blockIdx.x+lane/4, part=lane%4;
    if (token>=tokens) return;
    const auto v=*reinterpret_cast<const Vec*>(x+size_t(token)*k+group*32+8*part);
    float a=0;
#pragma unroll
    for (U i=0;i<8;++i) a=fmaxf(a,isfinite(v[i]) ? fabsf(v[i]) : INFINITY);
    a=fmaxf(a,__shfl_xor(a,1,32));
    a=fmaxf(a,__shfl_xor(a,2,32));
    const float step=a/127.f;
    Bytes b;
#pragma unroll
    for (U i=0;i<8;++i) {
        const int q=a>0 && isfinite(a) ? int(roundf(v[i]/step)) : 0;
        b[i]=static_cast<signed char>(q);
    }
    const Pair lo=__builtin_bit_cast(Pair,b);
    const Pair hi={__shfl_xor(lo[0],2,32),__shfl_xor(lo[1],2,32)};
    if (part<2) y[token].q[group][part]={lo,hi};
    if (part==2) y[token].d[group]=_Float16(step);
}

template<bool ByRow>
__device__ __forceinline__ void order(const void* __restrict__ src, Panel* __restrict__ dst,
        U k,U tokens,const uint3* __restrict__ desc,const U* __restrict__ pairs) {
    const uint3 run=desc[blockIdx.y];
    const U lane=threadIdx.x%32,t=threadIdx.x/32;
    if (16*t>=run.z) return;
    const U token=pairs[run.y+min(16*t+lane%16,run.z-1)]>>8;
    const U start=4*blockIdx.x;
    const Panel* original=static_cast<const Panel*>(src);
    auto* out=dst+size_t(schedule::stripe(run,blockIdx.y)+t)*(k/32)+start;
    tiles::Fragment qs[4];
    float d[4];
    if constexpr (ByRow) {
        const auto& r=static_cast<const Row*>(src)[token];
        typedef _Float16 Four __attribute__((ext_vector_type(4)));
        Four ds;
        __builtin_memcpy(&ds,r.d+start,sizeof(ds));
#pragma unroll
        for(U g=0;g<4;++g) {
            qs[g]=r.q[start+g][lane/16];
            d[g]=float(ds[g]);
        }
    } else {
#pragma unroll
        for(U g=0;g<4;++g) {
            const auto& p=original[size_t(start+g)*((tokens+15)/16)+token/16];
            qs[g]=p.q[16*(lane/16)+token%16];
            d[g]=reinterpret_cast<const float*>(p.scale)[token%16];
        }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for(U g=0;g<4;++g) {
        out[g].q[lane]=qs[g];
        if(lane<16) reinterpret_cast<float*>(out[g].scale)[lane]=d[g];
    }
}
#define REORDER_IQ(name,layout) \
KERNEL __launch_bounds__(128) void name(const void* src, Panel* dst,U k,U tokens,const uint3* desc,const U* pairs) { \
    order<layout>(src,dst,k,tokens,desc,pairs); \
}
REORDER_IQ(order_sparse,false)
REORDER_IQ(order_rows,true)
#undef REORDER_IQ
}
