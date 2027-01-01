// Single-row head normalization, optional adjacent RoPE and Q8 cache staging.
// Include after dense_math.hpp in gqa16.hip. Never writes V or the live cache.
#pragma once
#include "../../rope/rotation.hpp"
namespace dense::decode_position {
using Byte = unsigned char;

// As in store_kv, use the rounded binary16 scale both in the output
// and in the conversion to signed codes. One lane owns adjacent values.
__device__ __forceinline__ signed char quantize(float x, float scale) {
    const int q = scale>0.f ? __float2int_rn(__fdiv_rn(x,scale)) : 0;
    return static_cast<signed char>(max(-127,min(127,q)));
}

__device__ __forceinline__ void store_pair(Byte* row, float a, float b) {
    const U i=threadIdx.x, slot=i%16;
    // Sixteen pairs cover one group. Nonfinite elements poison just this
    // group exactly as they do in the one-value-per-lane cache producer.
    float peak=fmaxf(isfinite(a) ? fabsf(a) : INFINITY,
                     isfinite(b) ? fabsf(b) : INFINITY);
#pragma unroll
    for (U distance=8;distance;distance>>=1)
        peak=fmaxf(peak,__shfl_xor(peak,distance,32));
    const __half half_scale=__float2half(__fdiv_rn(peak,127.f));
    const float scale=__half2float(half_scale);
    Byte* group=row+(i/16)*34;
    if (!slot) *reinterpret_cast<__half*>(group)=half_scale;
    const signed char codes[2]={quantize(a,scale),quantize(b,scale)};
    __builtin_memcpy(group+2+2*slot,codes,sizeof(codes));
}

template<int D,bool Joint>
__device__ __forceinline__ void apply(float* q,const float* k,const float* v,
        const float* q_gain,const float* k_gain,const float2* table,Byte* pending,
        U heads,U kv,U eps,U offset) {
#pragma clang fp contract(off)
    static_assert(D==128);
    constexpr U bytes=D/32*34;
    if (blockDim.x!=D/2 || gridDim.x!=heads+(Joint?1:2)*kv || gridDim.y!=1 ||
        !heads || !kv || !eps) return;
    const U head=blockIdx.x, i=threadIdx.x;
    const auto pair=spud::rope::adjacent(i);
    const bool query=head<heads;
    if constexpr (!Joint) {
        if (head>=heads+kv) {
            const U index=head-heads-kv;
            const float* src=v+size_t(index)*D;
            store_pair(pending+size_t(kv+index)*bytes,src[pair.a],src[pair.b]);
            return;
        }
    }
    const float* src=query ? q+size_t(head)*D : k+size_t(head-heads)*D;
    const float* gain=query ? q_gain : k_gain;
    float a=src[pair.a], b=src[pair.b];
    // Reuse the same 64-thread FP64 reduction and FP32 scale as op_rope.
    const float inv=spud::rms::pair_scale(a,b,D,__uint_as_float(eps));
    a*=inv;
    b*=inv;
    a*=gain[pair.a]+__uint_as_float(offset);
    b*=gain[pair.b]+__uint_as_float(offset);
    if (table) {
        const float2 t=table[i];
        const float2 v2=spud::rope::rotate(a,b,t.x,t.y);
        a=v2.x;
        b=v2.y;
    }
    if (query) {
        float* out=q+size_t(head)*D;
        spud::rope::store(out,pair,make_float2(a,b));
    } else {
        const U index=head-heads;
        store_pair(pending+size_t(index)*bytes,a,b);
        if constexpr (Joint) {
            const float* values=v+size_t(index)*D;
            store_pair(pending+size_t(kv+index)*bytes,values[pair.a],values[pair.b]);
        }
    }
}
}

#define SPUD_DEC_POSITION(symbol,joint) \
KERNEL void __launch_bounds__(64) symbol(float* q,const float* k,const float* v, \
    const float* q_gain,const float* k_gain,const float2* table,unsigned char* pending, \
    U heads,U kv,U eps,U offset) { \
    dense::decode_position::apply<128,joint>(q,k,v,q_gain,k_gain,table,pending,heads,kv,eps,offset); \
}
SPUD_DEC_POSITION(dec_position128,false)
#ifdef SPUD_POSITION_PROBES
SPUD_DEC_POSITION(dec_position128_pair,true)
#endif
#undef SPUD_DEC_POSITION
