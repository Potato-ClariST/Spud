#pragma once
#include "decode.hpp"

namespace spud::decode::norm::stripes {
using Row = spud::decode::norm::Row<26>;
constexpr U N = Row::width/256;

// Shuffle the two words of a double without consuming the LDS crossbar.
template<int Distance>
__device__ __forceinline__ double peer(double v) {
    uint2 words = __builtin_bit_cast(uint2,v);
    words.x = wave_partner<Distance>(words.x);
    words.y = wave_partner<Distance>(words.y);
    return __builtin_bit_cast(double,words);
}

__device__ __forceinline__ double sum(double v) {
    v += peer<16>(v);
    v += peer<8>(v);
    v += peer<4>(v);
    v += peer<2>(v);
    v += peer<1>(v);
    return v;
}

__device__ __forceinline__ float inverse(const Row& r,U eps) {
    __shared__ double partial[8];
    __shared__ float result;
    const U lane=threadIdx.x%32, wave=threadIdx.x/32;
    double y=0;
#pragma unroll
    for (U i=0; i<N; ++i) y=fma(double(r.x[i]),double(r.x[i]),y);
    y=sum(y);
    if (!lane) partial[wave]=y;
    __syncthreads();
    if (!wave) {
        y=sum(lane<8?partial[lane]:0.);
        if (!lane) {
            result=spud::rms::rounded_scale(y,Row::width,__uint_as_float(eps));
        }
    }
    __syncthreads();
    return result;
}

__device__ __forceinline__ float peak(float v) {
    U bits=__float_as_uint(isfinite(v)?fabsf(v):INFINITY);
    bits=max(bits,wave_partner<16>(bits));
    bits=max(bits,wave_partner<8>(bits));
    bits=max(bits,wave_partner<4>(bits));
    bits=max(bits,wave_partner<2>(bits));
    bits=max(bits,wave_partner<1>(bits));
    return __uint_as_float(bits);
}

template<bool Collect, U Stripes>
__device__ __forceinline__ void packed(
        const norm::Row<Stripes>& r, const norm::Row<Stripes>& g,
        float inv, block_q8_1* out, U offset) {
    const U wave=threadIdx.x/32, lane=threadIdx.x%32;
    half2 scales[Stripes];
#pragma unroll
    for (U i=0; i<Stripes; ++i) {
        float v=spud::rms::value_first(r.x[i],inv,g.x[i]+__uint_as_float(offset));
        const float a=peak(v), d=a/127.f;
        const bool live=a>0 && isfinite(a);
        const int q=int(roundf((live?v:0.f)/(live?d:1.f)));
        if constexpr (Collect) {
            const int sum=warp_reduce_sum<32,true>(q);
            scales[i]=make_half2(d,d*sum);
            out[wave+i*8].qs[lane]=q;
        } else {
            store_wave(q,d,out,norm::Row<Stripes>::width,0,0,0,wave+i*8);
        }
    }
    if constexpr (Collect) {
        if (!lane) {
#pragma unroll
            for (U i=0; i<Stripes; ++i) out[wave+i*8].ds=scales[i];
        }
    }
}

// Native Q8_1 only. The scale and the unrounded sum use the two divisions
// of pack_wave. Delay the metadata writes to share their lane predicate.
template<bool Shared,bool Collect>
__device__ __forceinline__ void pack(
        const float* x,const float* gain,block_q8_1* out,U eps,U offset) {
    Row r,g;
    r.read(x);
    g.read(gain);
    const float inv=Shared ? inverse(r,eps) : r.inverse(eps);
    packed<Collect>(r,g,inv,out,offset);
}
}

KERNEL void __launch_bounds__(256) dec_norm_shared(
        const float* x,const float* gain,const float* res,float* out,
        U k,U stride,U gain_stride,U eps,U offset,U mode,const float* weights) {
#pragma clang fp contract(off)
    using namespace spud::decode::norm::stripes;
    if (blockDim.x!=256 || gridDim.x!=1 || k!=Row::width || !gain || !res || mode || weights) return;
    Row r,g,s;
    r.read(x);
    g.read(gain);
    s.read(res);
    const float inv=inverse(r,eps);
#pragma unroll
    for (U i=0; i<N; ++i) {
        out[threadIdx.x+i*256]=spud::rms::value_first(r.x[i],inv,g.x[i]+__uint_as_float(offset))+s.x[i];
    }
}

#define NORM_STEP(NAME,S,C) \
KERNEL void __launch_bounds__(256) dec_norm_##NAME( \
        const float* x,const float* gain,block_q8_1* dst,block_q8_1* ds, \
        U k,U layout,U stride,U dual,U eps,U offset) { \
    using namespace spud::decode::norm::stripes; \
    if (blockDim.x!=256 || gridDim.x!=1 || k!=Row::width || layout || dual) return; \
    pack<S,C>(x,gain,dst,eps,offset); \
}
#ifdef SPUD_DECODE_NORM_PROBES
NORM_STEP(dpp,false,false)
NORM_STEP(collect,false,true)
#endif
NORM_STEP(both,true,true)
#undef NORM_STEP

// Plain RMSNorm for the input embedding (no gain, often in place) and
// final hidden row. As in norm_rows, a missing gain ignores the offset,
// and the empty residual adds positive zero even to negative-zero products.
KERNEL void __launch_bounds__(256) dec_norm_plain(
        const float* x,const float* gain,const float* res,float* out,
        U k,U stride,U gain_stride,U eps,U offset,U mode,const float* weights) {
#pragma clang fp contract(off)
    using namespace spud::decode::norm::stripes;
    if (blockDim.x!=256 || gridDim.x!=1 || k!=Row::width || res || mode || weights) return;
    Row r,g;
    r.read(x);
    if (gain) g.read(gain);
    const float inv=inverse(r,eps);
#pragma unroll
    for (U i=0; i<N; ++i) {
        const float w=gain ? g.x[i]+__uint_as_float(offset) : 1.f;
        out[threadIdx.x+i*256]=spud::rms::value_first(r.x[i],inv,w)+0.f;
    }
}
