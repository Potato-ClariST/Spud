#pragma once
#include "q8.hpp"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
namespace spud::int8 {

// Four 16-channel stripes share the same eight activation groups.
// This adapter supplies the row mapping and the stream-mixing epilogue.
template<int Width>
struct StreamRows {
    const Byte *w;
    U col;
    template<int R>
    __device__ __forceinline__ const Byte *row(U r) const {
        static_assert(R==64 && Width%16==0);
        return w+(col+r%16+r/16*Width)*8*34;
    }
};

template<int Width>
struct Mix {
    F8 value[4];
    __device__ __forceinline__ void read(const float *streams, const float *gain, const float *scales,
                                         U token, U channel) {
        const F4 factors=load<F4>(scales+token*4);
#pragma unroll
        for (U s=0; s<4; ++s) {
            const U pos=s*Width+channel;
            value[s]=load<F8>(streams+token*Width*4+pos)*(factors[s]*load<F8>(gain+pos));
        }
    }
    __device__ __forceinline__ void store(float *dst, const F8 (&gates)[4]) const {
        F8 result = {};
#pragma unroll
        for (U s=0; s<4; ++s) {
            F8 gate;
#pragma unroll
            for (U i=0; i<8; ++i) gate[i]=1.f/(1.f+expf(-gates[s][i]));
            result=__builtin_elementwise_fma(value[s],gate,result);
        }
        result*=.25f;
        __builtin_memcpy(dst,&result,sizeof(result));
    }
};

template<int Width, int T, int Unroll, bool Split, bool Interleave, bool EarlyInput, bool EarlyMix>
__device__ __forceinline__ void project_mix(const Byte *w, const Panel *x,
        const float *streams, const float *gain, const float *scales, float *out, U n) {
    if (!n) return;
    const U tid=threadIdx.x, lane=tid%16, half=tid%32/16;
    const U t=blockIdx.y*T+tid/32*16+lane, token=min(t,n-1);
    const U col=blockIdx.x*16, channel=col+half*8;
    __shared__ Tile<64,8,Interleave> tile;
    Activation prepared[8];
    if constexpr (EarlyInput) {
#pragma unroll
        for (U g=0; g<8; ++g) prepared[g].read(x[g/4*(n+64)+token],g%4,half);
    }
    Mix<Width> mix;
    if constexpr (EarlyMix) mix.read(streams,gain,scales,token,channel);
    stage<64,8,T*2,Split>(tile,StreamRows<Width>{w,col},0,tid);
    __syncthreads();
    if (t-lane>=n) return; // whole-wave branch
    F8 sum[4] = {};
#pragma unroll Unroll
    for (U g=0; g<8; ++g) {
        Activation act;
        if constexpr (EarlyInput) act=prepared[g];
        else act.read(x[g/4*(n+64)+token],g%4,half);
        accumulate(sum,tile,act,g,lane,half);
    }
    if (t>=n) return;
    if constexpr (!EarlyMix) mix.read(streams,gain,scales,t,channel);
    mix.store(out+t*Width+channel,sum);
}
} // namespace spud::int8

// Seven-argument P3 fused HC-up interface. All streams, RMS scales and
// post-injection values come from the same norm_pack_prompt execution.
#define SPUD_INT8_HC(name,T,...) \
extern "C" __global__ __launch_bounds__(T*2) void si8u_##name( \
        const unsigned char *w, const spud::int8::Panel *x, const float *streams, \
        const float *gain, const float *scales, float *out, unsigned n) { \
    spud::int8::project_mix<2048,T,__VA_ARGS__>(w,x,streams,gain,scales,out,n); \
}
SPUD_INT8_HC(cols,    128,1,false,true, false,false)
#ifndef SPUD_PROMPT_COMPACT
SPUD_INT8_HC(unroll,  128,2,false,true, false,false)
SPUD_INT8_HC(flat,    128,1,false,false,false,false)
SPUD_INT8_HC(early,   128,4,false,true, true, false)
SPUD_INT8_HC(mix,     128,1,false,true, false,true)
SPUD_INT8_HC(fold,    128,2,false,true, false,true)
SPUD_INT8_HC(all,     128,8,false,true, true, true)
SPUD_INT8_HC(split,   128,1,true, true, false,false)
SPUD_INT8_HC(double,  256,1,false,true, false,false)
#endif
#undef SPUD_INT8_HC
#endif
