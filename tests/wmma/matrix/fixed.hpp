#pragma once
// Group-aligned K specializations. Do the complete stripes branch-free,
// then handle a partial stripe with the same wave lane and FMA order.
namespace spud::decode::iq3::fixed {
using namespace stream;
template<bool Pair, U K, U Threads, int Unroll, bool Split, bool Stage>
__device__ __forceinline__ void kernel(const Byte *w, const Byte *up, const block_q8_1 *x,
                                      float *y, U k, U size) {
    if (blockDim.x != Threads || k != K || bool(up) != Pair || size != quant_bytes) return;
    constexpr U groups = K / 32;
    constexpr U complete = groups / 32 * 32;
    constexpr auto signs = Pair ? Signs::Full : Signs::Spread;
    using Table = std::conditional_t<Split, Lookup<signs>, Tables>;
    __shared__ Table lut;
    __shared__ block_q8_1 activation[Stage ? groups : 1];
    if (threadIdx.x < 256) lut.template init<Threads >= 256 ? 256 : 128>();
    if constexpr (Stage) {
        for (U i=threadIdx.x;i<groups;i+=Threads) activation[i]=x[i];
        x=activation;
    }
    __syncthreads();
    const U lane=threadIdx.x%32, row=(blockIdx.x*Threads+threadIdx.x)/32;
    const U off=row * (K / 256 * quant_bytes) + (lane / 8) * quant_bytes;
    float a=0,b=0;
    auto step = [&](U stripe) {
        const auto input=read_input(x,lane+stripe*32);
        const U at=off+stripe*(4*quant_bytes);
        const Group ga=read<false>(w+at,lane%8);
        Group gb;
        if constexpr (Pair) gb=read<false>(up+at,lane%8);
        if constexpr (Split) {
            a=apply(lut,ga,input,a);
            if constexpr (Pair) b=apply(lut,gb,input,b);
        } else {
            a=accumulate(lut,ga,input,a);
            if constexpr (Pair) b=accumulate(lut,gb,input,b);
        }
    };
#pragma unroll Unroll
    for (U s=0;s<complete/32;++s) step(s);
    if (lane < groups-complete) step(complete/32);
    a=wave_sum(a);
    if constexpr (Pair) b=wave_sum(b);
    if (!lane) y[row]=Pair?(a*dense::sigmoid(a))*b:a;
}
}
#define SPUD_FIXED_IMPL(label, kind, pair, K, threads, unroll, split, stage) \
KERNEL void __launch_bounds__(threads) sp_iq3_decode_##label##_##kind( \
    const unsigned char *w,const unsigned char *up,const block_q8_1 *x,float *y,U k,U bytes) { \
    spud::decode::iq3::fixed::kernel<pair,K,threads,unroll,split,stage>(w,up,x,y,k,bytes); \
}
#define SPUD_FIXED(label,threads,p,s,split,stage) \
    SPUD_FIXED_IMPL(label,pair,true,6656,threads,p,split,stage) \
    SPUD_FIXED_IMPL(label,single,false,19968,threads,s,true,stage)
SPUD_FIXED(fix,128,2,1,false,false)
SPUD_FIXED(fix3,128,3,3,false,false)
SPUD_FIXED(fix8,256,2,2,true,false)
SPUD_FIXED(fix16,512,2,1,true,false)
SPUD_FIXED(stash,256,2,1,true,true)
SPUD_FIXED(stash16,512,1,1,false,true)
#undef SPUD_FIXED
#undef SPUD_FIXED_IMPL
