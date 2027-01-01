// Dynamic split-count companion to the fixed 128-way decode merge.
// Include after the Q8 packer and attention.hpp. Partials keep their original layout.
#pragma once
#include "../../attention/merge.hpp"
namespace radiance::decode_q8 {
template<int D, int Chunk, bool Pack=false>
__device__ __forceinline__ void merge_tail(const float* partials,const float* gate,float* dst,
    U splits,U d,U stride,U values,U head,U gate_stride,U product) {
    static_assert(D==128 && D%Chunk==0);
    if (blockDim.x!=D || gridDim.y!=1 || !splits || splits>=D || d!=D || stride!=D+2 ||
        values!=2 || head!=0 || product || (gate && gate_stride!=D)) return;
    const size_t h=blockIdx.x;
    const U i=threadIdx.x;
    const float* p=partials+h*splits*(D+2);
    // Padding lanes can take part in the reduction but never read past
    // the last allocated partial. No fictitious terms are accumulated.
    const U slot=min(i,splits-1);
    const float ref=p[slot*(D+2)], count=p[slot*(D+2)+1];
    __shared__ float peaks[4];
    __shared__ split_merge::Term terms[D];
    split_merge::stage128(ref,count,peaks,terms);

    float sum=0.f, mass=0.f;
    const U prefix=splits&~U(Chunk-1);
#pragma unroll 1
    for (U base=0; base<prefix; base+=Chunk) {
#pragma unroll
        for (U k=0; k<Chunk; ++k) {
            const auto pair=terms[base+k];
            pair.accumulate(p[(base+k)*(D+2)+2+i],mass,sum);
        }
    }
    if (prefix!=splits) {
        // Issue the final tile's reads in parallel, then preserve the FMA
        // dependency chain exactly, including signed zero and nonfinites.
        float pack[Chunk];
#pragma unroll
        for (U k=0; k<Chunk; ++k)
            pack[k]=p[min(prefix+k,splits-1)*(D+2)+2+i];
#pragma unroll
        for (U k=0; k<Chunk; ++k) {
            const auto pair=terms[prefix+k];
            const float m=pair.mass(mass);
            const float y=pair.value(pack[k],sum);
            mass=prefix+k<splits ? m : mass;
            sum=prefix+k<splits ? y : sum;
        }
    }
    float y=split_merge::normalize(sum,mass);
    if (gate) y=split_merge::divide_gate(y,gate[h*D+i]);
    if constexpr (Pack) {
        pack_wave(y, reinterpret_cast<block_q8_1*>(dst), D, 0, 0, h, i/32);
    } else {
        dst[h*D+i]=y;
    }
}
}

#define SPUD_DEC_TAIL(symbol,n) \
KERNEL void __launch_bounds__(128) symbol(const float* p,const float* gate,float* dst,U splits,U d,U stride, \
    U values,U head,U gate_stride,U product) { \
    radiance::decode_q8::merge_tail<128,n>(p,gate,dst,splits,d,stride,values,head,gate_stride,product); \
}
SPUD_DEC_TAIL(dec_merge_tail128,32)

KERNEL void __launch_bounds__(128) dec_merge128(const float* p,const float* gate,float* out,
    U splits,U d,U stride,U values,U head,U gate_stride,U product) {
    if (blockDim.x!=128 || gridDim.y!=1 || splits!=128 || d!=128 || stride!=130 ||
        values!=2 || head!=0 || product || (gate && gate_stride!=128)) return;
    const size_t h=blockIdx.x;
    out[h*128+threadIdx.x]=radiance::split_merge::head128<32>(p+h*128*130,gate,h);
}
#ifdef SPUD_DECODE_ATTENTION_PROBES
SPUD_DEC_TAIL(dec_merge_tail128_u16,16)
SPUD_DEC_TAIL(dec_merge_tail128_u8,8)
#endif
#undef SPUD_DEC_TAIL

// Four waves per head. For short prefixes, fold only actual splits and
// preserve the two dependent FMA chains, including the partial last tile.
KERNEL void __launch_bounds__(128) dec_merge_pack128(
        const float* p, const float* gate, block_q8_1* dst, U splits) {
    if (blockDim.x!=128 || gridDim.y!=1 || splits<32 || splits>128) return;
    if (splits==128) {
        const size_t h=blockIdx.x;
        const float y=radiance::split_merge::head128<32>(p+h*128*130,gate,h);
        pack_wave(y,dst,128,0,0,h,threadIdx.x/32);
    } else {
        radiance::decode_q8::merge_tail<128,32,true>(
            p,gate,reinterpret_cast<float*>(dst),splits,128,130,2,0,128,0);
    }
}
