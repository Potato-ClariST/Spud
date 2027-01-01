// Compare descriptor addressing and issue order with the current MMVQ grids.
// The selector's work is NOT included here. Measure it also in generation.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#include "experts.hpp"
#define IQ4 GGML_TYPE_IQ4_XS,VDR_IQ4_XS_Q8_1_MMVQ,vec_dot_iq4_xs_q8_1
#define Q4 GGML_TYPE_Q4_K,VDR_Q4_K_Q8_1_MMVQ,vec_dot_q4_K_q8_1
#define Q8 GGML_TYPE_Q8_0,VDR_Q8_0_Q8_1_MMVQ,vec_dot_q8_0_q8_1
#define ARGS const void*const* w,const U* ids,const block_q8_1* x,float* y
// w[0..3] shared, then three arrays of 8 slot addresses
KERNEL void gu_old(ARGS) {
    routed_gu_impl<IQ4>(w[0],w[1],w+3,w+11,nullptr,nullptr,EXPERT_TABLE,ids,x,y);
}
KERNEL void down_old(ARGS) {
    routed_down_impl<Q4>(w[2],w+19,nullptr,EXPERT_TABLE,ids,x,y);
}

template<int Batch,bool Direct,bool Pair>
__device__ __forceinline__ void quads(ARGS) {
    constexpr U Ranks=Pair?18:9, Rows=Pair?512:2048, K=Pair?2048:512;
    // Consecutive bundles of row quads per rank. Rank-major writes and
    // reduction order are independent of the issue schedule.
    const U part=(blockIdx.x/Batch)%Ranks;
    const U bx=(blockIdx.x/(Ranks*Batch))*Batch+blockIdx.x%Batch;
    const U r=Pair?part/2:part;
    const U m=Pair?part%2:2;
    auto src=x+(Pair?0:r*16);
    float* dest=y+part*Rows;
    if (!r) {
        spud_mmvq<Q8>(w[m],src,dest,K,Rows,0,bx);
    } else {
        const U id=Direct?r-1:ids[r-1];
        auto base=w[3+m*8+id];
        if constexpr(Pair) spud_mmvq<IQ4>(base,src,dest,K,Rows,0,bx);
        else spud_mmvq<Q4>(base,src,dest,K,Rows,0,bx);
    }
}

#define TRY(N,D,B) \
KERNEL void gu_##N(ARGS){quads<B,D,true>(w,ids,x,y);} \
KERNEL void down_##N(ARGS){quads<B,D,false>(w,ids,x,y);}
TRY(a1,false,1)
TRY(a4,false,4)
TRY(a16,false,16)
TRY(d1,true,1)
TRY(d2,true,2)
TRY(d4,true,4)
TRY(d8,true,8)
TRY(d32,true,32)
