#pragma once
#include "dense_math.hpp"
KERNEL void dense_norm_pack(const float*x,const float*gain,block_q8_1*dst,block_q8_1*ds,
        U k,U layout,U stride,U dual,U eps,U offset){
    U row=blockIdx.x;x+=row*k;
    const double sum=spud::rms::squares<256>(k,[&](U i){return x[i];});
    float inv=dense::rms_scale(sum,k,__uint_as_float(eps));
    for(U i=threadIdx.x;i<k;i+=256){
        float z=spud::rms::value_first(x[i],inv,gain[i]+__uint_as_float(offset));
        pack_wave(z,dst,k,layout,stride,row,i/32);
        if(dual)pack_wave(z,ds,k,2,stride,row,i/32);
    }
}
// Gate and up of one row with their SwiGLU. The dots, their order and the wave
// reduction are those of spud_mmvq, which serves every other single row.
template<ggml_type T,int VDR,auto Dot>
__device__ __forceinline__ void pair_row(const void*gate,const void*up,const block_q8_1*x,float*out,U k){
    constexpr U lanes=ggml_cuda_type_traits<T>::qi/VDR,qk=ggml_cuda_type_traits<T>::qk;
    static_assert(32%lanes==0);
    U lane=threadIdx.x,first=blockIdx.x*(k/qk);
    float a=0,b=0;
    #pragma unroll 2
    for(U i=lane/lanes;i<k/qk;i+=32/lanes){
        a+=Dot(gate,x+i*(qk/32),first+i,VDR*(lane%lanes));
        b+=Dot(up,x+i*(qk/32),first+i,VDR*(lane%lanes));
    }
    a=wave_sum(a);b=wave_sum(b);
    if(!lane)out[blockIdx.x]=(a*dense::sigmoid(a))*b;
}
#define PAIR(name,type,dot) \
KERNEL void pair_##name(const void*gate,const void*up,const block_q8_1*x,float*y,U k){ \
    pair_row<GGML_TYPE_##type,VDR_##type##_Q8_1_MMVQ,vec_dot_##dot##_q8_1>(gate,up,x,y,k); \
}
SPUD_QUANTS(PAIR)
#undef PAIR
