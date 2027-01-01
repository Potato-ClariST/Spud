#pragma once
#include "../projection/gated.hpp"
#include "two.hpp"
KERNEL __launch_bounds__(256) void iqd_stream_11(
        const unsigned char* data,const _Float16* x,float* dst,U rows,U cols,U count,U first) {
    using D=spud::projection::Two<true>;
    using P=spud::projection::Product<11,4,4,8,128,false,1,D>;
    __shared__ __align__(16) typename P::Panel banks[P::Banks];
    if (blockDim.x!=256 || count<P::Span || cols%256) return;
    P::template run<true>(data,x,dst,rows,cols,count,first,banks);
}

#define SPUD_GATE_PAIR(Name,T,W,K,A) \
KERNEL __launch_bounds__(32*W) void Name( \
    const unsigned char* gate,const unsigned char* up,const _Float16* x,_Float16* dst, \
    U rows,U cols,U count,U first){ \
    using D=spud_iq3_dense::Decoder<10,64,K,32*W,true>; \
    using P=spud::projection::Product<10,4,T,W,K,false,1,D>; \
    spud::projection::Gated<P>::template run<A>(gate,up,x,dst,rows,cols,count,first); \
}
SPUD_GATE_PAIR(iqd_pair_512,4,8,128,false)
SPUD_GATE_PAIR(iqd_pair_384,3,8,128,false)
SPUD_GATE_PAIR(iqd_pair_256,4,4,64,false)
SPUD_GATE_PAIR(iqd_pair_192,3,4,64,false)
SPUD_GATE_PAIR(iqd_pair_128,2,4,64,false)
#undef SPUD_GATE_PAIR
