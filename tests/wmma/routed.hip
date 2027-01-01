// Fused gate, up and SwiGLU. Use the production FP16 descriptors and down-operand layout.
#include "tiles.hip"

namespace routed {
using namespace tiles;
template<U Q>
__device__ __forceinline__ void gather(const Panel* src, U nt, U pair, U j, Panel (&dst)[2][4]) {
    U wave=threadIdx.x/32, lane=threadIdx.x%32;
#pragma unroll
    for (U g=0;g<2;++g) {
        const Panel& p=src[size_t(j+g)*nt+pair/16];
        auto& a=dst[g][wave];
        a.q[lane]=p.q[lane/16*16+pair%16];
        if (lane<16) reinterpret_cast<float*>(a.scale)[lane]=
            reinterpret_cast<const float*>(p.scale)[pair%16];
        if constexpr (affine<Q>) {
            if (lane<16) reinterpret_cast<float*>(a.sum)[lane]=
                reinterpret_cast<const float*>(p.sum)[pair%16];
        }
    }
}

template<U Q>
__device__ __forceinline__ void gate_up(const Byte* gate,const Byte* up,const Panel* src,
                                       _Float16* out,U k,U rows,U n,U tokens,
                                       const uint3* desc,const U* pairs) {
    const uint3 run=desc[blockIdx.y];
    if (!run.z) return;
    const U wave=threadIdx.x/32,lane=threadIdx.x%32,h=lane/16,c=lane%16;
    const U row=blockIdx.x*64+wave*16+c;
    const size_t offset=size_t(run.x)*rows+row;
    const U input=pairs[run.y+min(16*wave+c,run.z-1)]>>8;
    const U nt=(tokens+15)/16;
    __shared__ Panel stage[2][2][4];
    Vec acc[2][4]={};
    gather<Q>(src,nt,input,0,stage[0]);
#pragma unroll 1
    for (U j=0;j<k/32;j+=2) {
        U at=(j>>1)&1;
        __syncthreads();
        if (j+2<k/32) gather<Q>(src,nt,input,j+2,stage[at^1]);
        // Load and decode once per projection and 64 columns. Keep scales separate.
        Weight left[2]={fetch<Q>(gate,offset,k,j,h),fetch<Q>(up,offset,k,j,h)};
        Weight right[2]={fetch<Q>(gate,offset,k,j+1,h),fetch<Q>(up,offset,k,j+1,h)};
#pragma unroll
        for(U t=0;t<4;++t) {
            if (16*t>=run.z) continue;
            const Panel& a=stage[at][0][t];
            const Panel& b=stage[at][1][t];
            Vec sa={},sb={};
            if constexpr (affine<Q>) {sa=a.sum[h]; sb=b.sum[h];}
#pragma unroll
            for (U m=0;m<2;++m) {
                auto za=multiply<Q>(a.q[lane],left[m]);
                auto zb=multiply<Q>(b.q[lane],right[m]);
                Vec tmp=restore<Q>(acc[m][t],za,left[m],a.scale[h],sa);
                acc[m][t]=restore<Q>(tmp,zb,right[m],b.scale[h],sb);
            }
        }
    }
    out+=size_t(row/64)*n*64+row%64;
#pragma unroll
    for(U t=0;t<4;++t)
#pragma unroll
        for(U e=0;e<8;++e) {
            U index=16*t+8*h+e;
            float g=acc[0][t][e];
            float v=g*(acc[1][t][e]*p16::XS)/(1.f+expf(-g));
            if (index<run.z) out[size_t(run.y+index)*64]=p16::settle(_Float16(v));
        }
}
}
#ifdef SPUD_L0_ACTIVE_ROWS
#include "route_registers.hpp"
#define I8_ROUTE routed::register_tiles
#else
#define I8_ROUTE routed::gate_up
#endif
#define ROUTED(q,weights) \
P16_GATE_UP(route_fp_##q,weights) \
KERNEL __launch_bounds__(128) void route_i8_##q( \
  const unsigned char* g,const unsigned char* u,const tiles::Panel* src,_Float16* out, \
  U k,U rows,U n,U tokens,const uint3* desc,const U* pairs) { \
  I8_ROUTE<q>(g,u,src,out,k,rows,n,tokens,desc,pairs); }
ROUTED(4,Tuned<p16::Q4_K>)
ROUTED(5,Tuned<p16::Q5_K>)
ROUTED(7,Tuned<p16::IQ4_XS>)
ROUTED(10,Any<10>)
ROUTED(12,Any<12>)
#undef ROUTED
#undef I8_ROUTE
