#include "kernels/shared/iq/two.hpp"
#pragma once
// Same native operand and 16x16x16 accumulation order. Keep one activation
// fragment alive across the next bank publication instead of restarting the
// global load queue every 128 columns.
namespace flow {
using namespace p16;
using p16::H;
using namespace spud_iq3_dense;
using spud::projection::Two;
template<U Q,bool Cached=true> using Unpack=std::conditional_t<Q==11,Two<Cached>,
     spud_iq3_dense::Decoder<Q,64,128,256,true>>;
template<U Q,int Mode,bool Lut=true>
__device__ __forceinline__ void run(const B* data,const H* x,float* out,U rows,U cols,U n,U first){
    using D=Unpack<Q,Lut>;
    using P=spud::projection::Product<Q,4,4,8,128,false,1,D>;
    __shared__ __align__(16) typename P::Panel tile[2];
    if (n<64 || cols%256 || rows%64 || blockDim.x!=256) return;
    if constexpr(Mode==0){
        P::template run<true>(data,x,out,rows,cols,n,first,tile);
        return;
    }
    const U tid=threadIdx.x, row=blockIdx.x*64+first;
    const U own=blockIdx.y*512+tid/32*64, tok=min(own,n-64);
    const U c=tid%16,h=tid%32/16;
    const size_t stride=D::row_bytes(cols);
    D weights;
    typename P::Sum sum={};
    H8 a[4];
    auto load=[&](U k,H8 (&v)[4]){
        const H* base=x+size_t(k)*n+16*(tok+c)+h*8;
#pragma unroll
        for(U t=0;t<4;++t)v[t]=*reinterpret_cast<const H8*>(base+256*t);
    };
    weights.fetch(data,stride,row,rows,0,tid);
    load(0,a);
    weights.decode(0,tid,tile[0]);
#pragma unroll 1
    for(U k=0;k<cols;k+=128){
        const U bank=(k/128)%2;
        if constexpr(Mode==1 || Mode==3) P::sync();
        if(k+128<cols)weights.fetch(data,stride,row,rows,k+128,tid);
        if constexpr(Mode==2 || Mode==4) P::sync();
        if constexpr(Mode==3) if(k+128<cols)weights.decode(k+128,tid,tile[bank^1]);
        // Idle waves still publish their share of the next panel.
        if(own<n){
#pragma unroll
            for(U j=0;j<8;++j){
                H8 v[4],next[4];
                load(min(k+j*16+16,cols-16),next);
#pragma unroll
                for(U r=0;r<4;++r)v[r]=*reinterpret_cast<const H8*>(&tile[bank][j][r*16+c][h*8]);
                if constexpr(Mode!=4)__builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for(U r=0;r<4;++r)
#pragma unroll
                    for(U t=0;t<4;++t)sum[r][t]=mma(a[t],v[r],sum[r][t]);
                if constexpr(Mode!=4)__builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for(U t=0;t<4;++t)a[t]=next[t];
            }
        }
        if constexpr(Mode!=3) if(k+128<cols)weights.decode(k+128,tid,tile[bank^1]);
    }
    if(own>=n)return;
    if(tok==own)P::template write<true>(out,sum,rows,row,tok,0,64,tid);
    else P::template write<false>(out,sum,rows,row,tok,own-tok,64,tid);
}
}
