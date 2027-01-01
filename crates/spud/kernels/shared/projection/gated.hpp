#pragma once
// Pair two native matrices in the two halves of one LDS panel. Both dot
// products use the same FP16 activation and K16 accumulation order. Their
// only consumer is the next projection's 16-column packed FP16 operand.
namespace spud::projection {
template<class Product>
struct Gated {
    using P=Product;
    using D=typename P::Decoder;
    static_assert(P::Height==64 && P::Banks==2);
    static constexpr U Seg=P::Steps*16;

    template<bool Whole, bool Alternate>
    __device__ __forceinline__ static void write(H *out,const typename P::Sum& sum,
                                                U count,U row,U tok,U skip,U tid) {
        const U c=tid%16,hi=(tid/16)%2;
#pragma unroll
        for(U t=0;t<P::Span/16;++t)
#pragma unroll
            for(U e=0;e<8;++e){
                const U slot=16*t+8*hi+e;
                if(!Whole && slot<skip)continue;
#pragma unroll
                for(U r=0;r<2;++r){
                    const float a=p16::settle(sum[Alternate?2*r:r][t][e]*p16::OUT);
                    const float b=p16::settle(sum[Alternate?2*r+1:r+2][t][e]*p16::OUT);
                    const float sigmoid=1.f/(1.f+expf(-a));
                    out[(size_t(row/16+r)*count+tok+slot)*16+c]=H((a*sigmoid*b)*p16::XS);
                }
            }
    }

    template<bool Alternate>
    __device__ __forceinline__ static void run(
        const B* gate,const B* up,const H* x,H* out,U rows,U cols,U count,U first){
        __shared__ __align__(16) typename P::Panel tile[2];
        const U tid=threadIdx.x, row=blockIdx.x*32;
        const U own=first+blockIdx.y*(P::Threads/32*P::Span)+tid/32*P::Span;
        if(count<P::Span || blockDim.x!=P::Threads || rows%32 || cols%256 || row>=rows)return;
        const U tok=min(own,count-P::Span);
        const size_t stride=D::row_bytes(cols);
        constexpr U group=P::Threads/4;
        const U fragment=tid/group;
        const bool upper=Alternate?fragment%2:fragment/2;
        const U offset=Alternate?fragment/2:fragment%2;
        const B* w=(upper?up:gate)+stride*(row+offset*16);
        typename P::Sum sum={};
        D block;
        block.fetch(w,stride,0,16,0,tid%group);
        block.decode(0,tid,tile[0]);
#pragma unroll 1
        for(U k=0;k<cols;k+=Seg){
            U bank=(k/Seg)%2;
            P::sync();
            if(k+Seg<cols)block.fetch(w,stride,0,16,k+Seg,tid%group);
            if(own<count)P::stream(tile[bank],x+size_t(k)*count+16*(tok+tid%16)+8*(tid/16%2),sum,count,tid);
            if(k+Seg<cols)block.decode(k+Seg,tid,tile[bank^1]);
        }
        if(own>=count)return;
        if(tok==own)write<true,Alternate>(out,sum,count,row,tok,0,tid);
        else write<false,Alternate>(out,sum,count,row,tok,own-tok,tid);
    }
};
}
