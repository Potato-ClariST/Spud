// Only active 16-row subtiles gather input. One wave keeps both projections
// and the two adjacent independent K-groups in registers. No per-block gather.
#pragma once
namespace routed {
using namespace tiles;
struct Row {
    tiles::Fragment fragment;
    Vec d,s;
};

template<U Q>
__device__ __forceinline__ Row fetch_row(const Panel* src, U nt, U token, U j, U h) {
    const auto& p=src[size_t(j)*nt+token/16];
    const U l=token%16;
    const float d=reinterpret_cast<const float*>(p.scale)[l];
    float s=0;
    if constexpr (affine<Q>) s=reinterpret_cast<const float*>(p.sum)[l];
    Row row;
    row.fragment=p.q[16*h+l];
#pragma unroll
    for (U e=0;e<8;++e) {
        row.d[e]=__shfl(d,8*h+e,32);
        row.s[e]=affine<Q> ? __shfl(s,8*h+e,32) : 0.f;
    }
    return row;
}

template<U Q, U T>
__device__ __forceinline__ void active(const Byte* gate,const Byte* up,const Panel* src,
                                      _Float16* out,U k,U rows,U n,U tokens,
                                      const uint3 run,const U* pairs) {
    const U lane=threadIdx.x%32,h=lane/16,c=lane%16;
    const U row=blockIdx.x*64+(threadIdx.x/32)*16+c;
    const size_t offset=size_t(run.x)*rows+row;
    const U nt=(tokens+15)/16;
    U tok[T];
#pragma unroll
    for(U t=0;t<T;++t) tok[t]=pairs[run.y+min(16*t+c,run.z-1)]>>8;
    Vec acc[2][T]={};
#pragma unroll 1
    for (U j=0;j<k/32;j+=2) {
        Weight wa[2]={fetch<Q>(gate,offset,k,j,h),fetch<Q>(up,offset,k,j,h)};
        Weight wb[2]={fetch<Q>(gate,offset,k,j+1,h),fetch<Q>(up,offset,k,j+1,h)};
#pragma unroll
        for(U t=0;t<T;++t) {
            Row a=fetch_row<Q>(src,nt,tok[t],j,h);
            Row b=fetch_row<Q>(src,nt,tok[t],j+1,h);
#pragma unroll
            for (U m=0;m<2;++m) {
                auto za=multiply<Q>(a.fragment,wa[m]);
                auto zb=multiply<Q>(b.fragment,wb[m]);
                Vec tmp=restore<Q>(acc[m][t],za,wa[m],a.d,a.s);
                acc[m][t]=restore<Q>(tmp,zb,wb[m],b.d,b.s);
            }
        }
    }
    out+=size_t(row/64)*n*64+row%64;
#pragma unroll
    for(U t=0;t<T;++t)
#pragma unroll
        for(U e=0;e<8;++e) {
            U pos=16*t+8*h+e;
            if (pos>=run.z) continue;
            const float g=acc[0][t][e];
            float v=g*(acc[1][t][e]*p16::XS)/(1.f+expf(-g));
            out[size_t(run.y+pos)*64]=p16::settle(_Float16(v));
        }
}

template<U Q>
__device__ __forceinline__ void register_tiles(const Byte* gate,const Byte* up,const Panel* src,
                                               _Float16* out,U k,U rows,U n,U tokens,
                                               const uint3* desc,const U* pairs) {
    const uint3 run=desc[blockIdx.y];
    if (!run.z) return;
    if (run.z<=16) active<Q,1>(gate,up,src,out,k,rows,n,tokens,run,pairs);
    else if (run.z<=32) active<Q,2>(gate,up,src,out,k,rows,n,tokens,run,pairs);
    else if (run.z<=48) active<Q,3>(gate,up,src,out,k,rows,n,tokens,run,pairs);
    else active<Q,4>(gate,up,src,out,k,rows,n,tokens,run,pairs);
}
}
