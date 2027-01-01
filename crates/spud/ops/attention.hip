// The dense and the listed positions of every model but Qwen4, on attention.hpp.
// Each wave owns 16 (query, head) columns. Waves share a K/V tile in LDS.
#include "attention.hpp"
namespace dense {
using H8=radiance::H;
using F8=radiance::F;
using radiance::wmma;
__device__ __forceinline__ H8 unpack8(const B*p,U offset){
    return radiance::octet(p+34*(offset/32),offset%32);
}

// Only captured, fixed-geometry transformer decode uses the sentinel.
// A kernel on the same stream updates it before each graph launch.
__device__ U graph_position;
KERNEL void set_decode_position(U first) {
    if (!threadIdx.x) graph_position=first;
}

struct Cache {B*live;const B*pending;U bytes,window;};
KERNEL void op_commit(const Cache*layers,U first,U rows){
    Cache c=layers[blockIdx.y];
    U i=blockIdx.x;
    if(c.window && rows-i>c.window)return;
    U pos=first+i;
    B*dst=c.live+size_t(c.window?pos%c.window:pos)*c.bytes;
    for(U j=threadIdx.x;j<c.bytes;j+=blockDim.x)dst[j]=c.pending[i*c.bytes+j];
}
// Dense rows see their prefix, or the last `window` positions of it. A listed row
// sees the positions `ids` names, `~0` for none.
template<U D,bool Shared,bool Listed=false,bool Split=false>
__device__ __forceinline__ void attend(const float*q,const B*cache,const B*pending,const U*ids,
        float*partial,U first,U window,U listed,U splits,U rows,U heads,U kvheads,U scale,U cap,
        const B*suffix=nullptr,U cut=0){
    if (first == ~0u) first=graph_position;
    U group=heads/kvheads,kv=blockIdx.x%kvheads,part=blockIdx.x/kvheads;
    U cols=min(group,16u),bank=part%(group/cols);
    part/=group/cols;
    // Listed rows cannot share a wave. Replicate the unused query columns
    // until both WMMA products finish, then suppress their stores.
    U count=Listed?1:blockDim.x/2/cols;
    U c=threadIdx.x%16,hi=threadIdx.x%32/16;
    U start=blockIdx.y*count,row=Listed?start:start+(threadIdx.x/32*16+c)/cols;
    U head=kv*group+bank*cols+c%cols,pos=first+row;
    U left=!Listed&&window?first+start+1-min(window,first+start+1):0;
    U right=Listed?listed:first+min(rows,start+count);
    U stride=kvheads*(D/32)*34;
    U seen=min(row,rows-1);
    q+=(size_t(seen)*heads+head)*D;
    if constexpr(Listed)ids+=size_t(seen)*listed;
    const auto source=[&](U index){
        U logical=min(index,right-1);
        if constexpr(Listed){
            logical=ids[logical];
            if(logical==~0u)logical=0;
        }
        const B*src;
        if constexpr(Split){
            static_assert(!Listed);
            src=logical>=first?pending+size_t(logical-first)*stride*2:
                logical>=cut?suffix+size_t(logical-cut)*stride*2:cache+size_t(logical)*stride*2;
        }else{
            src=logical>=first?pending+size_t(logical-first)*stride*2:
                cache+size_t(!Listed&&window?logical%window:logical)*stride*2;
        }
        return src+kv*(D/32)*34;
    };
    H8 qf[D/16];F8 acc[D/16]={};
    #pragma unroll
    for(U j=0;j<D/16;j++){
        #pragma unroll
        for(U e=0;e<8;e++)qf[j][e]=q[j*16+8*hi+e];
    }
    __shared__ _Float16 key[Shared?16:1][D+4],value[16][D+4];
    float peak=radiance::LOWEST,mass=0,soft=__uint_as_float(cap);
    for(U base=left+part*16;base<right;base+=16*splits){
        F8 scores={};
        if constexpr(Shared){
            // Adjacent lanes load neighboring subblocks of the same KV head.
            for(U z=threadIdx.x;z<16*D/8;z+=blockDim.x){
                U col=z/(D/8),d=z%(D/8)*8;
                const B*src=source(base+col);
                H8 a=unpack8(src,d),b=unpack8(src+stride,d);
                __builtin_memcpy(&key[col][d],&a,16);
                __builtin_memcpy(&value[col][d],&b,16);
            }
            __syncthreads();
            #pragma unroll
            for(U j=0;j<D/16;j++){
                H8 a;
                __builtin_memcpy(&a,&key[c][j*16+hi*8],16);
                scores=wmma(a,qf[j],scores);
            }
        }else{
            // Decode has one wave. Feed K directly to WMMA and stage V only.
            const B*src=source(base+c);
            #pragma unroll
            for(U j=0;j<D/16;j++){
                U d=j*16+hi*8;
                H8 v=unpack8(src+stride,d);
                __builtin_memcpy(&value[c][d],&v,16);
                scores=wmma(unpack8(src,d),qf[j],scores);
            }
            __syncthreads();
        }
        #pragma unroll
        for(U e=0;e<8;e++){
            U index=base+8*hi+e;
            float score=scores[e]*__uint_as_float(scale);
            bool ok;
            if constexpr(Listed)ok=index<listed&&ids[index]!=~0u;
            else{
                if(soft>0)score=soft*tanhf(score/soft);
                ok=index<=pos&&(!window||pos-index<window);
            }
            scores[e]=radiance::masked_log2(score,ok);
        }
        const H8 weights=radiance::probabilities<false>(scores,peak,mass,acc);
        #pragma unroll
        for(U j=0;j<D/16;j++){
            H8 v;
            #pragma unroll
            for(U e=0;e<8;e++)v[e]=value[8*hi+e][j*16+c];
            acc[j]=wmma(v,weights,acc[j]);
        }
        __syncthreads();
    }
    mass=radiance::complete_mass(mass);
    if(row>=rows||(Listed&&c>=cols))return;
    float*p=partial+((size_t(row)*heads+head)*splits+part)*(D+2);
    if(!hi){p[0]=peak;p[1]=mass;}
    #pragma unroll
    for(U j=0;j<D/16;j++){
        #pragma unroll
        for(U e=0;e<8;e++)p[2+j*16+hi*8+e]=acc[j][e];
    }
}
#define ATTN(name,d,shared) KERNEL void name(const float*q,const B*k,const B*p,float*out,U first,U window,U splits,U rows,U heads,U kv,U scale,U cap){attend<d,shared>(q,k,p,nullptr,out,first,window,0,splits,rows,heads,kv,scale,cap);}
ATTN(op_attn_64,64,true)
ATTN(op_attn_128,128,true)
ATTN(op_attn_256,256,true)
ATTN(op_attn_512,512,true)
ATTN(op_wave_64,64,false)
ATTN(op_wave_128,128,false)
ATTN(op_wave_256,256,false)
ATTN(op_wave_512,512,false)
#undef ATTN
#ifdef SPUD_MATRIX_TRIAL
#define SUFFIX_ATTN(name,shared) \
KERNEL void name(const float*q,const B*k,const B*p,float*out,U first,const B*tail, \
        U cut,U splits,U rows,U heads,U kv,U scale,U cap){ \
    attend<128,shared,false,true>(q,k,p,nullptr,out,first,0,0,splits,rows,heads,kv,scale,cap,tail,cut); \
}
SUFFIX_ATTN(op_attn_suffix128,true)
SUFFIX_ATTN(op_wave_suffix128,false)
#undef SUFFIX_ATTN
#endif
// One wave and one query row per workgroup, since every row lists its own.
KERNEL void op_sparse_wave_256(const float*q,const B*k,const B*p,const U*ids,float*out,
        U first,U listed,U splits,U rows,U heads,U kv,U scale){
    attend<256,false,true>(q,k,p,ids,out,first,0,listed,splits,rows,heads,kv,scale,0);
}
}
