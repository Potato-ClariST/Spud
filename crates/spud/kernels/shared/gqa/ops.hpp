// Optional, single-split transformer prompt adapters. Include after gqa.hpp.
// The host selects these symbols only for groups of exactly sixteen heads.
#pragma once
namespace radiance::shared_gqa {
template<int D, bool Listed, bool Packed=false>
struct Transformer {
    static_assert(D==128 || D==256);
    static constexpr int columns=16, frags=D/16, slots=32, waves=Listed ? 1 : 4;
    static constexpr bool paired=false, linear=false;
    const float* q;
    const Octet* live;
    const Octet* pending;
    const U* ids;
    U first, left, right, window, slot, shorter, limit, values_offset;
    float scale, cap;

    __device__ __forceinline__ const Octet* key(U p) const {
        // Match the original padding operand, including sentinel lookups.
        U logical=min(left+p,right-1);
        if constexpr (Listed) {
            logical=ids[logical];
            if (logical==~0u) logical=0;
        }
        const U stride=2*values_offset;
        if (logical>=first) return pending+size_t(logical-first)*stride;
        const U where=(!Listed && window) ? logical%window : logical;
        return live+size_t(where)*stride;
    }
    __device__ __forceinline__ H query(int f, U hi) const {
        return __builtin_convertvector(*reinterpret_cast<const F*>(q+16*f+8*hi),H);
    }
    __device__ static __forceinline__ void direct(const Octet* p, U hi, H (&v)[2]) {
        if constexpr (Packed) {
            kv16<false>(p,hi,v);
            return;
        }
        v[0]=octet(p,8*hi);
        v[1]=octet(p,16+8*hi);
    }
    __device__ static __forceinline__ void expand(const Q8::Fragment& f, H (&v)[2]) {
        const Octet* p=reinterpret_cast<const Octet*>(&f);
        if constexpr (Packed) {
            kv16<true>(p,0,v);
            return;
        }
        v[0]=octet(p,0);
        v[1]=octet(p,8);
    }
    template<bool Tail, int N>
    __device__ __forceinline__ H weights(F score, U base, float& ref, float& mass, F (&acc)[N]) const {
#pragma clang fp contract(off)
        const U row=blockIdx.y*waves+threadIdx.x/32, pos=first+row;
        const U hi=slot/16;
#pragma unroll
        for (U e=0; e<8; ++e) {
            U index=left+base+8*hi+e;
            float x=score[e]*scale;
            bool valid;
            if constexpr (Listed) {
                valid=index<right && ids[index]!=~0u;
            } else {
                if (cap>0.f) x=cap*tanhf(x/cap);
                valid=index<=pos && (!window || pos-index<window);
            }
            score[e]=valid ? x*1.44269504089f : -INFINITY;
        }
        // gqa16.hip includes attention.hpp with contraction disabled, whereas
        // the prompt module has already instantiated those primitives under
        // the compiler default. Preserve its separate mass multiply and first
        // add in this lexical scope, including the intermediate FP32 rounding.
        float peak=-INFINITY;
#pragma unroll
        for (int e=0; e<8; ++e) peak=fmaxf(peak,score[e]);
        const float next=fmaxf(ref,fmaxf(peak,__shfl_xor(peak,16,32)));
        const float alpha=exp2f(ref-next);
#pragma unroll
        for (int j=0; j<N; ++j) acc[j]*=alpha;
        mass*=alpha;
        ref=next;
        H prob;
#pragma unroll
        for (int e=0; e<8; ++e) {
            const float p=exp2f(score[e]-ref);
            prob[e]=p;
            mass+=p;
        }
        return prob;
    }
    template<bool Fold, int N>
    __device__ __forceinline__ void store(float* dst, float ref, float mass, F (&acc)[N]) const {
        static_assert(!Fold && N==frags);
        const U hi=slot/16;
        if (!hi) { dst[0]=ref; dst[1]=mass; }
        // D+2 rows are only eight-byte aligned.
#pragma unroll
        for (int i=0; i<N; ++i) __builtin_memcpy(dst+2+16*i+8*hi,&acc[i],sizeof(F));
    }
};

// Dense rows in an existing four-wave CTA visit the same K/V range. Each
// wave stages one Q8 group, transposing V once before all queries consume it.
template<bool Stash, class Layout>
__device__ __forceinline__ void cooperate(const Layout& src, float* dst, bool valid) {
    constexpr int N=Layout::frags;
    constexpr int Keep=Stash ? N/2 : N;
    static_assert(Layout::waves==4 && N%8==0);
    const U wave=threadIdx.x/32, slot=threadIdx.x%32, c=slot%16, hi=slot/16;
    __shared__ H key[N][32], val[N][32];
    H local[Keep];
    H (*stored)[32]=nullptr;
    if constexpr (Stash) {
        __shared__ H other[4][N-Keep][32];
        stored=other[wave];
    }
#pragma unroll
    for (int i=0; i<N; ++i) {
        H q=src.query(i,hi);
        if (i<Keep) local[i]=q;
        else stored[i-Keep][slot]=q;
    }
    H identity;
#pragma unroll
    for (U e=0; e<8; ++e) identity[e]=8*hi+e==c ? _Float16(1.f) : _Float16(0.f);
    F acc[N]={};
    float ref=LOWEST, mass=0.f;
#pragma unroll 1
    for (U base=0; base<src.limit; base+=16) {
        const Octet* p=src.key(base+c);
#pragma unroll
        for (int n=0; n<N/8; ++n) {
            const U group=wave+4*n;
            const Octet* k=p+group*Q8::bytes;
            const Octet* v=k+src.values_offset;
            H a[2],b[2];
            src.direct(k,hi,a);
            src.direct(v,hi,b);
            const float factor=float(*reinterpret_cast<const _Float16*>(v));
            const bool ordinary=!__any(!(fabsf(factor)<=65504.f/128.f));
#pragma unroll
            for (int i=0; i<2; ++i) {
                key[2*group+i][slot]=a[i];
                val[2*group+i][slot]=safe_transpose(b[i],identity,ordinary);
            }
        }
        __syncthreads();
        F score={};
#pragma unroll
        for (int i=0; i<N; ++i) {
            const H q=i<Keep ? local[i] : stored[i-Keep][slot];
            score=wmma(key[i][slot],q,score);
        }
        const H prob=src.template weights<false>(score,base,ref,mass,acc);
#pragma unroll
        for (int i=0; i<N; ++i) acc[i]=wmma(val[i][slot],prob,acc[i]);
        __syncthreads();
    }
    mass+=__uint_as_float(wave_partner<16>(__float_as_uint(mass)));
    if (valid) src.template store<false>(dst,ref,mass,acc);
}

template<int D, bool Listed, int K, int V, bool Packed=false, bool Cooperative=false, bool Stash=false>
__device__ __forceinline__ void transformer(const float* q, const Octet* live,
    const Octet* pending, const U* ids, float* dst, U first, U window, U listed,
    U splits, U rows, U heads, U kv_heads, U scale, U cap) {
    using Layout=Transformer<D,Listed,Packed>;
    static_assert(!Cooperative || !Listed);
    // Unsupported dispatches leave L0 sentinels intact.
    if (splits!=1 || first==~0u || heads!=16*kv_heads || (Listed && !listed) ||
        blockDim.x!=Layout::waves*32 || gridDim.x!=kv_heads) return;
    const U start=blockIdx.y*Layout::waves, row=start+threadIdx.x/32;
    if (start>=rows || (!Cooperative && row>=rows)) return;
    const U slot=threadIdx.x%32, h=blockIdx.x*16+slot%16;
    const U left=!Listed && window ? first+start+1-min(window,first+start+1) : 0;
    const U right=Listed ? listed : first+min(rows,start+Layout::waves);
    // Every lane of the last full WMMA uses the clamped original KV row.
    // The score mask at reduction time excludes padded and sentinel slots.
    const U span=(right-left+15)&~15u;
    constexpr U bytes=D/Q8::block*Q8::bytes;
    const U bias=blockIdx.x*bytes;
    const size_t item=size_t(min(row,rows-1))*heads+h;
    if constexpr (Listed) ids+=size_t(row)*listed;
    Layout src{q+item*D,live+bias,pending+bias,ids,first,left,right,window,slot,
               span,span,kv_heads*bytes,__uint_as_float(scale),__uint_as_float(cap)};
    if constexpr (Cooperative) cooperate<Stash>(src,dst+item*(D+2),row<rows);
    else attend<K,V,false,false>(src,dst+item*(D+2));
}
}

#define SPUD_GQA_DENSE(label,d,k,v,packed,coop,stash) \
KERNEL void __launch_bounds__(128) gqa_shared_##label(const float* q, const unsigned char* live, \
    const unsigned char* pending, float* dst, U first, U window, U splits, U rows, U heads, \
    U kv_heads, U scale, U cap) { \
    radiance::shared_gqa::transformer<d,false,k,v,packed,coop,stash>(q,live,pending,nullptr,dst,first,window,0, \
        splits,rows,heads,kv_heads,scale,cap); \
}
#define SPUD_GQA_LISTED(label,k,v,packed) \
KERNEL void __launch_bounds__(32) gqa_shared_##label(const float* q, const unsigned char* live, \
    const unsigned char* pending, const U* ids, float* dst, U first, U listed, U splits, U rows, \
    U heads, U kv_heads, U scale) { \
    radiance::shared_gqa::transformer<256,true,k,v,packed>(q,live,pending,ids,dst,first,0,listed, \
        splits,rows,heads,kv_heads,scale,0); \
}
SPUD_GQA_DENSE(d128,128,2,2,false,false,false)
SPUD_GQA_DENSE(d128_k4,128,4,2,false,false,false)
SPUD_GQA_DENSE(d256,256,4,4,false,false,false)
SPUD_GQA_LISTED(list256,4,4,false)
SPUD_GQA_LISTED(list256_k2,2,4,false)
SPUD_GQA_DENSE(d128_tile,128,2,2,true,true,false)
SPUD_GQA_DENSE(d256_tile,256,4,4,true,true,false)
SPUD_GQA_DENSE(d256_stash,256,4,4,true,true,true)
SPUD_GQA_LISTED(list256_pack,4,4,true)
SPUD_GQA_LISTED(list256_pack2,2,4,true)
#undef SPUD_GQA_DENSE
#undef SPUD_GQA_LISTED
