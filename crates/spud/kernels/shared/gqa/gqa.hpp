// Shared, opt-in Wave32 Q8 attention. Include after the existing attention
// primitives. The caller supplies query layout, masking and output policy.
// Adapted from Spud attention.hpp and gqa.hip, derived from Radiance
// a0958bd6, Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
#pragma once

namespace radiance::shared_gqa {
using Octet = unsigned char;
struct Q8 {
    static constexpr int block = 32, bytes = 34;
    struct Fragment {
        _Float16 scale;
        unsigned short codes[8];
    };
    static_assert(sizeof(Fragment) == 18);
};

// Two lanes read one position, each consuming half of the signed codes.
// Linear loads are the prompt layout. The alternate octet order follows
// kernels which traverse K in complete 16-element steps.
template<bool Linear, bool ShareScale>
struct ReadQ8 : Q8 {
    static constexpr bool shares = ShareScale;
    __device__ static __forceinline__ void codes(const Octet* p, U hi, Fragment& f) {
        if constexpr (Linear) {
            __builtin_memcpy(f.codes,p+2+16*hi,16);
        } else {
            __builtin_memcpy(f.codes,  p+2+8*hi,8);
            __builtin_memcpy(f.codes+4,p+18+8*hi,8);
        }
    }
    __device__ static __forceinline__ Fragment one(const Octet* p, U hi) {
        Fragment f;
        codes(p,hi,f);
        __builtin_memcpy(&f.scale,p,2);
        return f;
    }
    __device__ static __forceinline__ void pair(const Octet* p, U hi, Fragment* f) {
        codes(p,hi,f[0]);
        codes(p+bytes,hi,f[1]);
        if constexpr (ShareScale) {
            // Both half-waves address the same row. Each fetches one scale
            // and obtains the other as bits, with no FP conversion.
            unsigned short d;
            __builtin_memcpy(&d,p+hi*bytes,2);
            const unsigned short peer = wave_partner<16>(U(d));
            const unsigned short first = hi ? peer : d;
            const unsigned short last = hi ? d : peer;
            f[0].scale = __builtin_bit_cast(_Float16,first);
            f[1].scale = __builtin_bit_cast(_Float16,last);
        } else {
            __builtin_memcpy(&f[0].scale,p,2);
            __builtin_memcpy(&f[1].scale,p+bytes,2);
        }
    }
};

__device__ __forceinline__ H transpose(H x, H identity) {
    return __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(x,identity,H{});
}

// Avoid spreading an overflow or invalid value through 0*x in the identity
// product. This slow path is reached only for a nonfinite or large scale.
__device__ __forceinline__ H safe_transpose(H x, H identity, bool ordinary) {
    if (ordinary) return transpose(x,identity);
    using Words=U __attribute__((ext_vector_type(4)));
    const Words words=__builtin_bit_cast(Words,x);
    const U lane=threadIdx.x%32, c=lane%16, peer=16*(c/8)+8*(lane/16);
    H result;
#pragma unroll
    for (int i=0; i<8; ++i) {
        const U a=__shfl(words[0],peer+i,32), b=__shfl(words[1],peer+i,32);
        const U d=__shfl(words[2],peer+i,32), e=__shfl(words[3],peer+i,32);
        const U chosen=(c&4) ? ((c&2) ? e : d) : ((c&2) ? b : a);
        const unsigned short halfword=chosen>>(16*(c&1));
        result[i]=__builtin_bit_cast(_Float16,halfword);
    }
    return result;
}

template<int Depth, class Reader>
__device__ __forceinline__ void fetch(const Octet* p, U hi, Q8::Fragment (&f)[Depth]) {
    static_assert(Depth > 0 && Depth % 2 == 0);
    if constexpr (Reader::shares) {
#pragma unroll
        for (int g=0; g<Depth; g+=2) Reader::pair(p+g*Q8::bytes,hi,f+g);
    } else {
#pragma unroll
        for (int g=0; g<Depth; ++g) f[g]=Reader::one(p+g*Q8::bytes,hi);
    }
}

// One batch of 16 visible positions. Only complete batches participate in
// next-key prefetch. Invalid tail lanes never issue an indirect V load.
template<bool Tail, int K, int V, bool Fold, class Layout, class Reader>
__device__ __forceinline__ void step(const Layout& src, U base, const Octet* key,
    const Octet* next, Q8::Fragment (&carry)[K], const H (&query)[Layout::frags][Layout::slots],
    H identity, float& ref, float& mass, F (&acc)[Layout::frags/(Fold ? 2 : 1)],
    float* output) {
    constexpr int groups=Layout::frags/2;
    static_assert(groups%2 == 0 && K <= groups && V <= groups && groups%V == 0);
    const U c=threadIdx.x%16, hi=(threadIdx.x/16)%2;
    const Octet* value = key + src.values_offset;
    Q8::Fragment ready[V];
    if constexpr (!Tail) {
        fetch<V,Reader>(value,hi,ready);
        __builtin_amdgcn_sched_barrier(0);
    }
    F score = {};
#pragma unroll
    for (int g=0; g<groups; ++g) {
        H k[2];
        if (!Tail && g<K) src.expand(carry[g],k);
        else src.direct(key+g*Q8::bytes,hi,k);
#pragma unroll
        for (int i=0; i<2; ++i) score=wmma(k[i],query[2*g+i][src.slot],score);
    }
    if constexpr (!Tail) {
        fetch<K,Reader>(next,hi,carry);
        __builtin_amdgcn_sched_barrier(0);
    }
    const H prob = src.template weights<Tail>(score,base,ref,mass,acc);
#pragma unroll
    for (int g=0; g<groups; g+=2) {
        H v[2][2] = {};
        // A partial or masked row may contain nonfinite V. Keep its bits.
        bool ordinary = !Tail;
        if constexpr (Tail) {
            if (base+c<src.limit) {
                src.direct(value+g*Q8::bytes,hi,v[0]);
                src.direct(value+(g+1)*Q8::bytes,hi,v[1]);
            }
        } else {
            Q8::Fragment a=ready[g%V], b=ready[g%V+1];
            if constexpr (Layout::columns == 16) {
                // abs(-128) is the largest signed Q8 magnitude. Inverted
                // comparisons route NaN, infinity and oversized scales alike.
                constexpr float limit = 65504.f / 128.f;
                ordinary = !__any(!(fabsf(float(a.scale)) <= limit &&
                                    fabsf(float(b.scale)) <= limit));
            }
            if (g+V<groups) Reader::pair(value+(g+V)*Q8::bytes,hi,ready+g%V);
            src.expand(a,v[0]);
            src.expand(b,v[1]);
        }
        if constexpr (Fold) {
            // Identical columns 0..7 and 8..15 own disjoint V blocks. Both
            // WMMAs take the exact previous FP32 accumulator for their owner.
#pragma unroll
            for (int i=0; i<2; ++i) {
                F prior=acc[g+i];
                F a=wmma(transpose(v[0][i],identity),prob,prior);
                F b=wmma(transpose(v[1][i],identity),prob,prior);
                acc[g+i]=c<8 ? a : b;
            }
        } else {
#pragma unroll
            for (int j=0; j<2; ++j)
#pragma unroll
                for (int i=0; i<2; ++i) {
                    const int f=2*(g+j)+i;
                    if constexpr (Tail && Layout::paired) {
                        // A zero softmax weight cannot isolate a future NaN.
                        H va=base+c<src.shorter ? v[j][i] : H{};
                        F a=wmma(transpose(va,identity),prob,acc[f]);
                        F b=wmma(transpose(v[j][i],identity),prob,acc[f]);
                        const F out=base<src.count ? (src.second ? b : a) : acc[f];
                        src.retire(output,f,out);
                    } else {
                        if constexpr (Layout::columns == 16) {
                            H vt=safe_transpose(v[j][i],identity,ordinary);
                            acc[f]=wmma(vt,prob,acc[f]);
                        } else {
                            acc[f]=wmma(transpose(v[j][i],identity),prob,acc[f]);
                        }
                    }
                }
        }
    }
}

template<int K, int V, bool Fold, bool ShareScale, class Layout>
__device__ __forceinline__ void attend(const Layout& src, float* output) {
    static_assert(Layout::frags % 4 == 0);
    static_assert(!Fold || (Layout::columns == 8 && !Layout::paired));
    using Reader=ReadQ8<Layout::linear,ShareScale>;
    const U hi=(threadIdx.x/16)%2, c=threadIdx.x%16;
    __shared__ H bank[Layout::waves][Layout::frags][Layout::slots];
    auto& query=bank[Layout::waves==1 ? 0 : threadIdx.x/32];
    if (c<Layout::slots/2) {
#pragma unroll
        for (int f=0; f<Layout::frags; ++f) query[f][src.slot]=src.query(f,hi);
    }
    if constexpr (Layout::slots<32) __syncthreads();
    H identity;
#pragma unroll
    for (U e=0; e<8; ++e) identity[e]=8*hi+e==c ? _Float16(1.f) : _Float16(0.f);
    F acc[Layout::frags/(Fold ? 2 : 1)] = {};
    float ref=LOWEST, mass=0;
    const U full=(src.shorter-U(Layout::paired && src.shorter==src.limit))&~15u;
    const Octet* current=src.key(full ? c : 0);
    const Octet* next=src.key(full>=32 ? c+16 : 0);
    Q8::Fragment carry[K];
    fetch<K,Reader>(current,hi,carry);
#pragma unroll 1
    for (U base=0; base<full; base+=16) {
        const Octet* ahead=src.key(min(base+32,full-16)+c);
        step<false,K,V,Fold,Layout,Reader>(src,base,current,next,carry,query,identity,ref,mass,acc,nullptr);
        current=next;
        next=ahead;
    }
    if (Layout::paired || full<src.limit) {
        const Octet* tail=src.key(full+c<src.limit ? full+c : 0);
        step<true,K,V,Fold,Layout,Reader>(src,full,tail,nullptr,carry,query,identity,ref,mass,acc,output);
    }
    mass+=__uint_as_float(wave_partner<16>(__float_as_uint(mass)));
    src.template store<Fold>(output,ref,mass,acc);
}

// Query and output strides are shape properties. The only page-specific
// operations are Rows::count(), Rows::stride and Rows::error.
template<class G, class Rows, bool Pair, bool FastExp>
struct Gated {
    using Cache=KvRow<G,false,false>;
    static constexpr bool linear=true, paired=Pair;
    static constexpr int waves=1;
    static constexpr int frags=G::fragments, columns=G::group;
    static constexpr int slots=Pair ? 32 : columns*2;
    static constexpr U values_offset=Cache::values_offset;
    static_assert(columns==8 && frags*16==G::width && G::width%64==0);
    static_assert(Cache::value==Cache::key && Cache::key==G::width/32*Q8::bytes);
    const float* q;
    const Octet* keys;
    const U* ids;
    U row, head, slot, count, shorter, limit;
    bool sparse, second, write;

    __device__ __forceinline__ const Octet* key(U p) const {
        U id=sparse ? ids[p] : p;
        return keys+size_t(id)*Cache::stride;
    }
    __device__ __forceinline__ H query(int f, U hi) const {
        U d=32*(f/2)+16*hi+8*(f%2);
        return __builtin_convertvector(*reinterpret_cast<const F*>(q+d)*G::scale,H);
    }
    __device__ static __forceinline__ void direct(const Octet* p, U hi, H (&v)[2]) {
        kv16<true>(p,hi,v);
    }
    __device__ static __forceinline__ void expand(const Q8::Fragment& f, H (&v)[2]) {
        kv16<true>(reinterpret_cast<const Octet*>(&f),0,v);
    }
    template<bool Tail, int N>
    __device__ __forceinline__ H weights(F score, U base, float& ref, float& mass, F (&acc)[N]) const {
        if constexpr (Tail) {
#pragma unroll
            for (U e=0; e<8; ++e) if (base+8*(threadIdx.x/16)+e>=count) score[e]=-INFINITY;
        }
        if constexpr (!Pair && !FastExp) return probabilities<true>(score,ref,mass,acc);
        // Each group of eight queries votes independently, in both halves.
        float peak=-INFINITY;
#pragma unroll
        for (int e=0; e<8; ++e) peak=fmaxf(peak,score[e]);
        const U votes=U(__ballot(peak>ref+14.f));
        const float peer=__uint_as_float(wave_partner<16>(__float_as_uint(peak)));
        if (votes & (Pair ? (threadIdx.x&8 ? 0xff00ff00u : 0x00ff00ffu) : ~0u)) {
            const float next=fmaxf(ref,fmaxf(peak,peer));
            const float alpha=exp2f(ref-next);
#pragma unroll
            for (int i=0; i<N; ++i) acc[i]*=alpha;
            mass*=alpha;
            ref=next;
        }
        H result={};
        if constexpr (FastExp && !Tail) {
            // The gfx1201 exp2f lowering uses V_EXP and a denormal correction.
            // Skip only the correction in the normal range. A bitwise bound
            // routes NaN, Inf and |x| > 126 through the original exp2f.
            const F x=score-ref;
            U max_abs=0;
#pragma unroll
            for (int e=0; e<8; ++e) max_abs=max(max_abs,__float_as_uint(x[e])&0x7fffffffu);
            if (!__any(max_abs>0x42fc0000u)) {
#pragma unroll
                for (int e=0; e<8; ++e) {
                    const float p=__builtin_amdgcn_exp2f(x[e]);
                    mass+=p;
                    result[e]=p;
                }
                return result;
            }
        }
        if (!Tail || base<count) {
#pragma unroll
            for (int e=0; e<8; ++e) {
                const float p=exp2f(score[e]-ref);
                mass+=p;
                result[e]=p;
            }
        }
        return result;
    }
    template<bool Fold, int N>
    __device__ __forceinline__ void store(float* output, float ref, float mass, F (&acc)[N]) const {
        const U hi=threadIdx.x/16, bank=(threadIdx.x/8)%2;
        if (!Fold && !write) return;
        float* dst=output+(size_t(row)*G::heads+head)*G::partial_stride;
        if constexpr (!Pair) {
#pragma unroll
            for (int f=0; f<N; ++f) {
                U group=Fold ? 2*(f/2)+bank : f/2;
                *reinterpret_cast<F*>(dst+32*group+16*hi+8*(f%2))=acc[f];
            }
        }
        if (!hi && (!Fold || !bank)) {
            dst[G::width]=ref;
            dst[G::width+1]=sparse && ids[Rows::error] ? NAN : mass;
        }
    }
    __device__ __forceinline__ void retire(float* output, int f, F value) const {
        float* dst=output+(size_t(row)*G::heads+head)*G::partial_stride;
        if (write) *reinterpret_cast<F*>(dst+32*(f/2)+16*(threadIdx.x/16)+8*(f%2))=value;
    }
};

template<class G, class Rows, int K, int V, bool Pair, bool Fold, bool ShareScale, int Run=1, bool FastExp=false>
__device__ __forceinline__ void gated(const float* q, const Octet* kv, const U* positions,
    U first, U dense, float* output) {
    using Layout=Gated<G,Rows,Pair,FastExp>;
    const U c=threadIdx.x%16, hi=threadIdx.x/16;
    U y=blockIdx.y, h=blockIdx.x;
    if constexpr (Run>1) {
        static_assert(!Pair && (Run&(Run-1))==0);
        // Reorder complete groups of CTAs, not tokens within a query.
        // The final partial group keeps the original row/head order.
        const U first_row=y&~U(Run-1);
        if (first_row+Run<=gridDim.y) {
            const U worker=(y-first_row)*G::kv_heads+h;
            y=first_row+worker%Run;
            h=worker/Run;
        }
    }
    const bool pair=Pair && (y|1u)<dense;
    if (pair && y%2) return;
    const bool second=pair && c>=G::group;
    const U row=y+U(second);
    const bool sparse=y>=dense;
    const U n=sparse ? Rows::count(first+y) : first+y;
    const U head=h*G::group+c%G::group;
    const U slot=Pair ? threadIdx.x : hi*G::group+c%G::group;
    if (sparse) positions+=size_t(y-dense)*Rows::stride;
    Layout src{q+size_t(row)*G::query_row+head*G::query_stride,
               kv+h*Layout::Cache::key,positions,row,head,slot,
               n+U(second),n,n+U(pair),sparse,second,pair || c<G::group};
    attend<K,V,Fold,ShareScale>(src,output);
}
}

// Six-argument QSA ABI. No entry point changes the caller's KV layout.
#define SPUD_GQA_TRIAL(label,k,v,pair,fold,share,run,fast) \
KERNEL void __launch_bounds__(32) gqax_shared_##label(const float* q, const unsigned char* kv, \
    const U* ids, U first, U dense, float* output) { \
    radiance::shared_gqa::gated<radiance::Qwen4Gqa,radiance::QsaRows,k,v,pair,fold,share,run,fast>( \
        q,kv,ids,first,dense,output); \
}
SPUD_GQA_TRIAL(stream,4,4,false,false,false,1,false)
SPUD_GQA_TRIAL(mixed,2,4,true,false,false,1,false)
#ifndef SPUD_PROMPT_COMPACT
SPUD_GQA_TRIAL(head32,4,4,false,false,false,32,false)
SPUD_GQA_TRIAL(exp,4,4,false,false,false,1,true)
SPUD_GQA_TRIAL(exp32,4,4,false,false,false,32,true)
SPUD_GQA_TRIAL(mixed_exp,2,4,true,false,false,1,true)
#ifdef SPUD_GQA_ABLATIONS
SPUD_GQA_TRIAL(head8,4,4,false,false,false,8,false)
SPUD_GQA_TRIAL(k6,6,4,false,false,false,1,false)
SPUD_GQA_TRIAL(v2,4,2,false,false,false,1,false)
SPUD_GQA_TRIAL(v8,2,8,false,false,false,1,false)
SPUD_GQA_TRIAL(scales,4,4,false,false,true,1,false)
SPUD_GQA_TRIAL(fold,4,4,false,true,false,1,false)
SPUD_GQA_TRIAL(deep,8,4,false,true,false,1,false)
SPUD_GQA_TRIAL(mixed_scales,4,4,true,false,true,1,false)
#endif
#endif
#undef SPUD_GQA_TRIAL
