// Standalone expert replay. The original indexed kernels remain controls.
#include "routed.hip"

namespace schedule {
using namespace tiles;

// One copy per active 16-token group, reused by the 32 waves covering R=512.
// floor(first / 16) + descriptor reserves room for the partial group without
// a prefix scan. The worst case is floor(pairs / 16) + descriptor_count.
__device__ __forceinline__ U stripe(uint3 run, U desc) { return run.y/16 + desc; }

KERNEL __launch_bounds__(128) void order_panels(const Panel* __restrict__ src, Panel* __restrict__ dst,
        U k, U tokens, const uint3* __restrict__ desc, const U* __restrict__ pairs) {
    const uint3 run=desc[blockIdx.y];
    const U lane=threadIdx.x%32, t=threadIdx.x/32;
    if (16*t>=run.z) return;
    const U index=16*t+lane%16;
    const U token=pairs[run.y+min(index,run.z-1)]>>8;
    const U stride=(tokens+15)/16;
#pragma unroll
    for (U g=0;g<4;++g) {
        U j=4*blockIdx.x+g;
        const auto& a=src[size_t(j)*stride+token/16];
        auto& b=dst[size_t(stripe(run,blockIdx.y)+t)*(k/32)+j];
        b.q[lane]=a.q[16*(lane/16)+token%16];
        if(lane<16) {
            reinterpret_cast<float*>(b.scale)[lane]=reinterpret_cast<const float*>(a.scale)[token%16];
            reinterpret_cast<float*>(b.sum)[lane]=reinterpret_cast<const float*>(a.sum)[token%16];
        }
    }
}

// Four independent signs, with no per-byte branches or cross-byte borrows.
__device__ __forceinline__ U sign4(U x,U s) {
    const U selector=0x03020100u | (((s&15u)*0x00810204u)&0x04040404u);
    return p16::perm((0x80808080u-x)^0x80808080u,x,selector);
}
__device__ __forceinline__ Pair signed_pair(U a,U b,U s) {
    return Pair{int(sign4(a,s)),int(sign4(b,s>>4))};
}

template<U Q> constexpr U span=Q==4?144:Q==5?176:Q==7?136:Q==10?98:110;
struct Header { float d,dm; U a,b,c; Pair hi[2]; };
struct Quarter { Pair raw[2]; U meta[2]; };
template<U Q>
__device__ __forceinline__ Header header(const Byte* base,U h) {
    Header v={};
    if constexpr (affine<Q>) {
        auto head=*reinterpret_cast<const p16::I4*>(base);
        auto ds=__builtin_bit_cast(p16::H2,head[0]);
        v.d=float(ds[0]); v.dm=float(ds[1]);
        v.a=head[1]; v.b=head[2]; v.c=head[3];
        if constexpr (Q==5) {
            v.hi[0]=load8(base+16+8*h);
            v.hi[1]=load8(base+32+8*h);
        }
    } else {
        v.d=p16::half_at(base);
        if constexpr (Q==7) {
            v.a=U(base[2])|(U(base[3])<<8);
            v.b=*reinterpret_cast<const p16::Word*>(base+4);
        } else if constexpr (Q==12) {
            v.a=*reinterpret_cast<const p16::Word*>(base+106);
        }
    }
    return v;
}

// Compressed lookahead. The two K32 groups share the header, not their scales.
template<U Q>
__device__ __forceinline__ Quarter load_quarter(const Byte* base,U q,U h) {
    Quarter v={};
    if constexpr (affine<Q> || Q==7) {
        const Byte* p=base+(Q==7?8:Q==4?16:48)+32*q+8*h;
        v.raw[0]=load8(p); v.raw[1]=load8(p+16);
    } else {
        static_assert(Q==10 || Q==12);
#pragma unroll
        for(U z=0;z<2;++z) {
            U j=2*q+z;
            auto idx=load8(base+2+8*j);
            // Indices for h and h+2, one 16-bit field each.
            v.raw[z]=(idx>>(16*h))&65535;
            if constexpr (Q==10) v.meta[z]=*reinterpret_cast<const p16::Word*>(base+66+4*j);
            else {
                U sign=*reinterpret_cast<const p16::Word*>(base+74+4*j);
                v.meta[z]=U(base[66+j]) | (((sign>>(8*h))&255u)<<8)
                           | (((sign>>(16+8*h))&255u)<<16);
            }
        }
    }
    return v;
}

template<U Q>
__device__ __forceinline__ Weight decode(const Header& v,const Quarter& raw,U q,U h,U z) {
    Weight w={};
    if constexpr (affine<Q>) {
        U j=2*q+z;
        U sc=q<2?(v.a>>(8*j))&63u:((v.c>>(8*(j-4)))&15u)|((v.a>>(8*(j-4)+2))&48u);
        U mi=q<2?(v.b>>(8*j))&63u:((v.c>>(8*(j-4)+4))&15u)|((v.b>>(8*(j-4)+2))&48u);
        w.d0=v.d*float(sc);
        w.d1=-v.dm*float(mi);
        if constexpr (Q==5) w.d1+=16.f*w.d0;
#pragma unroll
        for(U u=0;u<2;++u) {
            auto val=(raw.raw[u]>>(4*z))&0x0f0f0f0f;
            if constexpr (Q==5) {
                val|=((v.hi[u]>>j)&0x01010101)<<4;
                val=__builtin_bit_cast(Pair,__builtin_bit_cast(Bytes,val)-16);
            }
            if(u) w.hi=val;
            else w.lo=val;
        }
    } else if constexpr (Q==7) {
        U sc=((v.b>>(8*q+4*z))&15u)|(((v.a>>(4*q+2*z))&3u)<<4);
        w.d0=v.d*(float(sc)-32.f);
#pragma unroll
        for(U u=0;u<2;++u) {
            const auto val=(raw.raw[z]>>(4*u))&0x0f0f0f0f;
            Pair a={int(p16::iq4_table(val[0])^0x80808080u),int(p16::iq4_table(val[1])^0x80808080u)};
            if(u) w.hi=a;
            else w.lo=a;
        }
    } else {
        U m=raw.meta[z];
        if constexpr (Q==10) w.d0=v.d*(float(m>>28)+.5f)*.5f;
        else w.d0=v.d*float(1+2*((v.a>>(8*q+4*z))&15u));
#pragma unroll
        for(U u=0;u<2;++u) {
            U b=raw.raw[z][u], s=h+2*u;
            Pair a;
            if constexpr (Q==10)
                a=signed_pair(iq3xxs_grid[b&255u],iq3xxs_grid[b>>8],ksigns_iq2xs[(m>>(7*s))&127u]);
            else {
                U high=m>>(2*s);
                a=signed_pair(iq3s_grid[(b&255u)|((high&1u)<<8)],iq3s_grid[(b>>8)|((high&2u)<<7)],
                              m>>(8+8*u));
            }
            if(u) w.hi=a;
            else w.lo=a;
        }
    }
    return w;
}

enum Restore { Native, Convert, IntegerOnly };
template<U Q, U Limit, bool Share, bool Prefetch, Restore Mode=Native>
__device__ __forceinline__ void expert(const Byte* __restrict__ gate,const Byte* __restrict__ up,
    const Panel* __restrict__ x,_Float16* __restrict__ out,U k,U rows,U n,
    const uint3* __restrict__ desc,U prior_limit) {
    constexpr U T=Limit ? Limit : 4;
    static_assert(T==1 || T==2 || T==4);
    const U ix=blockIdx.y;
    const uint3 run=desc[ix];
    if(!run.z) return;
    // Disjoint groups. No CPU sorting, counts readback or indirect launch.
    if constexpr (Limit) {
        if(run.z>16*T || run.z<=prior_limit) return;
    }
    const U lane=threadIdx.x%32,h=lane/16,c=lane%16;
    const U row=64*blockIdx.x+16*(threadIdx.x/32)+c;
    const size_t r=size_t(run.x)*rows+row;
    const Byte* weight[2]={gate,up};
    const auto* panel=x+size_t(stripe(run,ix))*(k/32);
    Vec sum[2][T]={};
    Acc rawsum[2][T]={};
#pragma unroll 1
    for(U b=0;b<k/256;++b) {
        const size_t pos=(r*(k/256)+b)*span<Q>;
        Header head[2];
        Quarter ready[2];
#pragma unroll
        for(U m=0;m<2;++m) {
            if constexpr (Share) head[m]=header<Q>(weight[m]+pos,h);
            if constexpr (Prefetch) ready[m]=load_quarter<Q>(weight[m]+pos,0,h);
        }
#pragma unroll 1
        for(U q=0;q<4;++q) {
            const U j=b*8+q*2;
            Weight w[2][2];
            Quarter use[2];
#pragma unroll
            for(U m=0;m<2;++m) {
                if constexpr (Prefetch) {
                    use[m]=ready[m];
                    if(q<3) ready[m]=load_quarter<Q>(weight[m]+pos,q+1,h);
                } else if constexpr (Share) use[m]=load_quarter<Q>(weight[m]+pos,q,h);
            }
            // Scheduling boundary only. No wait or block synchronization.
            if constexpr (Prefetch) __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for(U m=0;m<2;++m)
#pragma unroll
                for(U z=0;z<2;++z) {
                    if constexpr (Share) w[m][z]=decode<Q>(head[m],use[m],q,h,z);
                    else w[m][z]=fetch<Q>(weight[m],r,k,j+z,h);
                }
#pragma unroll
            for(U t=0;t<T;++t) {
                // Do not keep all four sets of scales, fragments and sums live.
                if constexpr (T==4) __builtin_amdgcn_sched_barrier(0);
                if constexpr (!Limit || T==4) {
                    if(16*t>=run.z) continue;
                }
                const Panel& a=panel[size_t(t)*(k/32)+j];
                const Panel& d=panel[size_t(t)*(k/32)+j+1];
                const auto x0=a.q[lane], x1=d.q[lane];
                Vec s0={},s1={};
                if constexpr (affine<Q> && Mode==Native) {s0=a.sum[h]; s1=d.sum[h];}
#pragma unroll
                for(U m=0;m<2;++m) {
                    if constexpr (Mode==IntegerOnly) {
                        Acc acc=rawsum[m][t];
                        acc=dot(x0.lo,w[m][0].lo,acc);
                        acc=dot(x0.hi,w[m][0].hi,acc);
                        acc=dot(x1.lo,w[m][1].lo,acc);
                        rawsum[m][t]=dot(x1.hi,w[m][1].hi,acc);
                    } else {
                        auto z0=multiply<Q>(x0,w[m][0]);
                        auto z1=multiply<Q>(x1,w[m][1]);
                        if constexpr (Mode==Native) {
                            Vec v=restore<Q>(sum[m][t],z0,w[m][0],a.scale[h],s0);
                            sum[m][t]=restore<Q>(v,z1,w[m][1],d.scale[h],s1);
                        } else {
                            sum[m][t]+=__builtin_convertvector(z0.first,Vec);
                            sum[m][t]+=__builtin_convertvector(z1.first,Vec);
                        }
                    }
                }
            }
        }
    }
    // Raw-code timings are diagnostics only. They do not approximate the model.
    if constexpr (Mode!=Native) {
#pragma unroll
        for(U m=0;m<2;++m)
#pragma unroll
            for(U t=0;t<T;++t) {
                if constexpr (Mode==IntegerOnly) sum[m][t]=__builtin_convertvector(rawsum[m][t],Vec);
                sum[m][t]*=0x1p-16f;
            }
    }
    out+=size_t(row/64)*n*64+row%64;
#pragma unroll
    for(U t=0;t<T;++t)
#pragma unroll
        for(U e=0;e<8;++e) {
            U idx=t*16+8*h+e;
            if(idx>=run.z) continue;
            float g=sum[0][t][e];
            float value=g*(sum[1][t][e]*p16::XS)/(1.f+expf(-g));
            out[size_t(run.y+idx)*64]=p16::settle(_Float16(value));
        }
}
}

#define EXPERT(q,label,t,shared,ahead,kind) \
KERNEL __launch_bounds__(128) void plan_##label##_##q##_##t( \
    const unsigned char* gate,const unsigned char* up,const tiles::Panel* x,_Float16* out, \
    U k,U rows,U n,const uint3* desc,U prior_limit) { \
    schedule::expert<q,t,shared,ahead,schedule::kind>(gate,up,x,out,k,rows,n,desc,prior_limit); }
#define BINS(q,label,ahead,kind) \
    EXPERT(q,label,1,true,ahead,kind) EXPERT(q,label,2,true,ahead,kind) EXPERT(q,label,4,true,ahead,kind)
#define COSTS(q) \
    EXPERT(q,ordered,0,false,false,Native) \
    EXPERT(q,header,0,true,false,Native) \
    EXPERT(q,ahead,0,true,true,Native) \
    BINS(q,split,false,Native) BINS(q,staged,true,Native) \
    BINS(q,convert,true,Convert) BINS(q,integer,true,IntegerOnly)
COSTS(4)
COSTS(5)
COSTS(7)
COSTS(10)
COSTS(12)
#undef COSTS
#undef BINS
#undef EXPERT
