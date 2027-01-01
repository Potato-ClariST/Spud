// Isolated gfx1201 experiment. Read native GGUF bytes and the caller's Q8_1 rows.
// No expanded weights or rounded activation buffers. This file is never included by Spud.
#pragma once
namespace codes {
using Bytes = signed char __attribute__((ext_vector_type(8)));
using Pair = int __attribute__((ext_vector_type(2)));
using Acc = int __attribute__((ext_vector_type(8)));
using Vec = float __attribute__((ext_vector_type(8)));
using Byte = unsigned char;
struct Fragment { Pair q; float d, m; };

__device__ __forceinline__ Pair load8(const void* p) {
    return *reinterpret_cast<const p16::Quad*>(p);
}
__device__ __forceinline__ Pair signs(U lo, U hi, U s) {
    Bytes q = __builtin_bit_cast(Bytes, (Pair{int(lo),int(hi)}));
#pragma unroll
    for (U i=0; i<8; ++i) if (s & (1u << i)) q[i] = -q[i];
    return __builtin_bit_cast(Pair,q);
}

// One fragment covers 8 consecutive K values. Non-linear IQ indices must be
// looked up: a packed index is not an operand. Do not apply scale to a byte.
template<U Q>
__device__ __forceinline__ Fragment unpack(const Byte* w, size_t row, U k, U j, U part) {
    if constexpr (Q == 3) {
        const auto* p = w+(row*(k/32)+j)*34;
        return {load8(p+2+8*part), p16::half_at(p), 0.f};
    } else {
        constexpr U bytes = Q==4 ? 144 : Q==5 ? 176 : Q==6 ? 210 : Q==7 ? 136 :
                            Q==10 ? 98 : Q==11 ? 82 : Q==12 ? 110 : Q==21 ? 74 : Q==23 ? 56 : 66;
        const auto* p = w+(row*(k/256)+j/8)*bytes;
        U g=j%8, i=g*4+part;
        float d=p16::half_at(p);
        if constexpr (Q == 4 || Q == 5) {
            const Byte* s=p+4;
            U sc = g<4 ? s[g]&63u : (s[4+g]&15u) | ((s[g-4]>>6)<<4);
            U mi = g<4 ? s[4+g]&63u : (s[4+g]>>4) | ((s[g]>>6)<<4);
            Pair z=load8(p+(Q==5 ? 48 : 16)+(g/2)*32+part*8);
            z=(z >> (4*(g%2))) & 0x0f0f0f0f;
            float scale=d*float(sc), offset=-p16::half_at(p+2)*float(mi);
            if constexpr (Q==5) {
                // A signed five-bit code is exactly representable by one E4 operand.
                z |= ((load8(p+16+part*8) >> g) & 0x01010101) << 4;
                z=__builtin_bit_cast(Pair, __builtin_bit_cast(Bytes,z)-16);
                offset+=16.f*scale;
            }
            return {z,scale,offset};
        } else if constexpr (Q == 6) {
            Pair lo=load8(p+64*(g/4)+32*(g%2)+part*8);
            Pair hi=load8(p+128+32*(g/4)+part*8);
            Pair code=((lo >> (4*((g/2)%2))) & 0x0f0f0f0f) |
                      (((hi >> (2*(g%4))) & 0x03030303) << 4);
            int sc=reinterpret_cast<const signed char*>(p+192)[2*g+part/2];
            return {__builtin_bit_cast(Pair, __builtin_bit_cast(Bytes,code)-32),
                    p16::half_at(p+208)*float(sc),0.f};
        } else if constexpr (Q == 21) {
            U index=p[2+2*i] | U(p[3+2*i])<<8;
            uint64_t z=iq2xs_grid[index&511u];
            U sc=(p[66+g]>>(4*(part/2)))&15u;
            return {signs(U(z),U(z>>32),ksigns_iq2xs[index>>9]),d*(float(sc)+.5f)*.25f,0.f};
        } else if constexpr (Q == 23) {
            U high=(p[32+i/2]>>(4*(i%2)))&15u;
            U h=p[48+2*(g/2)] | U(p[49+2*(g/2)])<<8;
            U bits=(p[49]>>4) | ((p[51]>>4)<<4) | ((p[53]>>4)<<8) | ((p[55]>>4)<<12);
            U sc=1+2*((h>>(3*(i/2%4)))&7u);
            U grid=iq1s_grid_gpu[p[i]|((high&7u)<<8)];
            Pair z={int(grid&0x0f0f0f0fu),int((grid>>4)&0x0f0f0f0fu)};
            // One +/- 1/8 per octet. Absorb it in signed codes, without
            // merging the independent scales of the two half groups.
            Bytes v=__builtin_bit_cast(Bytes,z)*8 - (high&8u ? 9 : 7);
            return {__builtin_bit_cast(Pair,v),__half2float(__ushort_as_half(bits))*float(sc)*.125f,0.f};
        } else if constexpr (Q == 7) {
            U sc=((p[4+g/2]>>(4*(g%2)))&15u) | (((p[2+g/4]>>(2*(g%4)))&3u)<<4);
            Pair z=(load8(p+8+16*g+8*(part%2))>>(4*(part/2))) & 0x0f0f0f0f;
            return {{int(p16::iq4_table(z[0])^0x80808080u), int(p16::iq4_table(z[1])^0x80808080u)},
                    d*(float(sc)-32.f), 0.f};
        } else if constexpr (Q == 10) {
            U s=*reinterpret_cast<const p16::Word*>(p+66+4*g);
            return {signs(iq3xxs_grid[p[2+2*i]], iq3xxs_grid[p[3+2*i]],
                          ksigns_iq2xs[(s>>(7*part))&127u]), d*(float(s>>28)+.5f)*.5f, 0.f};
        } else if constexpr (Q == 11) {
            U at=p[2+i] | (((p[66+g]>>(2*part))&3u)<<8);
            uint64_t z=iq2s_grid[at];
            U sc=(p[74+g]>>(4*(part/2)))&15u;
            return {signs(U(z),U(z>>32),p[34+i]), d*(float(sc)+.5f)*.25f, 0.f};
        } else if constexpr (Q == 12) {
            U h=p[66+g]>>(2*part);
            U sc=(p[106+g/2]>>(4*(g%2)))&15u;
            return {signs(iq3s_grid[p[2+2*i]|((h&1u)<<8)],iq3s_grid[p[3+2*i]|((h&2u)<<7)],p[74+i]),
                    d*float(1+2*sc),0.f};
        } else {
            static_assert(Q==20);
            U s=*reinterpret_cast<const p16::Word*>(p+6+8*g);
            uint64_t z=iq2xxs_grid[p[2+8*g+part]];
            return {signs(U(z),U(z>>32),ksigns_iq2xs[(s>>(7*part))&127u]), d*(float(s>>28)+.5f)*.25f, 0.f};
        }
    }
}

__device__ __forceinline__ Pair e4(Vec x) {
    Pair p;
#pragma unroll
    for (int i=0; i<2; ++i) {
        int a=__builtin_amdgcn_cvt_pk_fp8_f32(x[4*i],x[4*i+1],0,false);
        p[i]=__builtin_amdgcn_cvt_pk_fp8_f32(x[4*i+2],x[4*i+3],a,true);
    }
    return p;
}
__device__ __forceinline__ Vec mul(Pair a, Pair b) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a,b,Vec{});
}
__device__ __forceinline__ Acc dot(Pair a, Pair b, Acc z) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true,a,true,b,z,false);
}

enum Mode { Integer, Split, RoundX, RoundW, RoundBoth, StoredSum };
struct Parts { Pair lo, hi, sum; };
template<bool Single>
__device__ __forceinline__ Parts separate(Pair z) {
    Acc v=__builtin_convertvector(__builtin_bit_cast(Bytes,z),Acc);
    if constexpr (Single) return {e4(__builtin_convertvector(v,Vec)),{},{}};
    Acc hi=(v+8)>>4, lo=v-16*hi;
    return {e4(__builtin_convertvector(lo,Vec)),e4(__builtin_convertvector(hi,Vec)),
            e4(__builtin_convertvector(lo+hi,Vec))};
}

// -128..127 = lo + 16*hi. lo, hi and lo+hi are in [-16,16] exactly.
// Recover the cross terms with a third WMMA. Every intermediate integer
// in this 16-column partial product is exactly representable in FP32.
template<U Q, Mode M>
__device__ __forceinline__ Vec fp(Pair a, Pair w) {
    constexpr bool x_one=M==RoundX || M==RoundBoth;
    constexpr bool w_one=Q==4 || Q==5 || Q==12 || Q==23 || M==RoundW || M==RoundBoth;
    auto x=separate<x_one>(a);
    auto b=separate<w_one>(w);
    Vec ll=mul(x.lo,b.lo);
    if constexpr (x_one && w_one) return ll;
    if constexpr (w_one) return ll + 16.f*mul(x.hi,b.lo);
    if constexpr (x_one) return ll + 16.f*mul(x.lo,b.hi);
    Vec hh=mul(x.hi,b.hi), cross=mul(x.sum,b.sum)-ll-hh;
    return ll + 16.f*cross + 256.f*hh;
}

template<U Q, Mode M, U Groups=1>
__device__ void run(const Byte* w, const block_q8_1* x, float* y, U k, U r, U n) {
    U l=threadIdx.x%16, h=(threadIdx.x%32)/16, row=blockIdx.x*64+(threadIdx.x/32)*16+l;
    U first=16*blockIdx.y;
    const auto* input=x+size_t(min(first+l,n-1))*(k/32);
    Vec result={};
    static_assert(Groups==1 || Groups==2 || Groups==4 || Groups==8);
    constexpr bool sub16=Q==6 || Q==11 || Q==21 || Q==23;
    // All callers have K divisible by 256. Unroll the traversal only.
    // Never merge accumulators across a native scale boundary.
    for (U panel=0; panel<k/32; panel+=Groups) {
#pragma unroll
      for (U index=0; index<Groups; ++index) {
        U j=panel+index;
        const auto& a=input[j];
        Pair x0=load8(a.qs+8*h), x1=load8(a.qs+16+8*h);
        auto w0=unpack<Q>(w,row,k,j,h), w1=unpack<Q>(w,row,k,j,h+2);
        Vec raw;
        if constexpr (M==Integer || M==StoredSum) {
            Acc lo=dot(x0,w0.q,Acc{});
            if constexpr (sub16) {
                // Two independently scaled 16-column subgroups.
                raw=__builtin_convertvector(lo,Vec)*w0.d +
                    __builtin_convertvector(dot(x1,w1.q,Acc{}),Vec)*w1.d;
            } else raw=__builtin_convertvector(dot(x1,w1.q,lo),Vec)*w0.d;
        } else {
            Vec lo=fp<Q,M>(x0,w0.q), hi=fp<Q,M>(x1,w1.q);
            raw=sub16 ? lo*w0.d+hi*w1.d : (lo+hi)*w0.d;
        }
        float d=__low2float(a.ds), s=0;
        if constexpr (Q==4 || Q==5) {
            if constexpr (M==StoredSum) s=__high2float(a.ds);
            else {
                int z=0;
#pragma unroll
                for(int p=0;p<2;++p) {
                    z=ggml_cuda_dp4a(0x01010101,x0[p],z);
                    z=ggml_cuda_dp4a(0x01010101,x1[p],z);
                }
                z+=__shfl_xor(z,16,32);
                s=float(z)*d;
            }
        }
#pragma unroll
        for (int e=0;e<8;++e) {
            result[e]+=raw[e]*__shfl(d,h*8+e,32);
            if constexpr (Q==4 || Q==5) result[e]+=w0.m*__shfl(s,h*8+e,32);
        }
      }
    }
#pragma unroll
    for(U e=0;e<8;++e) {
        U token=first+h*8+e;
        if (token<n) y[size_t(token)*r+row]=result[e];
    }
}
}

#define CODE_PRODUCT(q, tag, mode) \
KERNEL __launch_bounds__(128) void code_##tag##_##q(const unsigned char* w,const block_q8_1* x, \
                                                    float* y,U k,U r,U n) { codes::run<q,codes::mode>(w,x,y,k,r,n); }
#define CODE_SUITE(q) \
    CODE_PRODUCT(q,i8,Integer) CODE_PRODUCT(q,e4,Split) \
    CODE_PRODUCT(q,x,RoundX) CODE_PRODUCT(q,w,RoundW) CODE_PRODUCT(q,both,RoundBoth)
CODE_SUITE(3)
CODE_SUITE(4)
CODE_SUITE(7)
CODE_SUITE(10)
CODE_SUITE(11)
CODE_SUITE(12)
CODE_SUITE(20)
CODE_PRODUCT(4,ds,StoredSum)
#undef CODE_SUITE
#undef CODE_PRODUCT
