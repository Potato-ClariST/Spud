// Local-only trials. Matrix sizes are validated by the host before launch.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include "probe.hip"
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#include "dense_math.hpp"
#include "trial_formats.hpp"
#include "wmma_window.hpp"

namespace trial {
using Byte = unsigned char;
template<unsigned Q>
using Weights = std::conditional_t<Q == 4, p16::Tuned<p16::Q4_K>, p16::Any<Q>>;

template<int D> __device__ __forceinline__ Operand<D> encode(F x) {
    if constexpr (D == Half) return __builtin_convertvector(x, H);
    if constexpr (D == Bfloat) {
        using Bits = unsigned __attribute__((ext_vector_type(8)));
        Bits b = __builtin_bit_cast(Bits, x);
        b += 32767u + ((b >> 16) & 1u);
        return __builtin_convertvector(b >> 16, S);
    }
    if constexpr (D == E4 || D == E5 || D == Int8) {
        P v = {};
#pragma unroll
        for (U j = 0; j < 2; ++j) {
#pragma unroll
            for (U i = 0; i < 4; ++i) {
                constexpr float range = D == E4 ? 448.f : (D == E5 ? 57344.f : 127.f);
                x[4*j+i] = fmaxf(-range, fminf(range, x[4*j+i]));
            }
            if constexpr (D == Int8) {
                using Bytes = signed char __attribute__((ext_vector_type(4)));
                Bytes y;
#pragma unroll
                for (U i = 0; i < 4; ++i) y[i] = __float2int_rn(x[4*j+i]);
                v[j] = __builtin_bit_cast(int, y);
            } else if constexpr (D == E4) {
                int a = __builtin_amdgcn_cvt_pk_fp8_f32(x[4*j], x[4*j+1], 0, false);
                v[j] = __builtin_amdgcn_cvt_pk_fp8_f32(x[4*j+2], x[4*j+3], a, true);
            } else {
                int a = __builtin_amdgcn_cvt_pk_bf8_f32(x[4*j], x[4*j+1], 0, false);
                v[j] = __builtin_amdgcn_cvt_pk_bf8_f32(x[4*j+2], x[4*j+3], a, true);
            }
        }
        return v;
    }
}

template<int D>
__device__ void pack(const float* x, Operand<D>* out, U rows, U k, float scale) {
    U id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows*(k/8)) return;
    U row = id/(k/8), i = id%(k/8);
    out[2*((i/2)*rows+row)+i%2] = encode<D>(p16::load8(x+8*size_t(id))*scale);
}

template<U Q>
__device__ __forceinline__ void read(const Byte* w, U row, U k, U j, U hi, H (&h)[4]) {
    using W = Weights<Q>;
    const Byte* p = w + (size_t(row)*(k/256)+j/4)*W::SUPER;
    W::quarter(p, j%4, hi, h);
}

// Repack only the active row range. Eight lanes handle a 256-column block.
template<U Q, int D>
__device__ void repack(const Byte* w, Operand<D>* out, U r, U k, float scale) {
    U id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= r*(k/32)) return;
    U row = id/(k/32), j = (id/2)%(k/64), hi = id%2;
    H h[4];
    read<Q>(w, row, k, j, hi, h);
#pragma unroll
    for (U i = 0; i < 4; ++i)
        out[2*((4*j+i)*r+row)+hi] = encode<D>(__builtin_convertvector(h[i], F)*scale);
}

// Decode 16 weight rows per wave into registers, shared across up to 4 token tiles.
template<U Q, int D, U T>
__device__ void fused(const Byte* w, const Operand<D>* x, float* y, U r, U k, U n, float scale, float restore) {
    U l = threadIdx.x%16, hi = threadIdx.x%32/16;
    U row = blockIdx.x*64 + (threadIdx.x/32)*16+l, t0 = blockIdx.y*(T*16);
    if (row >= r) return; // r is a multiple of 16
    Sum<D> z[T] = {};
    for (U j = 0; j < k/64; ++j) {
        H h[4];
        read<Q>(w, row, k, j, hi, h);
#pragma unroll
        for (U e = 0; e < 4; ++e) {
            auto b = encode<D>(__builtin_convertvector(h[e], F)*scale);
#pragma unroll
            for (U t = 0; t < T; ++t) {
                U pos = min(t0 + 16*t+l, n-1);
                auto a = x[2*((4*j+e)*n+pos)+hi];
                z[t] = product<D, D>(a, b, z[t]);
            }
        }
    }
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            U pos = t0+16*t+8*hi+e;
            if (pos < n) y[size_t(pos)*r+row] = float(z[t][e])*restore;
        }
}

// Four waves share a 64 x 256 packed panel. Optional independent scales per
// weight row and 256 columns. Restore each partial before adding the next.
template<U Q, bool Dynamic>
__device__ void lds(const Byte* w, const P* x, float* y, U r, U k, U n, float scale, float restore) {
    __shared__ P packed[16][64][2];
    __shared__ float scales[64];
    U tid = threadIdx.x, hi = (tid%32)/16, l = tid%16, first = blockIdx.x*64;
    U t0 = blockIdx.y*64 + (tid/32)*16;
    F result[4] = {};
    for (U j = 0; j < k/256; ++j) {
#pragma unroll
        for (U g = 0; g < 4; ++g) {
            U row = 16*g + tid/8;
            H h[4];
            read<Q>(w, first+row, k, 4*j+(tid%8)/2, tid%2, h);
            float s = scale;
            if constexpr (Dynamic) {
                float peak = 0;
#pragma unroll
                for (U e = 0; e < 4; ++e)
#pragma unroll
                    for (U a = 0; a < 8; ++a) peak = fmaxf(peak, fabsf(float(h[e][a])));
#pragma unroll
                for (U d = 1; d <= 4; d *= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
                s = peak ? 448.f/peak : 1.f;
                if (tid%8 == 0) scales[row] = 1.f/s;
            }
#pragma unroll
            for (U e = 0; e < 4; ++e)
                packed[4*((tid%8)/2)+e][row][tid%2] = encode<E4>(__builtin_convertvector(h[e], F)*s);
        }
        __syncthreads();
        F partial[4] = {};
#pragma unroll 2
        for (U e = 0; e < 16; ++e) {
            P a = x[2*((j*16+e)*n+min(t0+l,n-1))+hi];
#pragma unroll
            for (U g = 0; g < 4; ++g) {
                P b = packed[e][16*g+l][hi];
                if constexpr (Dynamic) partial[g] = product<E4,E4>(a,b,partial[g]);
                else result[g] = product<E4,E4>(a,b,result[g]);
            }
        }
        if constexpr (Dynamic)
#pragma unroll
            for (U g = 0; g < 4; ++g) result[g] += partial[g]*scales[16*g+l];
        __syncthreads();
    }
#pragma unroll
    for (U g = 0; g < 4; ++g)
#pragma unroll
        for (U e = 0; e < 8; ++e)
            if (t0+8*hi+e < n) y[size_t(t0+8*hi+e)*r + first+16*g+l] = result[g][e]*restore;
}
}

KERNEL void pack_dot(const float *x, block_q8_1* y, U k) {
    U i = blockIdx.x * 256 + threadIdx.x;
    pack_wave(x[i], y, k, 0, 0, i/k, (i%k)/32);
}
#define ACT(d, tag) \
    KERNEL void act_##tag(const float* x, Operand<d>* out, U n, U k, float s) { trial::pack<d>(x,out,n,k,s); }
ACT(Half,f16)
ACT(Bfloat,bf16)
ACT(E4,fp8)
ACT(E5,bf8)
ACT(Int8,i8)

#define EXPAND(q, d, tag) \
    KERNEL void prep_##q##_##tag(const unsigned char* w, Operand<d>* out, U r, U k, float s) { \
        trial::repack<q,d>(w,out,r,k,s); \
    }
#define FUSED(q, d, tag) \
    KERNEL void reg_##q##_##tag(const unsigned char* w, const Operand<d>* x, float* y, U r, U k, U n, float s, float f) { \
        trial::fused<q,d,4>(w,x,y,r,k,n,s,f); \
    }
#define LDS(q, dyn, tag) \
    KERNEL void lds_##q##_##tag(const unsigned char* w, const P* x, float* y, U r, U k, U n, float s, float f) { \
        trial::lds<q,dyn>(w,x,y,r,k,n,s,f); \
    }
#define CASE(q, decoder, type, dot) \
    KERNEL void baseline_##q(const unsigned char* w, const _Float16* x, float* y, U r, U k, U n) { \
        p16::dense<decoder,4,4,8,256>(w,x,y,r,k,n,0); \
    } \
    KERNEL __launch_bounds__(256) void narrow_##q(const unsigned char* w, const _Float16* x, float* y, U r, U k, U n) { \
        p16::dense<decoder,4,2,8,256>(w,x,y,r,k,n,0); \
    } \
    WINDOW_MV(q, type, dot) \
    EXPAND(q,Half,f16) EXPAND(q,Bfloat,bf16) EXPAND(q,E4,fp8) EXPAND(q,E5,bf8) EXPAND(q,Int8,i8) \
    FUSED(q,Half,f16) FUSED(q,E4,fp8) LDS(q,false,static) LDS(q,true,dynamic)
using D4 = p16::Decoder<p16::Q4_K,64,256,256>;
using D8 = p16::Decoder<p16::Q8_0,64,256,256>;
template<U Q> using AnyD = p16::AnyDecoder<Q,64,256,256>;
CASE(3,D8,Q8_0,q8_0)
CASE(4,D4,Q4_K,q4_K)
CASE(7,AnyD<7>,IQ4_XS,iq4_xs)
CASE(10,AnyD<10>,IQ3_XXS,iq3_xxs)
CASE(11,AnyD<11>,IQ2_S,iq2_s)
CASE(12,AnyD<12>,IQ3_S,iq3_s)
CASE(20,AnyD<20>,IQ2_XXS,iq2_xxs)
