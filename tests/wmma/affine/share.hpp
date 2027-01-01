// Optional two-bank LDS staging of the K256 affine correction.
// Every wave contributes one 16-token stripe; all four consume active stripes.
// Include after schedule.hip, with ../affine.hpp available.
#pragma once
#include "../affine.hpp"

namespace affine_trial {
template<Strategy Mode> struct Cache;
template<> struct Cache<HalfPair> {
    H8 lhs[4][32];
    U large[4];
};
template<> struct Cache<BfloatTriple> {
    B8 lhs[4][32], tail[4][32];
};

template<Strategy Mode>
__device__ __forceinline__ void stage(Cache<Mode>& cache, const Panel* p, U wave, U lane) {
    Vec x;
#pragma unroll
    for (U g = 0; g < 8; ++g)
        x[g] = reinterpret_cast<const float*>(p[g].sum)[lane%16];
    if constexpr (Mode==HalfPair) {
        float largest = 0.f;
#pragma unroll
        for (U g = 0; g < 8; ++g) largest = fmaxf(largest,fabsf(x[g]));
        const int big = __any(largest>65504.f);
        if (!lane) cache.large[wave] = U(big);
        if (!big) {
            H8 lhs;
#pragma unroll
            for (U g = 0; g < 8; ++g) {
                const _Float16 hi = fabsf(x[g])<0x1p-14f ? _Float16(0) : _Float16(x[g]);
                const _Float16 lo = _Float16((x[g]-float(hi))*0x1p11f);
                lhs[g] = lane>=16 ? lo : hi;
            }
            cache.lhs[wave][lane] = lhs;
        }
    } else {
        B8 lhs, tail;
#pragma unroll
        for (U g = 0; g < 8; ++g) {
            const U top = __float_as_uint(x[g]) & 0xffff0000u;
            const float r = x[g]-__uint_as_float(top);
            const U mid = __float_as_uint(r) & 0xffff0000u;
            const U low = __float_as_uint(r-__uint_as_float(mid));
            lhs[g] = short((lane>=16 ? mid : top) >> 16);
            tail[g] = lane>=16 ? 0 : short(low >> 16);
        }
        cache.lhs[wave][lane] = lhs;
        cache.tail[wave][lane] = tail;
    }
}

template<Strategy Mode>
__device__ __forceinline__ void consume(const Cache<Mode>& cache, const Panel* p,
    U t, U lane, const Block (&head)[2], Vec& gate, Vec& up) {
    const U h = lane/16;
    Vec corr[2] = {};
    if constexpr (Mode == HalfPair) {
        if (cache.large[t]) {
#pragma unroll 1
            for (U g = 0; g < 8; ++g) {
                const Vec s = p[g].sum[h];
#pragma unroll
                for (U m = 0; m < 2; ++m) corr[m] += minimum(head[m],g)*s;
            }
        } else {
            const H8 lhs = cache.lhs[t][lane];
#pragma unroll
            for (U m = 0; m < 2; ++m) {
                H8 rhs;
#pragma unroll
                for (U g = 0; g < 8; ++g)
                    rhs[g] = _Float16(minimum(head[m],g)*(h ? 0x1p-11f : 1.f));
                corr[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(lhs,rhs,Vec{});
            }
        }
    } else {
        const B8 lhs = cache.lhs[t][lane], tail = cache.tail[t][lane];
#pragma unroll
        for (U m = 0; m < 2; ++m) {
            B8 rhs;
#pragma unroll
            for (U g = 0; g < 8; ++g) rhs[g] = short(__float_as_uint(minimum(head[m],g)) >> 16);
            Vec z = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(lhs,rhs,Vec{});
            corr[m] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(tail,rhs,z);
        }
    }
    gate -= head[0].dm*corr[0];
    up -= head[1].dm*corr[1];
}

template<U Q, Strategy Mode>
__device__ __forceinline__ void shared_gate_up(
    const Byte* __restrict__ gate, const Byte* __restrict__ up, const Panel* __restrict__ x,
    _Float16* __restrict__ out, U k, U rows, U n, const uint3* __restrict__ desc) {
    const U ix=blockIdx.y;
    const uint3 run=desc[ix];
    if (!run.z) return;
    const U lane=threadIdx.x%32, wave=threadIdx.x/32, h=lane/16;
    const U row=64*blockIdx.x+16*wave+lane%16;
    const size_t offset=(size_t(run.x)*rows+row)*(k/256)*schedule::span<Q>;
    const Byte* weights[2]={gate+offset,up+offset};
    const Panel* panel=x+size_t(schedule::stripe(run,ix))*(k/32);
    __shared__ Cache<Mode> banks[2];
    Vec acc[2][4]={};
#pragma unroll 1
    for (U b=0; b<k/256; ++b) {
        Cache<Mode>& cache=banks[b&1];
        Block head[2];
        Compressed next[2];
#pragma unroll
        for (U m=0; m<2; ++m) {
            const auto* ptr=weights[m]+b*schedule::span<Q>;
            head[m]=weight_trial::begin<Q>(ptr,h);
            next[m]=weight_trial::load<Q>(ptr,0,h);
        }
        if (16*wave<run.z)
            stage<Mode>(cache,panel+size_t(wave)*(k/32)+8*b,wave,lane);
        // No lane exits after the uniform empty-run check. On entry to b+2
        // every consumer of bank b has passed this barrier for b+1.
        __syncthreads();
#pragma unroll
        for (U t=0; t<4; ++t) {
            __builtin_amdgcn_sched_barrier(0);
            if (16*t>=run.z) continue;
            consume<Mode>(cache,panel+size_t(t)*(k/32)+8*b,t,lane,head,acc[0][t],acc[1][t]);
        }
#pragma unroll 1
        for (U q=0; q<4; ++q) {
            const Compressed current[2]={next[0],next[1]};
            if (q<3) {
#pragma unroll
                for (U m=0; m<2; ++m)
                    next[m]=weight_trial::load<Q>(weights[m]+b*schedule::span<Q>,q+1,h);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
            for (U z=0; z<2; ++z) {
                const auto w0=expand<Q>(head[0],current[0],q,z);
                const auto w1=expand<Q>(head[1],current[1],q,z);
#pragma unroll
                for (U t=0; t<4; ++t) {
                    __builtin_amdgcn_sched_barrier(0);
                    if (16*t>=run.z) continue;
                    const auto& a=panel[size_t(t)*(k/32)+8*b+2*q+z];
                    const Vec d=a.scale[h];
                    const auto gate_dot=multiply<Q>(a.q[lane],w0);
                    const auto up_dot=multiply<Q>(a.q[lane],w1);
                    acc[0][t]+=(__builtin_convertvector(gate_dot.first,Vec)*w0.d0)*d;
                    acc[1][t]+=(__builtin_convertvector(up_dot.first,Vec)*w1.d0)*d;
                }
            }
        }
    }
    out+=size_t(row/64)*n*64+row%64;
#pragma unroll
    for (U t=0; t<4; ++t)
#pragma unroll
        for (U e=0; e<8; ++e) {
            const U idx=16*t+8*h+e;
            if (idx>=run.z) continue;
            const float g=acc[0][t][e];
            const float y=g*(acc[1][t][e]*p16::XS)/(1.f+expf(-g));
            out[size_t(run.y+idx)*64]=p16::settle(_Float16(y));
        }
}
}

#define LDS_AFFINE(label,q,mode) \
KERNEL __launch_bounds__(128) void affine_##label##_##q( \
    const unsigned char* gate,const unsigned char* up,const tiles::Panel* x,_Float16* out, \
    U k,U rows,U n,const uint3* desc,U /*prior*/) { \
    affine_trial::shared_gate_up<q,affine_trial::mode>(gate,up,x,out,k,rows,n,desc); \
}
LDS_AFFINE(share,4,HalfPair)
LDS_AFFINE(share,5,HalfPair)
LDS_AFFINE(wshare,4,BfloatTriple)
LDS_AFFINE(wshare,5,BfloatTriple)
#undef LDS_AFFINE
