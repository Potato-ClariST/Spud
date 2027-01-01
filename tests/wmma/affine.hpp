// Isolated gfx1201 gate/up experiment. Include immediately after schedule.hip.
#pragma once
#include "weight_trial.hpp"

namespace affine_trial {
using namespace tiles;
using weight_trial::Block;
using weight_trial::Compressed;
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using B8 = short __attribute__((ext_vector_type(8)));
enum Strategy { HalfPair, BfloatTriple, UnsignedControl };

// Superblock b contains eight *different* K32 affine groups.
// Y += sum_g (dot(qw_g,qx_g)*D*sc_g)*dx_g - Dmin*sum_g(mi_g*S_g)
// S_g = dx_g * sum(qx_g), exactly as stored by tile_pack_vec.
// Keep unsigned GGUF q5 values [0,31] in signed int8 registers. This removes
// the previous -16 centering and +16*D*sc compensation, without recoding.
template<U Q>
__device__ __forceinline__ Weight expand(const Block& head, const Compressed& raw, U q, U z) {
    static_assert(Q == 4 || Q == 5);
    const U sel = 0x0100u + q * 0x0202u;
    const U sc = p16::perm(head.sc1, head.sc0, sel);
    Weight w = {};
    w.d0 = head.d * float((sc >> (8*z)) & 255u);
#pragma unroll
    for (U u = 0; u < 2; ++u) {
        Pair v = (raw.low[u] >> (4*z)) & 0x0f0f0f0f;
        if constexpr (Q == 5) v |= ((head.high[u] >> (2*q + z)) & 0x01010101) << 4;
        if (u) w.hi = v;
        else w.lo = v;
    }
    return w;
}

__device__ __forceinline__ float minimum(const Block& b, U g) {
    return float(((g < 4 ? b.mi0 : b.mi1) >> (8*(g & 3))) & 63u);
}

// One lane reads a single token across eight ordered panels. A is indexed by
// token, B by row, with k = lane/16*8 + g. Both gate and up consume the same A.
template<Strategy Mode>
__device__ __forceinline__ void correction(const Panel* a, const Block (&head)[2],
        U h, U c, Vec& gate, Vec& up) {
    Vec x;
#pragma unroll
    for (U g = 0; g < 8; ++g)
        x[g] = reinterpret_cast<const float*>(a[g].sum)[c];
    Vec corr[2] = {};
    if constexpr (Mode == HalfPair) {
        // A stored finite Q8 sum has at most 23 significant bits (11 + 12)
        // and is a multiple of 2^-24. After nearest-half rounding the residue
        // needs <=11 bits. Rescale by 2048 to keep nonzero halves normal.
        // Move tiny high parts wholly to the low term. Oversize sums take
        // a uniform scalar FP32 correction path, with no clamp/quantization.
        float largest = 0.f;
#pragma unroll
        for (U g = 0; g < 8; ++g) largest = fmaxf(largest, fabsf(x[g]));
        if (__any(largest > 65504.f)) {
#pragma unroll 1
            for (U g = 0; g < 8; ++g) {
                const Vec s = a[g].sum[h];
#pragma unroll
                for (U m = 0; m < 2; ++m) corr[m] += minimum(head[m],g)*s;
            }
        } else {
            H8 lhs;
#pragma unroll
            for (U g = 0; g < 8; ++g) {
                const _Float16 hi = fabsf(x[g]) < 0x1p-14f ? _Float16(0) : _Float16(x[g]);
                const _Float16 lo = _Float16((x[g]-float(hi))*0x1p11f);
                lhs[g] = h ? lo : hi;
            }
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
        // Split by truncating eight significant bits twice. All remaining
        // significant bits fit the third BF16 and all three exponents are
        // normal or zero for finite Q8 sums, including the large-sum tail.
        B8 lhs, tail;
#pragma unroll
        for (U g = 0; g < 8; ++g) {
            const U top = __float_as_uint(x[g]) & 0xffff0000u;
            const float r = x[g] - __uint_as_float(top);
            const U mid = __float_as_uint(r) & 0xffff0000u;
            const U low = __float_as_uint(r-__uint_as_float(mid));
            lhs[g] = short((h ? mid : top) >> 16);
            tail[g] = h ? 0 : short(low >> 16);
        }
#pragma unroll
        for (U m = 0; m < 2; ++m) {
            B8 rhs;
#pragma unroll
            for (U g = 0; g < 8; ++g) rhs[g] = short(__float_as_uint(minimum(head[m],g)) >> 16);
            Vec p = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(lhs,rhs,Vec{});
            corr[m] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(tail,rhs,p);
        }
    }
    gate -= head[0].dm*corr[0];
    up -= head[1].dm*corr[1];
}

template<U Q, Strategy Mode>
__device__ __forceinline__ void gate_up(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Panel* __restrict__ x, _Float16* __restrict__ out,
    U k, U rows, U n, const uint3* __restrict__ desc) {
    const U ix = blockIdx.y;
    const uint3 run = desc[ix];
    if (!run.z) return;
    const U lane = threadIdx.x%32, h = lane/16, c = lane%16;
    const U row = 64*blockIdx.x + 16*(threadIdx.x/32) + c;
    const size_t offset = (size_t(run.x)*rows+row)*(k/256)*schedule::span<Q>;
    const Byte* weights[2] = {gate+offset,up+offset};
    const Panel* panel = x + size_t(schedule::stripe(run,ix))*(k/32);
    Vec acc[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < k/256; ++b) {
        Block head[2];
        Compressed next[2];
#pragma unroll
        for (U m = 0; m < 2; ++m) {
            const auto* ptr = weights[m] + b*schedule::span<Q>;
            head[m] = weight_trial::begin<Q>(ptr,h);
            next[m] = weight_trial::load<Q>(ptr,0,h);
        }
        if constexpr (Mode != UnsignedControl) {
#pragma unroll
            for (U t = 0; t < 4; ++t) {
                __builtin_amdgcn_sched_barrier(0);
                if (16*t >= run.z) continue;
                correction<Mode>(panel+size_t(t)*(k/32)+8*b,head,h,c,acc[0][t],acc[1][t]);
            }
        }
#pragma unroll 1
        for (U q = 0; q < 4; ++q) {
            const Compressed current[2] = {next[0],next[1]};
            if (q < 3) {
#pragma unroll
                for (U m = 0; m < 2; ++m)
                    next[m] = weight_trial::load<Q>(weights[m]+b*schedule::span<Q>,q+1,h);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
            for (U z = 0; z < 2; ++z) {
                Weight w[2];
#pragma unroll
                for (U m = 0; m < 2; ++m) {
                    w[m] = expand<Q>(head[m],current[m],q,z);
                    if constexpr (Mode == UnsignedControl) {
                        const U mi = p16::perm(head[m].mi1,head[m].mi0,0x0100u+q*0x0202u);
                        w[m].d1 = -head[m].dm*float((mi >> (8*z)) & 255u);
                    }
                }
#pragma unroll
                for (U t = 0; t < 4; ++t) {
                    __builtin_amdgcn_sched_barrier(0);
                    if (16*t >= run.z) continue;
                    const auto& a = panel[size_t(t)*(k/32)+8*b+2*q+z];
                    const Vec d = a.scale[h];
                    const auto gate_dot = multiply<Q>(a.q[lane],w[0]);
                    const auto up_dot = multiply<Q>(a.q[lane],w[1]);
                    if constexpr (Mode == UnsignedControl) {
                        const Vec s = a.sum[h];
                        acc[0][t] = restore<Q>(acc[0][t],gate_dot,w[0],d,s);
                        acc[1][t] = restore<Q>(acc[1][t],up_dot,w[1],d,s);
                    } else {
                        acc[0][t] += (__builtin_convertvector(gate_dot.first,Vec)*w[0].d0)*d;
                        acc[1][t] += (__builtin_convertvector(up_dot.first,Vec)*w[1].d0)*d;
                    }
                }
            }
        }
    }
    out += size_t(row/64)*n*64+row%64;
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U idx = 16*t+8*h+e;
            if (idx >= run.z) continue;
            const float g = acc[0][t][e];
            const float y = g*(acc[1][t][e]*p16::XS)/(1.f+expf(-g));
            out[size_t(run.y+idx)*64] = p16::settle(_Float16(y));
        }
}
}
#define AFFINE_TRIAL(label,q,mode) \
KERNEL __launch_bounds__(128) void affine_##label##_##q( \
    const unsigned char* gate,const unsigned char* up,const tiles::Panel* x,_Float16* out, \
    U k,U rows,U n,const uint3* desc,U /*prior*/) { \
    affine_trial::gate_up<q,affine_trial::mode>(gate,up,x,out,k,rows,n,desc); \
}
AFFINE_TRIAL(trial,4,HalfPair)
AFFINE_TRIAL(trial,5,HalfPair)
AFFINE_TRIAL(wide,4,BfloatTriple)
AFFINE_TRIAL(wide,5,BfloatTriple)
AFFINE_TRIAL(raw,4,UnsignedControl)
AFFINE_TRIAL(raw,5,UnsignedControl)
#undef AFFINE_TRIAL
