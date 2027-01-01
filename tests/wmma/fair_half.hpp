// Isolated IQ3 experiments. All variants read the unmodified
// p16_pack_pairs operand and produce the native FP16 operand of expert down.
#pragma once

namespace fair_half {
using namespace p16;
using p16::H;

// Same indices, scales and p16::signs as Format<10/12>::eight. Only the
// source of the magnitude and IQ3_XXS sign lookups changes in the LDS arm.
template<U Q>
__device__ __forceinline__ void cached_quarter(const B* p, U q, U hi,
                                                const U* lut, H8 (&v)[4]) {
    static_assert(Q == 10 || Q == 12);
#pragma unroll
    for (U k = 0; k < 4; ++k) {
        const U i = 8*q + 2*k + hi, g = i/4;
        if constexpr (Q == 10) {
            const U s = *reinterpret_cast<const Word*>(p + 66 + 4*g);
            const U sign = lut[256 + ((s >> (7*(i%4))) & 127u)];
            v[k] = p16::signs(lut[p[2+2*i]], lut[p[3+2*i]], sign,
                              half_at(p)*(float(s >> 28) + .5f)*.5f);
        } else {
            const U top = U(p[66+g]) >> (2*(i%4));
            v[k] = p16::signs(lut[p[2+2*i] | ((top & 1u) << 8)],
                              lut[p[3+2*i] | ((top & 2u) << 7)], p[74+i],
                              half_at(p)*float(1u + 2u*((U(p[106+i/8]) >> (4*(g%2))) & 15u)));
        }
    }
}

template<U Q, bool Lean, bool Cached>
__device__ __forceinline__ void run_gate_up(
    const B* __restrict__ gate, const B* __restrict__ up,
    const H* __restrict__ x, H* __restrict__ out, U cols, U rows, U n, U tokens,
    const uint3* __restrict__ tiles, const U* __restrict__ pairs) {
    static_assert((Q == 10 || Q == 12) && PAIR_SPAN == 64);
    static_assert(!Cached || Lean);
    using W = Any<Q>;
    constexpr U T = 4;
    const U lane = threadIdx.x % 32, c = lane % 16, hi = lane / 16;
    const uint3 run = tiles[blockIdx.y];
    if (!run.z) return;  // Uniform for all four waves, including the LUT arm.
    const U row = (blockIdx.x * (blockDim.x/32) + threadIdx.x/32)*16 + c;
    const size_t stride = W::row_bytes(cols), base = (size_t(run.x)*rows + row)*stride;
    const B* w[2] = {gate + base, up + base};
    const H* a[T];
#pragma unroll
    for (U t = 0; t < T; ++t) {
        const U token = pairs[run.y + min(t*16 + c, run.z-1)] >> 8;
        a[t] = x + size_t(token)*PAIR_SPAN + 8*hi;
    }

    const U* lut = nullptr;
    if constexpr (Cached) {
        // One table per CTA for both projections. The 128 sign entries of
        // IQ3_XXS are promoted to words, to keep table addressing uniform.
        __shared__ U table[Q == 10 ? 384 : 512];
        const U i = threadIdx.x;
        if constexpr (Q == 10) {
            table[i] = iq3xxs_grid[i];
            table[i+128] = iq3xxs_grid[i+128];
            table[i+256] = ksigns_iq2xs[i];
        } else {
#pragma unroll
            for (U j = 0; j < 512; j += 128) table[i+j] = iq3s_grid[i+j];
        }
        __syncthreads();
        lut = table;
    }

    F8 sum[2][T] = {};
    constexpr int Unroll = Lean ? 1 : 4;
#pragma unroll Unroll
    for (U j = 0; j < cols/64; ++j) {
        __builtin_amdgcn_sched_barrier(0);
        const size_t step = size_t(j)*tokens*PAIR_SPAN;
        const size_t off = size_t(j/4)*W::SUPER;
        if constexpr (!Lean) {
            // Original K64 loop and unroll. Guard whole 16-token tiles only.
            H8 v[2][4], u[T][4];
#pragma unroll
            for (U t = 0; t < T; ++t) {
                if (16*t >= run.z) continue;
#pragma unroll
                for (U k = 0; k < 4; ++k)
                    u[t][k] = reinterpret_cast<const H8*>(a[t] + step)[2*k];
            }
#pragma unroll
            for (U r = 0; r < 2; ++r) W::quarter(w[r] + off, j%4, hi, v[r]);
#pragma unroll
            for (U k = 0; k < 4; ++k)
#pragma unroll
                for (U t = 0; t < T; ++t) {
                    if (16*t >= run.z) continue;
#pragma unroll
                    for (U r = 0; r < 2; ++r)
                        sum[r][t] = mma(u[t][k], v[r][k], sum[r][t]);
                }
        } else {
            // Decode both projections once per K64. Carry only one tile of
            // activation fragments at a time. Leave unconditional t=0 last.
            H8 v[2][4];
#pragma unroll
            for (U r = 0; r < 2; ++r) {
                if constexpr (Cached) cached_quarter<Q>(w[r] + off, j%4, hi, lut, v[r]);
                else W::quarter(w[r] + off, j%4, hi, v[r]);
            }
#pragma unroll
            for (U it = 0; it < T; ++it) {
                const U t = T-1-it;
                __builtin_amdgcn_sched_barrier(0);
                if (16*t >= run.z) continue;
                const auto* frag = reinterpret_cast<const H8*>(a[t] + step);
#pragma unroll
                for (U k = 0; k < 4; ++k) {
                    const H8 u = frag[2*k];
#pragma unroll
                    for (U r = 0; r < 2; ++r)
                        sum[r][t] = mma(u, v[r][k], sum[r][t]);
                }
            }
        }
    }

    out += size_t(row/PAIR_SPAN)*n*PAIR_SPAN + row%PAIR_SPAN;
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U p = t*16 + hi*8 + e;
            const float g = sum[0][t][e]*OUT;
            const float v = g*(sum[1][t][e]*(OUT*XS))/(1.f + expf(-g));
            if (p < run.z) out[size_t(run.y+p)*PAIR_SPAN] = settle(H(v));
        }
}
}

#define FAIR_HALF(label, q, lean, cached) \
KERNEL __launch_bounds__(128) void fp_##label##_##q( \
    const unsigned char* gate, const unsigned char* up, const _Float16* x, _Float16* out, \
    U cols, U rows, U n, U tokens, const uint3* tiles, const U* pairs) { \
    fair_half::run_gate_up<q,lean,cached>(gate,up,x,out,cols,rows,n,tokens,tiles,pairs); \
}
FAIR_HALF(skip,10,false,false)
FAIR_HALF(skip,12,false,false)
FAIR_HALF(lean,10,true,false)
FAIR_HALF(lean,12,true,false)
FAIR_HALF(lut,10,true,true)
FAIR_HALF(lut,12,true,true)
#undef FAIR_HALF
