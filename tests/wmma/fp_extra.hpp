// L0 after compact.hip. Reuse its FP16 gather and WMMA helpers with the
// production Tuned decoders. The numeric suffixes match tests/wmma/routed.hip.
#pragma once
namespace fp_extra {
using namespace p16;
using p16::H;

template<U Encoding, bool Prefetch>
__device__ __forceinline__ void gate_up_tiles(
    const B* __restrict__ gate, const B* __restrict__ up,
    const H* __restrict__ x, H* __restrict__ out, U cols, U rows, U n, U tokens,
    const uint3* __restrict__ tiles, const U* __restrict__ pairs) {
    static_assert(Encoding == Q4_K || Encoding == Q5_K || Encoding == IQ4_XS);
    static_assert(PAIR_SPAN == 64);
    using W = Tuned<Encoding>;
    const uint3 run = tiles[blockIdx.y];
    if (!run.z) return;
    const U c = threadIdx.x%16, hi = (threadIdx.x%32)/16;
    const U row = 64*blockIdx.x + 16*(threadIdx.x/32) + c;
    const size_t base = (size_t(run.x)*rows + row)*W::row_bytes(cols);
    const H* a[4] = {};
#pragma unroll
    for (U t = 0; t < 4; ++t) {
        if (16*t >= run.z) continue;
        const U token = pairs[run.y + min(16*t+c,run.z-1)] >> 8;
        a[t] = x + size_t(token)*PAIR_SPAN + 8*hi;
    }

    F8 sum[2][4] = {};
    // Keep q constant within each unrolled K256 superblock and retain the
    // native scale, minimum and high-bit computations for every quarter.
#pragma unroll 4
    for (U j = 0; j < cols/64; ++j) {
        if constexpr (Prefetch || shared_header<W>) __builtin_amdgcn_sched_barrier(0);
        const size_t step = size_t(j)*tokens*PAIR_SPAN;
        const size_t at = base + size_t(j/4)*W::SUPER;
        H8 u[4][4], v[2][4];
        iq_half_fast::gather(a[0]+step,u[0]);
        if constexpr (!Prefetch) {
#pragma unroll
            for (U t = 1; t < 4; ++t)
                if (16*t < run.z) iq_half_fast::gather(a[t]+step,u[t]);
        }
        W::quarter(gate+at,j%4,hi,v[0]);
        W::quarter(up+at,j%4,hi,v[1]);
        if constexpr (Prefetch) {
            // Issue the next active tile before consuming the current one.
            // Only independent token tiles change order, never the K16 terms.
#pragma unroll
            for (U t = 0; t < 4; ++t) {
                if (16*t >= run.z) continue;
                if (t < 3 && 16*(t+1) < run.z)
                    iq_half_fast::gather(a[t+1]+step,u[t+1]);
                __builtin_amdgcn_sched_barrier(0);
                iq_half_fast::product(u[t],v,sum[0][t],sum[1][t]);
            }
        } else {
            // Original K16 / token tile / projection order, skipping empty tiles.
#pragma unroll
            for (U k = 0; k < 4; ++k)
#pragma unroll
                for (U t = 0; t < 4; ++t) {
                    if (16*t >= run.z) continue;
#pragma unroll
                    for (U r = 0; r < 2; ++r)
                        sum[r][t] = mma(u[t][k],v[r][k],sum[r][t]);
                }
        }
    }
    out += size_t(row/PAIR_SPAN)*n*PAIR_SPAN + row%PAIR_SPAN;
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U p = 16*t + 8*hi + e;
            if (p >= run.z) continue;
            const float g = sum[0][t][e]*OUT;
            const float v = g*(sum[1][t][e]*(OUT*XS))/(1.f + expf(-g));
            out[size_t(run.y+p)*PAIR_SPAN] = settle(H(v));
        }
}
}

#define EXTRA_GATE_UP(label, code, enc, ahead) \
KERNEL __launch_bounds__(128) void extra_##label##_##code( \
    const unsigned char* gate, const unsigned char* up, const _Float16* x, _Float16* out, \
    U cols, U rows, U n, U tokens, const uint3* tiles, const U* pairs) { \
    fp_extra::gate_up_tiles<p16::enc,ahead>(gate,up,x,out,cols,rows,n,tokens,tiles,pairs); \
}
#define EXTRA_FORMAT(code, enc) \
    EXTRA_GATE_UP(skip,code,enc,false) \
    EXTRA_GATE_UP(fast,code,enc,true)
EXTRA_FORMAT(4,Q4_K)
EXTRA_FORMAT(5,Q5_K)
EXTRA_FORMAT(7,IQ4_XS)
#undef EXTRA_FORMAT
#undef EXTRA_GATE_UP
