#pragma once
// Multiple projections of one Q8_1 row. No intermediate concatenation and
// no split-K reduction. Each block takes exactly the native dot/row tree of
// its format. Lead with the small projections to hide their short grids.
namespace spud::decode {
template<bool Gate>
__device__ __forceinline__ void bundle(
        const block_q8_1 *x, U k,
        const unsigned char *a, float *ya, U na,
        const unsigned char *b, float *yb, U nb,
        const unsigned char *c, float *yc, U nc,
        const unsigned char *d, float *yd) {
    U bx = blockIdx.x;
    if (bx < nc / 4) {
        spud_mmvq<GGML_TYPE_Q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
            c, x, yc, k, nc, 0, bx);
        return;
    }
    bx -= nc / 4;
    if (bx < (na + nb) / 4) {
        const bool second = bx < nb / 4;
        iqs::run<true,128,2,false>(second ? b : a, x, second ? yb : ya,
            k, second ? nb : na, 0, 0, second ? bx : bx - nb / 4);
        return;
    }
    if constexpr (Gate) {
        __shared__ iq3::Tables table;
        table.init<128>();
        __syncthreads();
        iq3::project<false,false,1,iq3::raw_group>(table, d, nullptr, x, yd,
            k / 32, bx - (na + nb) / 4);
    }
}
}

#define SPUD_BUNDLE(name, gate) \
KERNEL void __launch_bounds__(128) name( \
        const block_q8_1 *x, U k, \
        const unsigned char *a, float *ya, U na, \
        const unsigned char *b, float *yb, U nb, \
        const unsigned char *c, float *yc, U nc, \
        const unsigned char *d, float *yd) { \
    spud::decode::bundle<gate>(x,k,a,ya,na,b,yb,nb,c,yc,nc,d,yd); \
}
SPUD_BUNDLE(sp_bundle_iq2s_q4, false)
SPUD_BUNDLE(sp_bundle_iq2s_q4_iq3, true)
#undef SPUD_BUNDLE
