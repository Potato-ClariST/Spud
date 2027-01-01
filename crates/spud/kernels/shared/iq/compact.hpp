#pragma once
// Same FP16 input pitch and FP32 accumulation as iqd_stream. The final
// argument selects a token, not a row. A partial wave slides back for the
// read only. Product::write never touches an already completed token.
#define SPUD_COMPACT(N,Q,T,W,K) \
KERNEL __launch_bounds__(32*W) void iqd_##N##_##Q( \
        const unsigned char* data, const _Float16* x, float* out, \
        U rows, U cols, U count, U first_token) { \
    using D = spud_iq3_dense::Decoder<Q,64,K,32*W,true>; \
    using P = spud::projection::Product<Q,4,T,W,K,false,1,D>; \
    __shared__ __align__(16) typename P::Panel banks[P::Banks]; \
    if (blockDim.x != 32*W || count < P::Span || first_token >= count || cols%256) return; \
    P::template run<true>(data,x,out,rows,cols,count,0,banks,first_token); \
}
#define SPUD_COMPACT_FORMAT(Q) \
    SPUD_COMPACT(c128,Q,2,4,64) \
    SPUD_COMPACT(c192,Q,3,4,64) \
    SPUD_COMPACT(c256,Q,4,4,64) \
    SPUD_COMPACT(c384,Q,3,8,128)
SPUD_COMPACT_FORMAT(10)
SPUD_COMPACT_FORMAT(12)
#undef SPUD_COMPACT_FORMAT
#undef SPUD_COMPACT
