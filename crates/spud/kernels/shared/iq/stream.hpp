#pragma once
// Include after projection.hpp and the IQ3 decoder. Reuse the projection
// activation queue, partial-wave handling and bank publication protocol.
#define SPUD_IQS(name,Q,R,T,W,S,cached,local,ahead) \
KERNEL __launch_bounds__(32*W) void name( \
    const unsigned char* data, const _Float16* x, float* out, U rows, U cols, U count, U first) { \
    using D = spud_iq3_dense::Decoder<Q,16*R,S,32*W,cached>; \
    spud::projection::Product<Q,R,T,W,S,local,ahead,D>::launch(data,x,out,rows,cols,count,first); \
}
// Keep the original standalone benchmark's declaration order. The service
// instantiates only the two selected specializations.
#define SPUD_IQS_PRIMARY(Q) SPUD_IQS(iqd_stream_##Q,Q,4,4,8,128,true,false,1)
#ifdef SPUD_IQ_STREAM_ONLY
#define SPUD_IQS_SET(Q) SPUD_IQS_PRIMARY(Q)
#else
#define SPUD_IQS_SET(Q) \
SPUD_IQS_PRIMARY(Q) \
SPUD_IQS(iqd_stream_raw_##Q,Q,4,4, 8,128,false,false,1) \
SPUD_IQS(iqd_flow_##Q,      Q,4,4, 8,256,true, false,1) \
SPUD_IQS(iqd_flow_raw_##Q,  Q,4,4, 8,256,false,false,1) \
SPUD_IQS(iqd_local_##Q,     Q,4,4, 8,128,true, true, 1) \
SPUD_IQS(iqd_ahead_##Q,     Q,4,4, 8,128,true, true, 2) \
SPUD_IQS(iqd_short_##Q,     Q,4,2, 8,128,true, false,1) \
SPUD_IQS(iqd_thin_##Q,      Q,2,4, 8,256,true, false,1) \
SPUD_IQS(iqd_bulk_##Q,      Q,4,4,16,256,true, false,1)
#endif
SPUD_IQS_SET(10)
SPUD_IQS_SET(12)
#undef SPUD_IQS_SET
#undef SPUD_IQS_PRIMARY
#undef SPUD_IQS
