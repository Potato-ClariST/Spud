#pragma once
// Two compressed projections on a shared activation. Product supplies the
// K16 accumulation, ping-pong panels, and the unchanged FP16 output ABI.
#include "short_q4.hpp"
#include "gated.hpp"
#include "../iq/two.hpp"

#define DUAL(Tag,Q,Width,Tokens) \
KERNEL __launch_bounds__(256) void dual_##Tag##_##Width( \
    const unsigned char* gate,const unsigned char* up,const _Float16* x,_Float16* dst, \
    U rows,U cols,U count,U first){ \
    using P=spud::projection::Product<Q,4,Tokens,8,128,false,1,Decoder_##Tag>; \
    spud::projection::Gated<P>::template run<false>(gate,up,x,dst,rows,cols,count,first); \
}
#ifdef SPUD_TEST_TAIL
#define EXTRA_WIDTH(Tag,Q) DUAL(Tag,Q,128,1)
#else
#define EXTRA_WIDTH(Tag,Q)
#endif
#define WIDTHS(Tag,Q) EXTRA_WIDTH(Tag,Q) DUAL(Tag,Q,256,2) DUAL(Tag,Q,384,3) DUAL(Tag,Q,512,4)
#define NATIVE(Tag,Q) using Decoder_##Tag=p16::Decoder<p16::Q,64,128,256>; WIDTHS(Tag,p16::Q)
NATIVE(iq4,IQ4_XS)
using Decoder_q4=spud::projection::ShortQ4;
WIDTHS(q4,p16::Q4_K)
NATIVE(q5,Q5_K)
NATIVE(q6,Q6_K)
NATIVE(q8,Q8_0)
using Decoder_iq3=spud_iq3_dense::Decoder<12,64,128,256,true>;
using Decoder_iq2s=spud::projection::Two<true>;
WIDTHS(iq3,12)
WIDTHS(iq2s,11)

#undef EXTRA_WIDTH
#undef NATIVE
#undef WIDTHS
#undef DUAL
