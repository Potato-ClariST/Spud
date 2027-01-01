// Compile only opt-in matrix experiments. All dot implementations retain
// the repository's existing GGML headers, codebooks and source notices.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#define SPUD_MATRIX_TRIAL
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#include "dense_math.hpp"
#define SPUD_WAVE_TEMPLATE_ONLY
#include "kernels/shared/decode/wave_pair.hpp"

#define EXPAND(Name,Type,Dot) \
SPUD_WAVE(Name,Type,Dot,gl2,2,true,1) \
SPUD_WAVE(Name,Type,Dot,gl1,1,true,1) \
SPUD_WAVE(Name,Type,Dot,mv4,4,false,1) \
SPUD_WAVE(Name,Type,Dot,vr2,2,false,4)
#define MAKE(Name,Type,Dot) EXPAND(Name,Type,vec_dot_##Dot##_q8_1)
MAKE(q4,Q4_K,q4_K)
MAKE(q5,Q5_K,q5_K)
MAKE(q6,Q6_K,q6_K)
MAKE(q8,Q8_0,q8_0)
SPUD_PACKED(MAKE)
SPUD_OTHER(MAKE)
EXPAND(q8k,Q8_K,spud::decode::packed_q8k)
#undef MAKE
#undef EXPAND
#undef SPUD_WAVE
#include "formats.hpp"
#define SPUD_PROJECTION_TEMPLATE_ONLY
#define SPUD_IQ_STREAM_ONLY
#include "kernels/shared/projection/projection.hpp"
#include "kernels/shared/iq/dense.hpp"
#include "kernels/shared/iq/two.hpp"
#include "kernels/shared/projection/gated.hpp"

#include "panel.hpp"
#define SPUD_TEST_TAIL
#include "kernels/shared/projection/dual.hpp"

#define SMALL(Tag,Decoder) \
KERNEL __launch_bounds__(128) void dual_##Tag##_192( \
    const unsigned char* gate,const unsigned char* up,const _Float16* x,_Float16* dst, \
    U rows,U cols,U count,U first){ \
    using P=spud::projection::Product<0,4,3,4,128,false,1,Twin<Decoder>>; \
    spud::projection::Gated<P>::template run<false>(gate,up,x,dst,rows,cols,count,first); \
}
using Raw3=spud_iq3_dense::Decoder<12,64,128,256,false>;
SMALL(iq3,Raw3)
SMALL(iq2s,spud::projection::Two<false>)
SMALL(q4,Decoder_q4)
SMALL(q5,Decoder_q5)
SMALL(q6,Decoder_q6)
SMALL(q8,Decoder_q8)
SMALL(iq4,Decoder_iq4)

// Each byte position cycles over all 256 input patterns, including
// noncanonical ternary fields. Exercise the last word of each strip.
KERNEL void packed_trit_check(const unsigned char *src, U *errors) {
    const U lane = threadIdx.x;
    const U row = blockIdx.x;
    const auto *p = src + 66 * row;
    const U i = lane * 4;
    errors[row * 64 + lane] =
        (spud_quant::Low<27>::four(p,i) != spud_quant::PackedTrit<27>::four(p,i)) |
        ((spud_quant::Low<28>::four(p,i) != spud_quant::PackedTrit<28>::four(p,i)) << 1);
}
