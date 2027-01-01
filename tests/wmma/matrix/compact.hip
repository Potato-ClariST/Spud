#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#include "formats.hpp"
#define SPUD_PROJECTION_TEMPLATE_ONLY
#define SPUD_IQ_STREAM_ONLY
#include "kernels/shared/projection/projection.hpp"
#include "kernels/shared/iq/dense.hpp"
#include "kernels/shared/iq/stream.hpp"

#define TRY_TILE(NAME,F,R,T,W,K,A) \
KERNEL __launch_bounds__(32*W) void iqd_##NAME##_##F( \
    const unsigned char* data, const _Float16* x, float* out, U rows, U cols, U count, U first) { \
    using D=spud_iq3_dense::Decoder<F,16*R,K,32*W,true>; \
    using P=spud::projection::Product<F,R,T,W,K,false,A,D>; \
    __shared__ __align__(16) typename P::Panel banks[P::Banks]; \
    if (blockDim.x!=32*W || count<P::Span || cols%256) return; \
    P::template run<true>(data,x,out,rows,cols,count,first,banks); \
}
#define TRY_FORMAT(Q) \
    TRY_TILE(c64,Q,4,1,4,64,1) \
    TRY_TILE(c128,Q,4,2,4,64,1) \
    TRY_TILE(c256,Q,4,4,4,64,1) \
    TRY_TILE(c256q,Q,4,4,4,64,2) \
    TRY_TILE(c256h,Q,2,4,4,128,1) \
    TRY_TILE(c256f,Q,4,4,4,128,1) \
    TRY_TILE(c192,Q,4,3,4,64,1) \
    TRY_TILE(c384,Q,4,3,8,128,1) \
    TRY_TILE(c256w,Q,4,2,8,128,1) \
    TRY_TILE(c512,Q,4,4,8,128,1)
TRY_FORMAT(10)
TRY_FORMAT(12)
