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

#include "flow.hpp"
#define TRY_FLOW(N,Q,M,L) \
KERNEL __launch_bounds__(256) void iqd_##N##_##Q( \
        const unsigned char* data, const _Float16* x, float* out, U rows, U cols, U count, U first) { \
    flow::run<Q,M,L>(data,x,out,rows,cols,count,first); \
}
#define FLOW_SET(Q) \
    TRY_FLOW(c1,Q,1,true) \
    TRY_FLOW(c2,Q,2,true) \
    TRY_FLOW(c3,Q,3,true) \
    TRY_FLOW(c4,Q,4,true)
FLOW_SET(10)
FLOW_SET(12)
FLOW_SET(11)
TRY_FLOW(stream,11,0,true)
TRY_FLOW(craw,11,0,false)
