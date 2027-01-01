#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "kernels/shared/norm/prompt.hpp"

// Original norm_pack_prompt ABI. The caller supplies four 2,048-wide
// streams per token and a 260-float code row when injection is active.
#define SHARED_NORM(name, registers, policy, prefetch) \
KERNEL __launch_bounds__(256) void name(float *streams, const float *code, const float *values, \
        const float *gain, float *scales, shared_norm::D4 *q, U width, U layout, U stride) { \
    const shared_norm::Rows<2048, 4, 260, 256> rows{streams, code, values, gain}; \
    rows.pack<registers, shared_norm::policy, prefetch>(scales, q, stride, 1.e-6f); \
}
SHARED_NORM(normx_async, false, Cached, false)
SHARED_NORM(normx_streamio, false, StreamBoth, false)
SHARED_NORM(normx_tile, true, Cached, false)
SHARED_NORM(normx_load, false, StreamLoad, false)
SHARED_NORM(normx_store, false, StreamStore, false)
SHARED_NORM(normx_queue, false, Cached, true)
SHARED_NORM(normx_queue_io, false, StreamBoth, true)
SHARED_NORM(normx_tile_io, true, StreamBoth, true)
#undef SHARED_NORM

#define GROUPED_NORM(name, count, biased) \
KERNEL __launch_bounds__(256) void name(float *streams, const float *code, const float *values, \
        const float *gain, float *scales, shared_norm::D4 *q, U width, U layout, U stride) { \
    const shared_norm::Rows<2048, 4, 260, 256> rows{streams, code, values, gain}; \
    rows.grouped<count, biased>(scales, q, stride, 1.e-6f); \
}
GROUPED_NORM(normx_group2, 2, false)
GROUPED_NORM(normx_group4, 4, false)
GROUPED_NORM(normx_bias, 1, true)
GROUPED_NORM(normx_bias2, 2, true)
#undef GROUPED_NORM

#pragma clang fp contract(off)
#include "kernels/shared/norm/weighted.hpp"

// Existing norm_rows ABI. Select only the weighted, 3 x 3072 input path.
#define WEIGHTED(name, vector, streaming) \
KERNEL __launch_bounds__(256) void name(const float *x, const float *gain, const float *, float *out, \
        U k, U stride, U, U eps, U, U, const float *weights) { \
    shared_norm::weighted<3072, vector, streaming>(x, gain, out, weights, stride, __uint_as_float(eps)); \
}
WEIGHTED(normx_mix, false, false)
WEIGHTED(normx_mix_nt, false, true)
WEIGHTED(normx_mix_vec, true, false)
#undef WEIGHTED

// Separate experiment for consecutive weighted reads with distinct
// non-null gains, weights and outputs. The original norm_rows uses one.
#define PAIRED(name, streaming) \
KERNEL __launch_bounds__(256) void name(const float *x, const float *g0, const float *g1, \
        const float *w0, const float *w1, float *y0, float *y1, U k, U stride, U eps) { \
    shared_norm::paired<3072, streaming>(x, g0, g1, w0, w1, y0, y1, stride, __uint_as_float(eps)); \
}
PAIRED(normx_mix_dual, false)
PAIRED(normx_mix_dual_nt, true)
#undef PAIRED
