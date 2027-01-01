#pragma once
#include "norm/stripes.hpp"

// Single-row consumers of an ordinary Q8_1 operand. The original FP32
// residual remains live. No transposition, alternate rounding or dual planes.
namespace spud::decode {
template<U Stripes>
__device__ __forceinline__ void residual_pack(
        const float* x, float* residual, const float* post, const float* pre,
        block_q8_1* out, U post_eps, U pre_eps, U offset) {
#pragma clang fp contract(off)
    using Row = norm::Row<Stripes>;
    Row r, g, skip;
    r.read(x);
    g.read(post);
    skip.read(residual);
    const float bias = __uint_as_float(offset);
    const float inv = r.inverse(post_eps);
#pragma unroll
    for (U j = 0; j < Stripes; ++j) {
        const float v = rms::value_first(r.x[j], inv, g.x[j] + bias) + skip.x[j];
        residual[threadIdx.x + 256 * j] = r.x[j] = v;
    }
    // Every wave must finish reading the first reduction before reusing LDS.
    __syncthreads();
    g.read(pre);
    const float scale = r.inverse(pre_eps);
    norm::stripes::packed<true>(r,g,scale,out,offset);
}
}

KERNEL void __launch_bounds__(256) dec_residual_pack(
        const float* x, float* residual, const float* post, const float* pre,
        block_q8_1* out, U width, U post_eps, U pre_eps, U offset) {
    if (blockDim.x != 256 || gridDim.x != 1) return;
#define RESIDUAL(N) case 256*N: spud::decode::residual_pack<N>(x,residual,post,pre,out,post_eps,pre_eps,offset); break
    switch (width) {
        RESIDUAL(8);
        RESIDUAL(12);
        RESIDUAL(26);
    }
#undef RESIDUAL
}
