// Kernels of prompt16_experts.hpp for the formats of the published Qwen4 packs.
#include "prompt16_experts.hpp"

P16_ROUTED(q4, Tuned<p16::Q4_K>)
P16_ROUTED(q5, Tuned<p16::Q5_K>)
P16_ROUTED(q6, Tuned<p16::Q6_K>)
P16_ROUTED(iq4, Tuned<p16::IQ4_XS>)

// `mix` for FP16 expert rows. One group per token, eight columns per lane.
KERNEL void p16_mix(const float *shared, const _Float16 *routed, const float *gate, const float *weights, float *out) {
    using namespace p16;
    const U token = blockIdx.x, at = threadIdx.x * 8;
    weights += token * 16;
    F8 v = load8(shared + size_t(token) * 2048 + at) * gate[token];
#pragma unroll
    for (U j = 0; j < 8; ++j)
        v += __builtin_convertvector(*reinterpret_cast<const H8 *>(routed + size_t(U(weights[8 + j])) * 2048 + at), F8) * (weights[j] / XS);
    F4 *to = reinterpret_cast<F4 *>(out + size_t(token) * 2048 + at);
    to[0] = v.lo;
    to[1] = v.hi;
}
