#pragma once
// Adapted from Radiance a0958bd6, libr4d/r4d_attn_decode_h256_gqa6.hip
// and r4d_attn_paged_h256_gqa8_bs4.hip.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
namespace radiance {
using H = _Float16 __attribute__((ext_vector_type(8)));
using F = float __attribute__((ext_vector_type(8)));

// The Qwen4 kernels scale Q before the FP16 conversion. Other layouts
// apply the same base change to the masked FP32 scores after the product.
constexpr float log2_e = 1.44269504089f;
__device__ __forceinline__ float masked_log2(float score, bool valid) {
    return valid ? score * log2_e : -INFINITY;
}

// Online softmax. The scores of eight positions become probabilities against
// the reference maximum, which both halves of the wave share. When it moves, the
// running sums follow. Qwen4 moves it only for a score 14 above it, since 2^14
// still fits the FP16 probabilities. The other models take every new maximum.
constexpr float LOWEST = -3.e38f;
template<bool Lazy, int N>
__device__ __forceinline__ H probabilities(F score, float &ref, float &mass, F (&acc)[N]) {
    float peak = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; ++e) peak = fmaxf(peak, score[e]);
    if (!Lazy || __any(peak > ref + 14.f)) {
        const float next = fmaxf(ref, fmaxf(peak, __shfl_xor(peak, 16, 32)));
        const float alpha = exp2f(ref - next);
#pragma unroll
        for (int j = 0; j < N; ++j) acc[j] *= alpha;
        mass *= alpha;
        ref = next;
    }
    H prob;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float v = exp2f(score[e] - ref);
        prob[e] = v;
        mass += v;
    }
    return prob;
}

// The two halves own adjacent eight-position runs of the same query.
// Complete the mass before any padded rows or duplicate heads exit.
__device__ __forceinline__ float complete_mass(float mass) {
    return mass + __shfl_xor(mass, 16, 32);
}
}
