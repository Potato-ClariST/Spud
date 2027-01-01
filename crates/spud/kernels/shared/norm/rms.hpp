#pragma once
#include "../../../wave.hpp"

namespace spud::rms {

// Keep subtraction and mixing in the reader's precision, then accumulate
// the rounded input in the original lane-stride order.
template<U Step = 0, class Read>
__device__ __forceinline__ double squares(U width, Read read) {
    const U step = Step ? Step : blockDim.x;
    double sum = 0.;
    for (U j = threadIdx.x; j < width; j += step) {
        const double v = read(j);
        sum = fma(v, v, sum);
    }
    return sum;
}

__device__ __forceinline__ double wave(double sum) {
    for (U d = 16; d; d /= 2) sum += __shfl_xor(sum, d, 32);
    return sum;
}

// Each invocation owns its scratch. A LayerNorm mean and variance have
// disjoint partials and need only one barrier apiece.
template<size_t Waves>
__device__ __forceinline__ double block_sum(double sum, double (&partial)[Waves]) {
    static_assert(Waves == 8 || Waves == 2);
    const U lane = threadIdx.x % 32;
    sum = wave(sum);
    if (!lane) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    // The fixed 64-thread GDP head uses one addition in this exact order.
    if constexpr (Waves == 2) return partial[0] + partial[1];
    return wave(lane < blockDim.x / 32 ? partial[lane] : 0.);
}

__device__ __forceinline__ float rounded_scale(double sum, U width, float eps) {
    // gfx1201 v_sqrt_f32 can differ by one ulp at half-step boundaries.
    // Round the root explicitly before taking the FP32 reciprocal.
    const float variance = __fdiv_rn(float(sum), float(width)) + eps;
    return __fdiv_rn(1.f, float(sqrt(double(variance))));
}

__device__ __forceinline__ float rms_scale(double partial, U width, float eps) {
    __shared__ double sums[8];
    return rounded_scale(block_sum(partial, sums), width, eps);
}

// A rotary lane owns two channels of the same head.
__device__ __forceinline__ float pair_scale(float a, float b, U width, float eps) {
#pragma clang fp contract(off)
    return rms_scale(double(a) * a + double(b) * b, width, eps);
}

// Qwen4 keeps the FP32 wave reduction, root and the gain-first product.
__device__ __forceinline__ float fp32_scale(float partial, U width, float eps) {
    return 1.f / sqrtf(total(partial) / width + eps);
}

__device__ __forceinline__ float gain_first(float x, float inv, float gain) {
    return x * (inv * gain);
}

__device__ __forceinline__ float value_first(float x, float inv, float gain) {
#pragma clang fp contract(off)
    return (x * inv) * gain;
}

} // namespace spud::rms
