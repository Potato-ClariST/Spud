#pragma once
#include "softmax.hpp"

// All split layouts store a base-two reference and an unnormalised mass.
// Keep the two FP32 FMA chains in split order, even for the single split
// consumed by the fused prompt packer. Empty or invalid mass produces NaN.
namespace radiance::split_merge {
struct alignas(float2) Term {
    float weight, count;

    __device__ __forceinline__ float mass(float previous = 0.f) const {
        return fmaf(weight, count, previous);
    }
    __device__ __forceinline__ float value(float x, float previous = 0.f) const {
        return fmaf(weight, x, previous);
    }
    __device__ __forceinline__ void accumulate(float x, float &m, float &y) const {
        m = mass(m);
        y = value(x, y);
    }
};
static_assert(sizeof(Term) == sizeof(float2) && alignof(Term) == alignof(float2));

__device__ __forceinline__ Term term(float ref, float count, float peak) {
    return {exp2f(ref - peak), count};
}

__device__ __forceinline__ float normalize(float sum, float mass) {
    return mass > 0.f ? sum / mass : NAN;
}

// Keep the divide separate from Qwen4's multiply by a rounded sigmoid.
__device__ __forceinline__ float divide_gate(float y, float gate) {
    return y / (1.f + expf(-gate));
}

// Generic FP32 output. Both header-first and values-first partials are
// addressed by offsets, not by the model which produced them.
__device__ __forceinline__ float reduce(const float *p, unsigned i, unsigned splits,
                                       unsigned stride, unsigned values, unsigned head) {
    float peak = LOWEST;
    for (unsigned j = 0; j < splits; ++j) peak = fmaxf(peak, p[size_t(j) * stride + head]);
    float mass = 0.f, sum = 0.f;
    for (unsigned j = 0; j < splits; ++j, p += stride) {
        const Term t = term(p[head], p[head + 1], peak);
        t.accumulate(p[values + i], mass, sum);
    }
    return normalize(sum, mass);
}

// Four Wave32 groups share up to 128 headers. Callers pad only the
// reduction inputs. Neither the full nor the tail loop sums extra terms.
__device__ __forceinline__ void stage128(float ref, float count, float (&peaks)[4],
                                         Term (&terms)[128]) {
    const unsigned i = threadIdx.x;
    float peak = fmaxf(LOWEST, ref);
#pragma unroll
    for (unsigned k = 16; k; k >>= 1) peak = fmaxf(peak, __shfl_xor(peak, k, 32));
    if (!(i & 31)) peaks[i / 32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    terms[i] = term(ref, count, peak);
    __syncthreads();
}

// Native header-first partials. Both FP32 output and wave packing use
// this same linear FMA chain, with the gate applied before rounding.
template<int Unroll>
__device__ __forceinline__ float head128(const float* p, const float* gate, size_t h) {
    constexpr unsigned D = 128, S = 128;
    const unsigned i = threadIdx.x;
    const float ref=p[i*(D+2)], count=p[i*(D+2)+1];
    __shared__ float peaks[4];
    __shared__ Term terms[S];
    stage128(ref,count,peaks,terms);
    float mass=0.f, sum=0.f;
#pragma unroll Unroll
    for (unsigned j=0; j<S; ++j) {
        const auto pair=terms[j];
        pair.accumulate(p[j*(D+2)+2+i],mass,sum);
    }
    float y=normalize(sum,mass);
    if (gate) y=divide_gate(y,gate[h*D+i]);
    return y;
}
}
