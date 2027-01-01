#pragma once
#include "prompt.hpp"
#include "dense_math.hpp"

namespace shared_norm {
__device__ __forceinline__ float mix3(float a, float b, float c, const float *w) {
#pragma clang fp contract(off)
    // Keep this expression local to the pragma. Inlined HIP arithmetic
    // wrappers compiled with a different contract mode can re-form FMAs.
    return w[0] * a + w[1] * b + w[2] * c;
}

template<bool Streaming>
__device__ __forceinline__ void triple(const float *p, U stride, float (&v)[3]) {
#pragma unroll
    for (U s = 0; s < 3; ++s) {
        const float *q = p + s * stride;
        v[s] = Streaming ? __builtin_nontemporal_load(q) : *q;
    }
}

// Weighted norm_rows has three independent streams and no in-place
// injection. Keep the two additions and the multiplications separate,
// then accumulate the already-rounded values in FP64 as in ops/rows.hip.
template<U Width, bool Vector, bool Streaming>
__device__ __forceinline__ void weighted(const float *x, const float *gain, float *out,
        const float *weights, U stride, float epsilon) {
    using Shape = Layout<Width, 3>;
    constexpr U count = Shape::stripes;
    static_assert(!Vector || count % 4 == 0);
    __shared__ __align__(16) float saved[Vector ? Width : 1];
    const U row = blockIdx.x, t = threadIdx.x;
    x += Shape::at(row, 0, stride);
    out += size_t(row) * stride;
    float mix[count], g[count];
    if constexpr (Vector) {
        // Read a whole strip once. Transpose only the RMS operand in LDS.
#pragma unroll
        for (U i = 0; i < count; i += 4) {
            const U col = 4 * t + i * 256;
            float a[3][4];
#pragma unroll
            for (U s = 0; s < 3; ++s) __builtin_memcpy(a[s], x + s * stride + col, sizeof(a[s]));
#pragma unroll
            for (U e = 0; e < 4; ++e) {
                mix[i + e] = mix3(a[0][e], a[1][e], a[2][e], weights);
                g[i + e] = gain ? gain[col + e] : 1.f;
            }
            __builtin_memcpy(saved + col, mix + i, 4 * sizeof(float));
        }
        lds_ready();
    } else {
#pragma unroll
        for (U i = 0; i < count; ++i) {
            const U col = t + i * 256;
            float v[3];
            triple<Streaming>(x + col, stride, v);
            mix[i] = mix3(v[0], v[1], v[2], weights);
            g[i] = gain ? gain[col] : 1.f;
        }
    }
    const double sum = Shape::template squares<double>([&](U i) {
        return Vector ? saved[t + i * 256] : mix[i];
    });
    const float inv = dense::rms_scale(sum, Width, epsilon);
#pragma unroll
    for (U i = 0; i < count; ++i) {
        const U col = Vector ? 4 * t + i / 4 * 1024 + i % 4 : t + i * 256;
        out[col] = (mix[i] * inv) * g[i];
    }
}

// Two independent weighted reads of the same three streams. Both reads
// must precede any stream update. Keep one LDS slot per wave and output
// so the two reductions cannot overwrite each other.
template<U Width, bool Streaming>
__device__ __forceinline__ void paired(const float *x, const float *g0, const float *g1,
        const float *w0, const float *w1, float *y0, float *y1, U stride, float epsilon) {
    using Shape = Layout<Width, 3>;
    constexpr U count = Shape::stripes;
    __shared__ double totals[2][8];
    const U t = threadIdx.x, lane = t % 32;
    const size_t at = size_t(blockIdx.x) * stride;
    x += Shape::at(blockIdx.x, 0, stride);
    float mixed[2][count];
#pragma unroll
    for (U i = 0; i < count; ++i) {
        float v[3];
        triple<Streaming>(x + t + i * 256, stride, v);
        mixed[0][i] = mix3(v[0], v[1], v[2], w0);
        mixed[1][i] = mix3(v[0], v[1], v[2], w1);
    }
#pragma unroll
    for (U j = 0; j < 2; ++j) {
        double v = Shape::template squares<double>([&](U i) { return mixed[j][i]; });
#pragma unroll
        for (U mask = 16; mask; mask /= 2) v += __shfl_xor(v, mask, 32);
        if (!lane) totals[j][t / 32] = v;
    }
    lds_ready();
#pragma unroll
    for (U j = 0; j < 2; ++j) {
        double v = totals[j][lane % 8];
#pragma unroll
        for (U mask = 4; mask; mask /= 2) v += __shfl_xor(v, mask, 32);
        // Keep dense::rms_scale's FP32 variance and rounded FP64 root.
        const float var = __fdiv_rn(float(v), float(Width)) + epsilon;
        const float inv = __fdiv_rn(1.f, float(sqrt(double(var))));
        const float *gain = j ? g1 : g0;
        float *out = (j ? y1 : y0) + at;
#pragma unroll
        for (U i = 0; i < count; ++i) {
            const U col = t + i * 256;
            out[col] = (mixed[j][i] * inv) * gain[col];
        }
    }
}
} // namespace shared_norm
