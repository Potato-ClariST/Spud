// The Q8 key and value rows of every model, and the end of an attention pass.
#include "../kernels/shared/attention/merge.hpp"

// Groups of 32 codes behind an FP16 scale: all keys of a token, then all of its
// values. Both inputs hold `width` values per token. An invalid group gets an
// infinite scale and zero codes. It decodes to NaN, so the step fails.
KERNEL void store_kv(const float *k, const float *v, Byte *rows, U width, U fp32_codes) {
    const U i = blockIdx.x * 256 + threadIdx.x;
    if (i >= width * 2) return;
    const float a = (i < width ? k : v)[size_t(blockIdx.y) * width + i % width];
    float peak = isfinite(a) ? fabsf(a) : INFINITY;
    for (U j = 16; j; j /= 2) peak = fmaxf(peak, __shfl_xor(peak, j, 32));
    const float d = __fdiv_rn(peak, 127.f);
    const __half scale = __float2half(d);
    const float s = __half2float(scale);
    Byte *group = rows + (size_t(blockIdx.y) * width * 2 + i) / 32 * 34;
    if (!(i % 32)) *reinterpret_cast<__half *>(group) = scale;
    // The normal path uses the stored scale. The test-only stock control
    // rounds codes against the pre-conversion scale, as in cpy-utils.cuh.
    const int q = fp32_codes ? (d > 0 ? int(roundf(a * (1.f / d))) : 0)
                             : (s > 0 ? __float2int_rn(__fdiv_rn(a, s)) : 0);
    reinterpret_cast<signed char *>(group + 2)[i % 32] = max(-127, min(127, q));
}

// The splits of each query head against their common maximum, then the gate. A
// partial row has `d` sums from `values` on, and its maximum and mass at `head`.
// Qwen4 multiplies by the sigmoid of the gate. The other models divide by its
// inverse, which rounds differently.
KERNEL void merge_splits(const float *partials, const float *gate, float *out, U splits, U d, U stride,
                         U values, U head, U gate_stride, U product) {
    const size_t h = blockIdx.x;
    const U i = threadIdx.x;
    partials += h * splits * stride;
    float y = radiance::split_merge::reduce(partials, i, splits, stride, values, head);
    if (gate) {
        const float a = gate[h * gate_stride + i];
        y = product ? y * sig(a) : radiance::split_merge::divide_gate(y, a);
    }
    out[h * d + i] = y;
}
