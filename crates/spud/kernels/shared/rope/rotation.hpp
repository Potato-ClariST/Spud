#pragma once

// Include under the rotation unit's original FP contraction setting. Angle
// generation and any frequency tables stay with their respective callers.
namespace spud::rope {
struct Pair {
    U a, b;
};

__device__ __forceinline__ Pair adjacent(U i) { return {2 * i, 2 * i + 1}; }
__device__ __forceinline__ Pair halves(U i, U half_width) { return {i, i + half_width}; }

// Ordinary NeoX splits only the rotary prefix. Other lanes still own
// disjoint adjacent pairs so a fused RMSNorm covers the entire head.
__device__ __forceinline__ Pair indices(U i, U half_width) {
    return i < half_width ? halves(i, half_width) : adjacent(i);
}

__device__ __forceinline__ float2 rotate(float u, float v, float c, float s) {
    return make_float2(u * c - v * s, u * s + v * c);
}

__device__ __forceinline__ void store(float *x, Pair at, float2 value) {
    x[at.a] = value.x;
    x[at.b] = value.y;
}

__device__ __forceinline__ void in_place(float *x, Pair at, float c, float s) {
    store(x, at, rotate(x[at.a], x[at.b], c, s));
}
} // namespace spud::rope
