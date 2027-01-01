#pragma once
// WMMA attention for every model: one wave per KV head, split and group of
// sixteen queries. K and V advance in runs of sixteen positions.
// Adapted from Radiance a0958bd6, libr4d/r4d_attn_decode_h256_gqa6.hip
// and r4d_attn_paged_h256_gqa8_bs4.hip.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
#include "wave.hpp"
#include "kernels/shared/attention/softmax.hpp"
namespace radiance {
__device__ __forceinline__ F wmma(H a, H b, F c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }

// Radiance a0958bd6 fetchV4 (I8) reads eight signed codes at once.
// Each 34-byte Spud group is only half-aligned. Copy the octet without
// assuming uint2 alignment and retain the original FP32 scale product.
using Codes = signed char __attribute__((ext_vector_type(8)));
__device__ __forceinline__ H octet(const unsigned char *group, U lane) {
    Codes codes;
    __builtin_memcpy(&codes, group + 2 + lane, sizeof(codes));
    float scale = __half2float(*reinterpret_cast<const __half *>(group));
    return __builtin_convertvector(__builtin_convertvector(codes, F) * scale, H);
}
}
