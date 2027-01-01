#pragma once
#define KERNEL extern "C" __global__
using U = unsigned;
// Radiance a0958bd6, libr4d/r4d_common.h r4d_wave_sum (Apache-2.0).
// Copyright 2026 Deadcode and the radiance contributors. Keep the exact
// XOR butterfly, exchanging registers without the LDS crossbar on gfx1201.
template<int N>
__device__ __forceinline__ U wave_partner(U v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    if constexpr (N == 16)
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, true, false);
    else
        return __builtin_amdgcn_update_dpp(0, v, 0x160 | N, 15, 15, true);
#else
    return __shfl_xor(v, N, 32);
#endif
}
__device__ __forceinline__ float half_wave_sum(float x) {
    x += __uint_as_float(wave_partner<8>(__float_as_uint(x)));
    x += __uint_as_float(wave_partner<4>(__float_as_uint(x)));
    x += __uint_as_float(wave_partner<2>(__float_as_uint(x)));
    x += __uint_as_float(wave_partner<1>(__float_as_uint(x)));
    return x;
}
__device__ __forceinline__ float wave_sum(float x) {
    x += __uint_as_float(wave_partner<16>(__float_as_uint(x)));
    return half_wave_sum(x);
}
// All threads participate. One result per block, up to 256 threads.
__device__ float total(float x) {
    __shared__ float sums[8];
    U t = threadIdx.x;
    x = wave_sum(x);
    if (!(t % 32)) sums[t/32] = x;
    __syncthreads();
    float y = wave_sum(t%32 < blockDim.x/32 ? sums[t%32] : 0.f);
    __syncthreads();
    return y;
}

// Exclusive scan over eight wave32 totals. The second barrier allows
// consecutive calls with the same scratch.
__device__ inline U prefix256(U value, U *totals) {
    U lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    U x = value;
    for (U d = 1; d < 32; d *= 2) {
        U v = __shfl_up(x, d, 32);
        if (lane >= d) x += v;
    }
    if (lane == 31) totals[wave] = x;
    __syncthreads();
    for (U w = 0; w < wave; ++w) x += totals[w];
    __syncthreads();
    return x - value;
}

#if defined(__HIP_DEVICE_COMPILE__)
// Doubled E2M1 magnitudes from ggml-common.h kvalues_fp4 (65c9b158).
// Expand four independent byte selectors with gfx12 V_PERM.
__device__ inline U fp4_bytes(U n) {
    U sel = n & 0x07070707;
    U neg = ((n >> 3) & 0x01010101) * 255;
    U pos = __builtin_amdgcn_perm(0x0c080604, 0x03020100, sel);
    U inv = __builtin_amdgcn_perm(0xf4f8fafc, 0xfdfeff00, sel);
    return (pos & ~neg) | (inv & neg);
}
#endif
