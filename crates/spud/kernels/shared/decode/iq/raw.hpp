#pragma once
#include "common.hpp"

// The GGUF block is 98 bytes. Copy the fields without assuming a 4- or
// 8-byte alignment, including for the final block of the last row.
namespace spud::decode::iq3 {
__device__ __forceinline__ Group raw_group(const unsigned char* w, U g) {
    const auto* block = w + size_t(g >> 3) * quant_bytes;
    Group result;
    __builtin_memcpy(&result.scale, block, 2);
    __builtin_memcpy(&result.ids, block + 2 + 8 * (g & 7), 8);
    __builtin_memcpy(&result.bits, block + 66 + 4 * (g & 7), 4);
    return result;
}

}

#define SPUD_RAW(label, threads, unroll, pipe) \
KERNEL void __launch_bounds__(threads) sp_iq3_decode_##label( \
    const unsigned char* w, const unsigned char* up, const block_q8_1* x, \
    float* out, U k, U size) { \
    using namespace spud::decode::iq3; \
    if (blockDim.x != threads || size != quant_bytes || !k || k % 256) return; \
    __shared__ Tables table; \
    table.init<threads>(); \
    __syncthreads(); \
    if (up) project<true, pipe, unroll, raw_group>(table, w, up, x, out, k / 32); \
    else project<false, pipe, unroll, raw_group>(table, w, up, x, out, k / 32); \
}
#ifdef SPUD_DECODE_IQ_PROBES
SPUD_RAW(raw4, 128, 2, false)
SPUD_RAW(raw8, 256, 2, false)
SPUD_RAW(raw1, 128, 1, false)
SPUD_RAW(pipe, 128, 1, true)
#endif
#undef SPUD_RAW

// Reuse activation codes across two projections. A single projection
// benefits more from occupancy than from the extra unrolled loads.
KERNEL void __launch_bounds__(128) sp_iq3_decode_native(
    const unsigned char* w, const unsigned char* up, const block_q8_1* x,
    float* out, U k, U size) {
    using namespace spud::decode::iq3;
    if (blockDim.x != 128 || size != quant_bytes || !k || k % 256) return;
    __shared__ Tables table;
    table.init<128>();
    __syncthreads();
    if (up) project<true, false, 2, raw_group>(table, w, up, x, out, k / 32);
    else project<false, false, 1, raw_group>(table, w, up, x, out, k / 32);
}
