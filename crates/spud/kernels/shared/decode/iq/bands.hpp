#pragma once
#include "stream.hpp"

namespace spud::decode::iq3::stream {
// A band spans four consecutive GGUF blocks. Keep all lanes live in
// the main loop, including when the final band covers only 8/16/24 lanes.
template<bool Pair, Signs Mode>
struct Band {
    const Byte *gate, *up;
    const block_q8_1 *x;
    float a = 0, b = 0;

    __device__ __forceinline__ void step(const Lookup<Mode>& table, U band, U lane) {
        const size_t offset = size_t(band) * (4 * quant_bytes);
        const Group g = read<false>(gate + offset, lane % 8);
        Group u;
        if constexpr (Pair) u = read<false>(up + offset, lane % 8);
        const Input v = read_input(x, band * 32 + lane);
        a = apply(table, g, v, a);
        if constexpr (Pair) b = apply(table, u, v, b);
    }
};

template<bool Pair, Signs Mode, U Threads, U Unroll>
__device__ __forceinline__ void bands(const Byte *w, const Byte *up, const block_q8_1 *x,
                                      float *out, U k, U bytes) {
    if (blockDim.x != Threads || bytes != quant_bytes || !k || k % 256 || bool(up) != Pair) return;
    __shared__ Lookup<Mode> table;
    table.template init<Threads>();
    __syncthreads();
    const U row = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    const U lane = threadIdx.x % 32;
    const U full = k / 1024;
    // Compute the final partial block address only for participating lanes.
    const size_t base = size_t(row) * (k / 256) * quant_bytes;
    const U block = lane / 8 * quant_bytes;
    Band<Pair,Mode> s{w + base, Pair ? up + base : nullptr, x};
    if (full || lane < k / 32) {
        s.gate += block;
        if constexpr (Pair) s.up += block;
#pragma unroll Unroll
        for (U i = 0; i < full; ++i) s.step(table, i, lane);
        if (lane < (k % 1024) / 32) s.step(table, full, lane);
    }
    const float a = wave_sum(s.a);
    if constexpr (Pair) {
        const float b = wave_sum(s.b);
        if (!lane) out[row] = (a * dense::sigmoid(a)) * b;
    } else if (!lane) out[row] = a;
}
} // namespace spud::decode::iq3::stream

#define SPUD_BAND_ONE(mode,suffix,pair,signs,threads,unroll) \
KERNEL void __launch_bounds__(threads) sp_iq3_decode_##mode##_##suffix( \
        const unsigned char *w, const unsigned char *up, const block_q8_1 *x, float *out, U k, U bytes) { \
    using namespace spud::decode::iq3::stream; \
    bands<pair, Signs::signs, threads, unroll>(w,up,x,out,k,bytes); \
}
#define SPUD_BAND(mode,signs,threads,unroll) \
    SPUD_BAND_ONE(mode,pair,true,signs,threads,unroll) \
    SPUD_BAND_ONE(mode,single,false,signs,threads,unroll)
SPUD_BAND(band, Spread, 128, 1)
SPUD_BAND(band2, Spread, 128, 2)
SPUD_BAND(lut2, Full, 128, 2)
SPUD_BAND(band8, Spread, 256, 1)
#undef SPUD_BAND
#undef SPUD_BAND_ONE
