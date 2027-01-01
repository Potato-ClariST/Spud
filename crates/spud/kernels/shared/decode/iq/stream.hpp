#pragma once
#include "raw.hpp"

// IQ3_XXS native GGUF blocks, a single Q8_1 activation, and no persistent
// workspace. Keep the two symbols separate so that a single projection
// doesn't inherit the register budget of a fused gate/up pair.
namespace spud::decode::iq3::stream {
using Byte = unsigned char;
enum class Signs { Full, Compact, Computed, Spread };

template<Signs Mode>
struct Lookup {
    U magnitude[256];
    using Mask = typename std::conditional_t<Mode == Signs::Full, uint2, U>;
    static constexpr bool generated = Mode == Signs::Computed || Mode == Signs::Spread;
    Mask masks[generated ? 1 : 128];

    template<U Threads>
    __device__ __forceinline__ void init() {
        const U i = threadIdx.x;
        magnitude[i] = iq3xxs_grid[i];
        if constexpr (Threads == 128) magnitude[i+128] = iq3xxs_grid[i+128];
        if constexpr (!generated) {
            if (i < 128) {
                const U s = ksigns_iq2xs[i];
                const U a = selectors(s), b = selectors(s >> 4);
                if constexpr (Mode == Signs::Compact) masks[i] = a | (b << 4);
                else masks[i] = make_uint2(a, b);
            }
        }
    }

    __device__ __forceinline__ uint2 signs(U n) const {
        if constexpr (Mode == Signs::Spread) {
            // The seven-bit input makes four disjoint copies at offsets
            // 2, 9, 16, 23. The eighth sign is the parity, in bit 30.
            const U m = n * 0x00810204u | (U(__builtin_popcount(n)) << 30);
            return make_uint2((m & 0x04040404u) | 0x03020100u,
                              ((m >> 4) & 0x04040404u) | 0x03020100u);
        } else if constexpr (Mode == Signs::Computed) {
            const U s = n | ((__builtin_popcount(n) & 1u) << 7);
            return make_uint2(selectors(s), selectors(s >> 4));
        } else if constexpr (Mode == Signs::Compact) {
            const U p = masks[n];
            return make_uint2(p & 0x07070707u, (p >> 4) & 0x07070707u);
        } else {
            return masks[n];
        }
    }

    __device__ __forceinline__ int decode(U index, U mask) const {
        const U m = magnitude[index];
        return int(__builtin_amdgcn_perm(0x01010100u - m, m, mask));
    }
};

template<bool Merge>
__device__ __forceinline__ Group read(const Byte* block, U slot) {
    Group g;
    __builtin_memcpy(&g.bits, block + 66 + slot*4, 4);
    if constexpr (Merge) {
        // Each group of eight lanes shares one scale. The last 16-byte
        // read ends at byte 71 of 98, including on the final row.
        uint4 v;
        __builtin_memcpy(&v, block + slot*8, sizeof(v));
        const U d = __shfl(v.x, 0, 8);
        g.scale = __builtin_bit_cast(_Float16, static_cast<unsigned short>(d));
        g.ids = make_uint2((v.x >> 16) | (v.y << 16), (v.y >> 16) | (v.z << 16));
    } else {
        __builtin_memcpy(&g.scale, block, 2);
        __builtin_memcpy(&g.ids, block + 2 + slot*8, 8);
    }
    return g;
}

template<Signs Mode>
__device__ __forceinline__ float apply(const Lookup<Mode>& table, Group b, const Input& v, float previous) {
    int partial[2] = {};
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        const U indices = (j < 2 ? b.ids.x : b.ids.y) >> (16 * (j % 2));
        const uint2 mask = table.signs((b.bits >> (7*j)) & 127);
        const int lo = table.decode(indices & 255, mask.x);
        const int hi = table.decode((indices >> 8) & 255, mask.y);
        int& s = partial[j / 2];
        s = ggml_cuda_dp4a(lo, int(v.codes[2*j]), s);
        s = ggml_cuda_dp4a(hi, int(v.codes[2*j+1]), s);
    }
    // Truncation towards zero commutes with this nested positive divide:
    // trunc((l*t + trunc(t/2))/2) == trunc(((2*l+1)*t)/4).
    // Even 32 terms of 127*128 times 31 fit in a signed 32-bit word.
    const int t = partial[0] + partial[1];
    const int dot = (t * (2 * int(b.bits >> 28) + 1)) / 4;
    return __fmaf_rn(float(b.scale) * v.scale, float(dot), previous);
}

template<bool Pair, U Threads, Signs Mode, bool Merge, U Unroll, bool Ahead>
__device__ __forceinline__ void run(const Byte* w, const Byte* up, const block_q8_1* x,
                                    float* out, U k, U size) {
    if (blockDim.x != Threads || size != quant_bytes || !k || k % 256 || bool(up) != Pair) return;
    __shared__ Lookup<Mode> table;
    table.template init<Threads>();
    __syncthreads();
    const U lane = threadIdx.x % 32;
    const U row = (blockIdx.x * Threads + threadIdx.x) / 32;
    const U groups = k / 32;
    const size_t start = (size_t(row) * (k / 256) + lane / 8) * quant_bytes;
    float a = 0, b = 0;
    if constexpr (Ahead) {
        if (lane < groups) {
            Group p = read<Merge>(w + start, lane % 8), q;
            if constexpr (Pair) q = read<Merge>(up + start, lane % 8);
            Input v = read_input(x, lane);
#pragma unroll 1
            for (U i = lane + 32; i < groups; i += 32) {
                const size_t off = start + (i / 32) * (quant_bytes * 4);
                Group pn = read<Merge>(w + off, lane % 8), qn;
                if constexpr (Pair) qn = read<Merge>(up + off, lane % 8);
                Input vn = read_input(x, i);
                __builtin_amdgcn_sched_barrier(0);
                a = apply(table, p, v, a);
                if constexpr (Pair) b = apply(table, q, v, b);
                p = pn;
                if constexpr (Pair) q = qn;
                v = vn;
            }
            a = apply(table, p, v, a);
            if constexpr (Pair) b = apply(table, q, v, b);
        }
    } else {
#pragma unroll Unroll
        for (U i = lane; i < groups; i += 32) {
            const size_t off = start + (i / 32) * (quant_bytes * 4);
            Input v = read_input(x, i);
            Group p = read<Merge>(w + off, lane % 8), q;
            if constexpr (Pair) q = read<Merge>(up + off, lane % 8);
            a = apply(table, p, v, a);
            if constexpr (Pair) b = apply(table, q, v, b);
        }
    }
    a = wave_sum(a);
    if constexpr (Pair) b = wave_sum(b);
    if (!lane) out[row] = Pair ? (a * dense::sigmoid(a)) * b : a;
}
} // namespace spud::decode::iq3::stream

#define SPUD_IQ3_STREAM_IMPL(mode, name, paired, threads, masks, merge, unroll, ahead) \
KERNEL void __launch_bounds__(threads) sp_iq3_decode_##mode##_##name( \
    const unsigned char* w, const unsigned char* up, const block_q8_1* x, float* y, U k, U size) { \
    using namespace spud::decode::iq3::stream; \
    run<paired, threads, Signs::masks, merge, unroll, ahead>(w, up, x, y, k, size); \
}
#define SPUD_IQ3_STREAM(mode, threads, masks, merge, pu, su, ahead) \
    SPUD_IQ3_STREAM_IMPL(mode, pair, true, threads, masks, merge, pu, ahead) \
    SPUD_IQ3_STREAM_IMPL(mode, single, false, threads, masks, merge, su, ahead)
// Only the single projection improved over the original native operator
// with rotating resident layers. Retain that operator for gate/up.
SPUD_IQ3_STREAM_IMPL(spread, single, false, 128, Spread, false, 1, false)
#ifdef SPUD_DECODE_IQ_STREAM_PROBES
SPUD_IQ3_STREAM(full, 128, Full, false, 2, 1, false)
SPUD_IQ3_STREAM(lean, 128, Full, false, 1, 1, false)
SPUD_IQ3_STREAM(oct, 256, Full, false, 1, 1, false)
SPUD_IQ3_STREAM(mask, 128, Compact, false, 1, 1, false)
SPUD_IQ3_STREAM(alu, 128, Computed, false, 1, 1, false)
SPUD_IQ3_STREAM(zip, 128, Full, true, 1, 1, false)
SPUD_IQ3_STREAM(ahead, 128, Full, false, 1, 1, true)
SPUD_IQ3_STREAM(mask2, 128, Compact, false, 2, 2, false)
SPUD_IQ3_STREAM(alu2, 128, Computed, false, 2, 2, false)
SPUD_IQ3_STREAM_IMPL(spread, pair, true, 128, Spread, false, 2, false)
SPUD_IQ3_STREAM(wide, 256, Spread, false, 2, 2, false)
SPUD_IQ3_STREAM(triple, 128, Full, false, 3, 3, false)
SPUD_IQ3_STREAM(eight, 256, Full, false, 2, 2, false)
#endif
#undef SPUD_IQ3_STREAM
#undef SPUD_IQ3_STREAM_IMPL
