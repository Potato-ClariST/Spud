#pragma once
#include "../iq/common.hpp"

// IQ2_S and IQ3_S share eight explicit sign bytes per 64 elements. The
// GGUF layout, high-bit gather and integer scale arithmetic differ.
// Derived from llama.cpp 65c9b158 ggml-cuda/vecdotq.cuh, Copyright (c)
// 2023-2026 The ggml authors, MIT. See THIRD_PARTY.md.
namespace spud::decode::iqs {

using iq3::Input;
using iq3::read_input;
using iq3::selectors;
using Byte = unsigned char;
static_assert(sizeof(block_iq2_s) == 82 && sizeof(block_iq3_s) == 110);

template<class T>
__device__ __forceinline__ T read(const Byte* p) {
    T value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

template<bool Two> struct Codebook;

template<> struct Codebook<true> {
    using Entry = uint2;
    static constexpr U count = 1024, bytes = sizeof(block_iq2_s);

    __device__ static __forceinline__ Entry get(U n) {
        return __builtin_bit_cast(Entry, iq2s_grid[n]);
    }
};

template<> struct Codebook<false> {
    using Entry = U;
    static constexpr U count = 512, bytes = sizeof(block_iq3_s);

    __device__ static __forceinline__ Entry get(U n) {
        return iq3s_grid[n];
    }
};

template<bool Two, bool Local>
struct Tables {
    using Grid = Codebook<Two>;
    typename Grid::Entry magnitude[Local ? Grid::count : 1];
    uint2 select[256];

    template<U Threads>
    __device__ __forceinline__ void init() {
        static_assert(Threads == 128 || Threads == 256);
        if constexpr (Local) {
#pragma unroll
            for (U i = threadIdx.x; i < Grid::count; i += Threads)
                magnitude[i] = Grid::get(i);
        }
#pragma unroll
        for (U i = threadIdx.x; i < 256; i += Threads)
            select[i] = make_uint2(selectors(i), selectors(i >> 4));
    }

    __device__ __forceinline__ typename Grid::Entry lookup(U i) const {
        if constexpr (Local) return magnitude[i];
        else return Grid::get(i);
    }

    __device__ __forceinline__ uint2 decode(U indices, U high) const {
        if constexpr (Two) {
            return lookup((indices & 255u) | ((high & 3u) << 8));
        } else {
            return make_uint2(lookup((indices & 255u) | ((high & 1u) << 8)),
                              lookup(((indices >> 8) & 255u) | ((high & 2u) << 7)));
        }
    }
};

__device__ __forceinline__ int signed_bytes(U m, U selector) {
    // Neither codebook contains zero. All four 256-m fit independently.
    return int(__builtin_amdgcn_perm(0x01010100u - m, m, selector));
}

template<bool Two, bool Local>
__device__ __forceinline__ float accumulate(
        const Tables<Two, Local>& table, const Byte* w, U group,
        const Input& x, float previous) {
    // The stride is even, not necessarily a multiple of four. No load may
    // consume bytes from the next row or from beyond the last superblock.
    const Byte* b = w + size_t(group >> 3) * Codebook<Two>::bytes;
    const U lane = group & 7;
    const float d = float(read<_Float16>(b));
    const U high = b[66 + lane];
    const U signs = read<U>(b + (Two ? 34 : 74) + 4 * lane);
    const U scales = Two ? b[74 + lane] : b[106 + lane / 2];
    uint2 ids;
    if constexpr (Two) ids = make_uint2(read<U>(b + 2 + 4 * lane), 0);
    else ids = read<uint2>(b + 2 + 8 * lane);

    int sum[2] = {};
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        const U word = Two || j < 2 ? ids.x : ids.y;
        const U indices = word >> (Two ? j * 8 : (j % 2) * 16);
        const uint2 mag = table.decode(indices, high >> (2 * j));
        const uint2 mask = table.select[(signs >> (8 * j)) & 255];
        const int lo = signed_bytes(mag.x, mask.x), hi = signed_bytes(mag.y, mask.y);
        int& s = sum[j / 2];
        s = ggml_cuda_dp4a(lo, int(x.codes[2*j]), s);
        s = ggml_cuda_dp4a(hi, int(x.codes[2*j+1]), s);
    }
    int dot;
    if constexpr (Two) {
        const int a = int(scales & 15u), b = int(scales >> 4);
        // Preserve both signed truncations, including negative odd sums.
        dot = (sum[0]*a + sum[1]*b + (sum[0]+sum[1])/2)/4;
    } else {
        const int scale = int(scales >> (4 * (lane & 1))) & 15;
        dot = (sum[0]+sum[1]) * (1+2*scale);
    }
    return __fmaf_rn(d * x.scale, float(dot), previous);
}

template<bool Two, U Threads, U Unroll, bool Local>
__device__ __forceinline__ void run(
        const Byte* w, const block_q8_1* x, float* out,
        U k, U rows, unsigned long long ids, U broadcast, U bx = blockIdx.x) {
    // Only non-routed single-token calls with ordinary Q8_1 operands.
    if (!k || k % 256 || blockDim.x != Threads || gridDim.y != 1 || ids || broadcast) return;
    __shared__ Tables<Two, Local> table;
    table.template init<Threads>();
    __syncthreads();
    const U row = (bx * Threads + threadIdx.x) / 32;
    if (row >= rows) return;
    const U groups = k / 32;
    const Byte* base = w + size_t(row) * (k / 256) * Codebook<Two>::bytes;
    float a = 0.f;
#pragma unroll Unroll
    for (U g = threadIdx.x % 32; g < groups; g += 32)
        a = accumulate(table, base, g, read_input(x, g), a);
    a = wave_sum(a);
    if (!(threadIdx.x % 32)) out[row] = a;
}
} // namespace spud::decode::iqs

#define SPUD_IQS(fmt, two, mode, threads, unroll, local) \
KERNEL void __launch_bounds__(threads) sp_##fmt##_##mode( \
    const unsigned char* w, const block_q8_1* x, float* out, \
    U k, U rows, unsigned long long ids, U broadcast) { \
    spud::decode::iqs::run<two, threads, unroll, local>(w, x, out, k, rows, ids, broadcast); \
}
#ifdef SPUD_DECODE_IQS_PROBES
#define SPUD_IQS_PROBES(fmt, two) \
    SPUD_IQS(fmt, two, lut, 128, 2, true) \
    SPUD_IQS(fmt, two, stream, 128, 1, true) \
    SPUD_IQS(fmt, two, oct, 256, 2, true)
SPUD_IQS_PROBES(iq2s, true)
SPUD_IQS_PROBES(iq3s, false)
#undef SPUD_IQS_PROBES
#endif
SPUD_IQS(iq2s, true, direct, 128, 2, false)
SPUD_IQS(iq3s, false, direct, 128, 2, false)
#undef SPUD_IQS
