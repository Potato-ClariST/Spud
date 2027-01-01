#pragma once
#include "iqs.hpp"
#include <utility>

// Narrow raw IQ2_S x Q8_1. No model, prompt, or layer identity is needed.
// Keep signed division and the original lane-wise scaled FMA sequence from
// llama.cpp 65c9b158 vecdotq.cuh, Copyright (c) 2023-2026 The ggml authors,
// MIT. See THIRD_PARTY.md.
namespace spud::decode::iqs::narrow {

using Direct = Tables<true, false>;

// Precompute the 256 byte permutations in read-only storage where one wave
// would otherwise have to initialize a complete LDS table by itself.
constexpr U fixed_select(U bits) {
    return 0x03020100u | (((bits & 15u) * 0x00810204u) & 0x04040404u);
}
template<size_t... I>
constexpr Direct build(std::index_sequence<I...>) {
    return {{}, {uint2{fixed_select(U(I)), fixed_select(U(I) >> 4)}...}};
}
static __device__ __constant__ const Direct constant_table = build(std::make_index_sequence<256>{});

struct Term {
    float scale;
    int sum;

    __device__ __forceinline__ float add(float previous) const {
        return __fmaf_rn(scale, float(sum), previous);
    }
};

// Splitting K cannot combine independently rounded FP32 partial sums. Send
// each exact integer dot and its original FP32 scale to the first wave.
template<bool Computed>
__device__ __forceinline__ Term term(const Byte* w, U group, const Input& x) {
    const Byte* b = w + size_t(group >> 3) * Codebook<true>::bytes;
    const U lane = group & 7;
    const U codes = read<U>(b + 2 + 4*lane);
    const U signs = read<U>(b + 34 + 4*lane);
    const U high = b[66 + lane], scales = b[74 + lane];
    int sums[2] = {};
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        const uint2 m = constant_table.decode(codes >> (8*j), high >> (2*j));
        const U s = (signs >> (8*j)) & 255;
        const uint2 p = Computed ? make_uint2(selectors(s), selectors(s >> 4))
                                 : constant_table.select[s];
        int& sum = sums[j / 2];
        sum = ggml_cuda_dp4a(signed_bytes(m.x, p.x), int(x.codes[2*j]), sum);
        sum = ggml_cuda_dp4a(signed_bytes(m.y, p.y), int(x.codes[2*j+1]), sum);
    }
    const int a = int(scales & 15), c = int(scales >> 4);
    const int dot = (a*sums[0] + c*sums[1] + (sums[0]+sums[1])/2)/4;
    return {float(read<_Float16>(b)) * x.scale, dot};
}

template<U K, U Waves, bool Computed>
__device__ __forceinline__ void project(
        const Byte* w, const block_q8_1* x, float* out, U rows) {
    static_assert(K >= 1024 && K % 256 == 0);
    constexpr U groups = K/32;
    constexpr U passes = (groups+31)/32;
    static_assert(Waves > 0 && Waves <= passes);
    const U row = blockIdx.x, thread = threadIdx.x;
    if (row >= rows) return;
    w += size_t(row) * (K/256) * Codebook<true>::bytes;
    float a = 0.f;
    if constexpr (Waves == 1) {
#pragma unroll 2
        for (U g = thread; g < groups; g += 32) {
            const Input v = read_input(x, g);
            if constexpr (Computed) a = term<true>(w, g, v).add(a);
            else a = accumulate(constant_table, w, g, v, a);
        }
    } else {
        __shared__ Term tail[groups-32];
        Term first{};
#pragma unroll
        for (U i=0; i < (passes + Waves - 1)/Waves; ++i) {
            const U g = thread + i*Waves*32;
            if (g < groups) {
                const Term t = term<Computed>(w, g, read_input(x,g));
                if (g < 32) first = t;
                else tail[g-32] = t;
            }
        }
        __syncthreads();
        if (thread >= 32) return;
        a = first.add(a);
#pragma unroll
        for (U round=1; round<passes; ++round) {
            const U g = thread + round*32;
            if (g < groups) a = tail[g-32].add(a);
        }
    }
    a = wave_sum(a);
    if (!thread) out[row] = a;
}

} // namespace spud::decode::iqs::narrow

// Preserve the seven MMVQ arguments; one workgroup owns one output row.
#define SPUD_IQS_NARROW(label, waves, computed) \
KERNEL void __launch_bounds__(32*waves) sp_iq2s_##label( \
    const unsigned char* w, const block_q8_1* x, float* out, \
    U k, U rows, unsigned long long ids, U broadcast) { \
    if (k != 6656 || blockDim.x != 32*waves || gridDim.y != 1 || ids || broadcast) return; \
    spud::decode::iqs::narrow::project<6656, waves, computed>(w, x, out, rows); \
}
#ifdef SPUD_DECODE_IQS_NARROW_PROBES
SPUD_IQS_NARROW(wave, 1, false)
SPUD_IQS_NARROW(calc, 1, true)
SPUD_IQS_NARROW(split2, 2, true)
SPUD_IQS_NARROW(split4, 4, true)
#endif
SPUD_IQS_NARROW(split7, 7, true)
#ifdef SPUD_DECODE_IQS_NARROW_PROBES
SPUD_IQS_NARROW(read4, 4, false)
#endif
#undef SPUD_IQS_NARROW
