#pragma once
// gfx1201 Wave32. Both native GGUF and transposed layouts keep the same lane order.
// Adapted from Spud ops/iq_decode.hip and llama.cpp 65c9b158 vecdotq.cuh,
// Copyright (c) 2023-2026 The ggml authors, MIT. See THIRD_PARTY.md.
namespace spud::decode::iq3 {

constexpr U quant_bytes = 98, tile_bytes = 32 * quant_bytes;
static_assert(sizeof(block_q8_1) == 36 && sizeof(block_iq3_xxs) == quant_bytes);

// Each of four byte selectors initially selects the magnitude. A set sign
// changes the selector to the corresponding byte of the negated word.
__device__ __forceinline__ U selectors(U s) {
    return 0x03020100u | (((s & 15u) * 0x00810204u) & 0x04040404u);
}

struct Tables {
    U magnitude[256];
    uint2 selector[128];

    template<U Threads>
    __device__ __forceinline__ void init() {
        static_assert(Threads == 128 || Threads == 256);
        const U i = threadIdx.x;
        magnitude[i] = iq3xxs_grid[i];
        if constexpr (Threads == 128) magnitude[i+128] = iq3xxs_grid[i+128];
        if (i < 128) {
            const U s = ksigns_iq2xs[i];
            selector[i] = make_uint2(selectors(s), selectors(s >> 4));
        }
    }

    __device__ __forceinline__ int signed_bytes(U index, U mask) const {
        // All four magnitudes are nonzero. The four independent results
        // 256-m therefore fit in bytes, with no cross-byte correction.
        const U m = magnitude[index];
        return int(__builtin_amdgcn_perm(0x01010100u - m, m, mask));
    }
};

struct Group {
    uint2 ids;
    U bits;
    _Float16 scale;
};

struct Input {
    U codes[8];
    float scale;
};

// 32 original superblocks per tile, eight 32-element groups per block.
// Use natural alignment for the index and sign loads; a tile boundary can
// occur inside a wave when K/256 isn't a multiple of four.
__device__ __forceinline__ Group load(const unsigned char* w, U index) {
    const unsigned char* t = w + size_t(index >> 8) * tile_bytes;
    const U slot = index & 255u;
    const auto codes = reinterpret_cast<const uint2*>(t);
    const auto signs = reinterpret_cast<const U*>(t + 2048);
    const auto scales = reinterpret_cast<const _Float16*>(t + 3072);
    return {codes[slot], signs[slot], scales[slot >> 3]};
}

template<class Ptr>
__device__ __forceinline__ Input read_input(Ptr x, U index) {
    Input v;
    __builtin_memcpy(v.codes, x[index].qs, sizeof(v.codes));
    v.scale = __low2float(x[index].ds);
    return v;
}

__device__ __forceinline__ float accumulate(
        const Tables& table, Group block, const Input& x, float previous) {
    int sum = 0;
#pragma unroll
    for (U pair = 0; pair < 4; ++pair) {
        const U indices = (pair < 2 ? block.ids.x : block.ids.y) >> (16 * (pair % 2));
        const uint2 signs = table.selector[(block.bits >> (7 * pair)) & 127];
        const int lo = table.signed_bytes(indices & 255u, signs.x);
        const int hi = table.signed_bytes((indices >> 8) & 255u, signs.y);
        sum = ggml_cuda_dp4a(lo, int(x.codes[2 * pair]), sum);
        sum = ggml_cuda_dp4a(hi, int(x.codes[2 * pair + 1]), sum);
    }
    // Match GGML's signed divisions, including negative odd intermediates.
    const int ls = int(block.bits >> 28);
    sum = (ls * sum + sum / 2) / 2;
    const float scale = float(block.scale) * x.scale;
    return __fmaf_rn(scale, float(sum), previous);
}

template<bool Pair, bool Ahead, U Unroll=2, auto Read=load>
__device__ __forceinline__ void project(
        const Tables& table, const unsigned char* w, const unsigned char* up,
        const block_q8_1* x, float* out, U groups, U bx = blockIdx.x) {
    const U lane = threadIdx.x % 32, row = (bx * blockDim.x + threadIdx.x) / 32;
    const U start = row * groups;
    float a = 0.f, b = 0.f;
    if constexpr (Ahead) {
        if (lane < groups) {
            U g = lane;
            Group p = Read(w, start + g), q;
            if constexpr (Pair) q = Read(up, start + g);
            Input v = read_input(x, g);
#pragma unroll 1
            for (; g + 32 < groups; g += 32) {
                const Group pn = Read(w, start + g + 32);
                Group qn;
                if constexpr (Pair) qn = Read(up, start + g + 32);
                const Input vn = read_input(x, g + 32);
                __builtin_amdgcn_sched_barrier(0);
                a = accumulate(table, p, v, a);
                if constexpr (Pair) b = accumulate(table, q, v, b);
                p = pn;
                if constexpr (Pair) q = qn;
                v = vn;
            }
            a = accumulate(table, p, v, a);
            if constexpr (Pair) b = accumulate(table, q, v, b);
        }
    } else {
#pragma unroll Unroll
        for (U g = lane; g < groups; g += 32) {
            const Input v = read_input(x, g);
            a = accumulate(table, Read(w, start + g), v, a);
            if constexpr (Pair) b = accumulate(table, Read(up, start + g), v, b);
        }
    }
    a = wave_sum(a);
    if constexpr (Pair) b = wave_sum(b);
    if (!lane) out[row] = Pair ? (a * dense::sigmoid(a)) * b : a;
}

} // namespace spud::decode::iq3
