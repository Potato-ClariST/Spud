#pragma once
// One prepared 32-column group per lane. Dense, verifier and routed grids
// supply row addresses only. No graph, expert geometry or tier assumptions.
// IQ2_XXS arithmetic follows ggml-cuda/vecdotq.cuh, llama.cpp 65c9b158 (MIT).
namespace spud_quant {
template<ggml_type T>
constexpr bool affine = T == GGML_TYPE_Q4_1 || T == GGML_TYPE_Q5_1;

// A complete 32-code affine group. When the producer explicitly packs
// against the stored FP16 scale, use the same scale for both integer sums.
// Multiplying a rounded half sum by a half offset can erase a small
// residual before a following activation.
template<ggml_type T> struct AffineGroup {
    static_assert(affine<T>);
    int words[8];
    float d, m;
    __device__ __forceinline__ AffineGroup(const void *w, U index) {
        constexpr bool five = T == GGML_TYPE_Q5_1;
        const B *p = static_cast<const B *>(w) + size_t(index) * (five ? 24 : 20);
        half2 dm;
        __builtin_memcpy(&dm, p, 4);
        d = __low2float(dm);
        m = __high2float(dm);
        U high = 0;
        if constexpr (five) __builtin_memcpy(&high, p + 4, 4);
#pragma unroll
        for (U j = 0; j < 4; ++j) {
            U codes;
            __builtin_memcpy(&codes, p + (five ? 8 : 4) + 4 * j, 4);
#pragma unroll
            for (U part = 0; part < 2; ++part) {
                const U at = j + part * 4;
                U q = (codes >> (4 * part)) & 0x0f0f0f0fu;
                if constexpr (five)
                    q |= ((((high >> (4 * at)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
                words[at] = q;
            }
        }
    }
    __device__ __forceinline__ float dot(const block_q8_1 &a) const {
        int product = 0, sum = 0;
#pragma unroll
        for (U j = 0; j < 8; ++j) {
            const int x = get_int_b4(a.qs, j);
            product = ggml_cuda_dp4a(words[j], x, product);
            sum = ggml_cuda_dp4a(0x01010101, x, sum);
        }
        return __low2float(a.ds) * fmaf(d, float(product), m * float(sum));
    }
};

struct Iq2Group {
    int words[8], multiplier;
    float d;
    __device__ __forceinline__ Iq2Group(const void *w, U i, U group) {
        const auto &block = static_cast<const block_iq2_xxs *>(w)[i];
        const U indices = get_int_b2(block.qs, 2 * group);
        const U header = get_int_b2(block.qs, 2 * group + 1);
        d = __half2float(block.d);
        multiplier = (header >> 27) | 1;
#pragma unroll
        for (U j = 0; j < 4; ++j) {
            const uint64_t grid = iq2xxs_grid[(indices >> (8 * j)) & 255u];
            const U signs = unpack_ksigns(header >> (7 * j));
            const int lo = __vcmpne4(signs & 0x08040201u, 0);
            const int hi = __vcmpne4(signs & 0x80402010u, 0);
            words[2 * j] = __vsub4(int(grid) ^ lo, lo);
            words[2 * j + 1] = __vsub4(int(grid >> 32) ^ hi, hi);
        }
    }
    __device__ __forceinline__ float dot(const block_q8_1 &a) const {
        int sum = 0;
#pragma unroll
        for (U j = 0; j < 8; ++j) sum = ggml_cuda_dp4a(words[j], get_int_b4(a.qs, j), sum);
        // Truncate the signed integer before scaling, exactly as in GGML.
        return (d * __low2float(a.ds)) * (sum * multiplier / 8);
    }
};

template<ggml_type T> struct Prepared { static constexpr bool reuse = false; };
template<> struct Prepared<GGML_TYPE_IQ2_XXS> { static constexpr bool reuse = true; using Group = Iq2Group; };
template<> struct Prepared<GGML_TYPE_TQ1_0> { static constexpr bool reuse = true; using Group = TritGroup<27>; };
template<> struct Prepared<GGML_TYPE_TQ2_0> { static constexpr bool reuse = true; using Group = TritGroup<28>; };
}
