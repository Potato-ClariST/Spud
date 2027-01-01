#pragma once
// GGUF original-order Q1/Q2 and ternary blocks. Use the same digit
// extraction for embeddings, FP16 panels and signed-byte vector dots.
namespace spud_quant {
using B = unsigned char;
template<U Kind> struct Low {
    static_assert(Kind >= 25 && Kind <= 28);
    static constexpr U BLOCK = Kind == 25 ? 128 : Kind == 26 ? 64 : 256;
    static constexpr U BYTES = Kind <= 26 ? 18 : Kind == 27 ? 54 : 66;
    __device__ __forceinline__ static float scale(const B *p) {
        unsigned short bits;
        __builtin_memcpy(&bits, p + (Kind < 27 ? 0 : BYTES - 2), 2);
        return __half2float(__ushort_as_half(bits));
    }
    __device__ __forceinline__ static int code(const B *p, U i) {
        if constexpr (Kind == 25) return 2 * ((p[2 + i / 8] >> (i % 8)) & 1) - 1;
        if constexpr (Kind == 26) return ((p[2 + i / 4] >> (2 * (i % 4))) & 3) - 1;
        if constexpr (Kind == 28) return ((p[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3) - 1;
        // TQ1_0 has strips of 32x5, 16x5 and 4x4 trits. The low byte
        // of the multiplied fraction selects the next base-three digit.
        const U index = i < 160 ? i % 32 : i < 240 ? 32 + i % 16 : 48 + i % 4;
        const U digit = i < 160 ? i / 32 : i < 240 ? (i - 160) / 16 : (i - 240) / 4;
        const U power = (0x1b090301u >> (8 * (digit % 4))) & 255u;
        return int((3u * B(p[index] * (digit == 4 ? 81u : power))) >> 8) - 1;
    }
    __device__ __forceinline__ static float load(const B *p, U i) { return scale(p) * code(p, i); }
    __device__ __forceinline__ static U four(const B *p, U i) {
        U packed = 0;
#pragma unroll
        for (U j = 0; j < 4; ++j) packed |= U(B(code(p, i + j))) << (8 * j);
        return packed;
    }
};

// One 32-value group per lane. Materialize the codes once when several
// token rows choose the same weight block.
template<U Kind, class Decoder = Low<Kind>> struct TritGroup {
    U words[8];
    float d;
    __device__ __forceinline__ TritGroup(const void *w, U index, U group) {
        using F = Low<Kind>;
        const B *p = static_cast<const B *>(w) + size_t(index) * F::BYTES;
        d = F::scale(p);
#pragma unroll
        for (U j = 0; j < 8; ++j) words[j] = Decoder::four(p, 32 * group + 4 * j);
    }
    __device__ __forceinline__ float dot(const block_q8_1 &a) const {
        int sum = 0;
#pragma unroll
        for (U j = 0; j < 8; ++j) sum = ggml_cuda_dp4a(words[j], get_int_b4(a.qs, j), sum);
        return d * __low2float(a.ds) * sum;
    }
};
}

struct TritBlock { static constexpr int qk = 256, qi = 8; };
template<> struct ggml_cuda_type_traits<GGML_TYPE_TQ1_0> : TritBlock {};
template<> struct ggml_cuda_type_traits<GGML_TYPE_TQ2_0> : TritBlock {};
#define VDR_TQ1_0_Q8_1_MMVQ 1
#define VDR_TQ2_0_Q8_1_MMVQ 1
__device__ __forceinline__ float vec_dot_tq1_0_q8_1(const void *w, const block_q8_1 *x, U i, U g) {
    return spud_quant::TritGroup<27>(w, i, g).dot(x[g]);
}
__device__ __forceinline__ float vec_dot_tq2_0_q8_1(const void *w, const block_q8_1 *x, U i, U g) {
    return spud_quant::TritGroup<28>(w, i, g).dot(x[g]);
}
