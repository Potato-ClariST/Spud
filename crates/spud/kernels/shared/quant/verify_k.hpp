#pragma once
// Adapted from llama.cpp 65c9b158 ggml-cuda/vecdotq.cuh (MIT), Copyright
// (c) 2023-2026 The ggml authors. Native K blocks, unchanged row_sums order.
// Also valid for an aligned four-row LDS stripe mirrored from mapped RAM.
namespace spud_quant {
__device__ __forceinline__ float verify_q5(const void *ptr, const block_q8_1 *x,
                                          int index, int iqs) {
    static_assert(sizeof(block_q5_K) == 176 && VDR_Q5_K_Q8_1_MMVQ == 2);
    const auto &w = static_cast<const block_q5_K *>(ptr)[index];
    const U pair = U(iqs) / 8, word = U(iqs) / 2 % 4;
    const U shift = 16 * (pair % 2);
    uint4 h;
    __builtin_memcpy(&h, &w, sizeof(h));
    const U s = h.y >> shift, m = h.z >> shift, tail = h.w >> shift;
    const U scale = pair < 2 ? s & 0x3f3fu : ((s >> 2) & 0x3030u) | (tail & 0x0f0fu);
    const U bias = pair < 2 ? m & 0x3f3fu : ((m >> 2) & 0x3030u) | ((tail >> 4) & 0x0f0fu);
    const int *lo = reinterpret_cast<const int *>(w.qs) + pair * 8 + word;
    const int *hi = reinterpret_cast<const int *>(w.qh) + word;
    const int vl[2] = {lo[0],lo[4]};
    const int vh[2] = {hi[0] >> (2 * pair),hi[4] >> (2 * pair)};
    int u[4];
    float d8[2];
#pragma unroll
    for (U i = 0; i < 2; ++i) {
        const auto &a = x[2 * pair + i];
        const int *q = reinterpret_cast<const int *>(a.qs) + word;
        u[2*i] = q[0];
        u[2*i+1] = q[4];
        d8[i] = __low2float(a.ds);
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, reinterpret_cast<const uint8_t *>(&scale),
        reinterpret_cast<const uint8_t *>(&bias), __builtin_bit_cast(half2, h.x), d8);
}

// Convert four 0..63 codes to signed bytes. Adding 96 gives 96..159,
// so no carries cross byte boundaries. Flipping bit 7 subtracts 128.
// Thus one signed DOT4 covers both the product and the -32 correction.
__device__ __forceinline__ float verify_q6(const void *ptr, const block_q8_1 *x,
                                          int index, int iqs) {
    static_assert(sizeof(block_q6_K) == 210 && VDR_Q6_K_Q8_1_MMVQ == 2 && QI6_K == 32);
    const auto &w = static_cast<const block_q6_K *>(ptr)[index];
    const U group = U(iqs) / 16, pair = U(iqs) / 8 % 2, word = U(iqs) % 8;
    const U b = 4 * group + pair;
    const auto *sc = w.scales + 8 * group + U(iqs) % 16 / 4;
    U lo[2],hi[2];
#pragma unroll
    for (U j = 0; j < 2; ++j) {
        lo[j] = U(get_int_b2(w.ql, iqs+j));
        hi[j] = U(get_int_b2(w.qh, 8*group+word+j)) >> (2*pair);
    }
    float sum = 0.f;
#pragma unroll
    for (U i = 0; i < 2; ++i) {
        const auto &a = x[b + 2*i];
        int dot = 0;
#pragma unroll
        for (U j = 0; j < 2; ++j) {
            const U codes = ((lo[j] >> (4*i)) & 0x0f0f0f0fu)
                         | (((hi[j] >> (4*i)) << 4) & 0x30303030u);
            const U v = (codes + 0x60606060u) ^ 0x80808080u;
            dot = ggml_cuda_dp4a(int(v), get_int_b4(a.qs, word+j), dot);
        }
        sum += __low2float(a.ds) * (dot * int(sc[4*i]));
    }
    return __half2float(w.d) * sum;
}
}
