#pragma once
// Same native group dots and Wave32 reduction as row_sums in mmvq.hpp.
// Load each group once for the full verification batch and reuse its
// activations across adjacent output channels. No temporary transposition.
template<ggml_type T, int VDR, auto dot, int K, int N>
__device__ __forceinline__ void verify_panel(const void* w, const block_q8_1* x, float* out, U rows) {
    constexpr int C = 4;
    constexpr int lanes = ggml_cuda_type_traits<T>::qi / VDR;
    static_assert(ggml_cuda_type_traits<T>::qk == 256 && K % 256 == 0 && 32 % lanes == 0);
    const U lane = threadIdx.x % 32;
    const U first = (blockIdx.x * 4 + threadIdx.x / 32) * C;
    if (first >= rows || rows - first < C) return;
    float sums[C][N] = {};
#pragma unroll 1
    for (U b = lane / lanes; b < K / 256; b += 32 / lanes) {
#pragma unroll
        for (int r = 0; r < C; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j)
                sums[r][j] += dot(w, x + j * (K / 32) + b * 8,
                                  (first + r) * (K / 256) + b, VDR * (lane % lanes));
        }
    }
#pragma unroll
    for (int r = 0; r < C; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float v = wave_sum(sums[r][j]);
            if (!lane) out[j * rows + first + r] = v;
        }
    }
}

// The same grid handles both short and wide windows, without a tail
// launch or a different reduction for the final token.
#define SPUD_PANEL(NAME, TYPE, DOT, K, N) \
KERNEL void __launch_bounds__(128) sp_##NAME##_verify_##N(const void* w, const block_q8_1* x, float* y, U k, U c) { \
    if (k != K) return; \
    verify_panel<GGML_TYPE_##TYPE, VDR_##TYPE##_Q8_1_MMVQ, vec_dot_##DOT##_q8_1, K, N>(w, x, y, c); \
}
#define SPUD_VERIFY_PANELS(N) \
    SPUD_PANEL(q5k, Q5_K, q5_K, 6656, N) \
    SPUD_PANEL(iq3s, IQ3_S, iq3_s, 6656, N) \
    SPUD_PANEL(iq2xs, IQ2_XS, iq2_xs, 4096, N)
SPUD_VERIFY_PANELS(2)
SPUD_VERIFY_PANELS(3)
SPUD_VERIFY_PANELS(4)
SPUD_VERIFY_PANELS(5)
SPUD_VERIFY_PANELS(6)
SPUD_VERIFY_PANELS(7)
SPUD_VERIFY_PANELS(8)
SPUD_VERIFY_PANELS(9)
#undef SPUD_VERIFY_PANELS
#undef SPUD_PANEL
