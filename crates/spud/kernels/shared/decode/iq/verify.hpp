#pragma once
#include "raw.hpp"

// One Wave32 computes two or four output channels. Reuse each decoded
// weight group across tokens and each Q8_1 activation across channels.
// Keep the lane map and the FP32 reduction order of a single decode.
namespace spud::decode::iq3 {
template<U N, U C>
__device__ __forceinline__ void verify_rows(const Byte* w, const block_q8_1* x, float* out,
                                             U k, U channels) {
    __shared__ Tables table;
    table.init<128>();
    __syncthreads();
    const U first = (blockIdx.x * 4 + threadIdx.x / 32) * C;
    if (first >= channels || channels - first < C) return;
    const U lane = threadIdx.x % 32;
    const U groups = k / 32;
    const size_t pitch = (k / 256) * quant_bytes;
    float sums[C][N] = {};
#pragma unroll 1
    for (U i = lane; i < groups; i += 32) {
        int weights[C][8], multiplier[C];
        float scales[C];
#pragma unroll
        for (U r = 0; r < C; ++r) {
            const auto b = raw_group(w + (first + r) * pitch, i);
            scales[r] = float(b.scale);
            multiplier[r] = int(b.bits >> 28) * 2 + 1;
#pragma unroll
            for (U j = 0; j < 4; ++j) {
                const U ids = (j < 2 ? b.ids.x : b.ids.y) >> (16 * (j % 2));
                const auto mask = table.selector[(b.bits >> (7 * j)) & 127];
                weights[r][2*j] = table.signed_bytes(ids & 255, mask.x);
                weights[r][2*j+1] = table.signed_bytes((ids >> 8) & 255, mask.y);
            }
        }
#pragma unroll
        for (U t = 0; t < N; ++t) {
            const auto &a = x[t * groups + i];
#pragma unroll
            for (U r = 0; r < C; ++r) {
                int dot = 0;
#pragma unroll
                for (U j = 0; j < 8; ++j)
                    dot = ggml_cuda_dp4a(weights[r][j], get_int_b4(a.qs, j), dot);
                // The two signed truncations in the GGML IQ3_XXS dot
                // reduce to one division by four, as in stream.hpp.
                sums[r][t] = __fmaf_rn(scales[r] * __low2float(a.ds),
                                       float((dot * multiplier[r]) / 4), sums[r][t]);
            }
        }
    }
#pragma unroll
    for (U r = 0; r < C; ++r) {
#pragma unroll
        for (U t = 0; t < N; ++t) {
            const float sum = wave_sum(sums[r][t]);
            if (!lane) out[t * channels + first + r] = sum;
        }
    }
}
}
#define SPUD_IQ_VERIFY(N, C) \
KERNEL void __launch_bounds__(128) sp_iq3_verify_##N(const Byte* w, const block_q8_1* x, float* y, U k, U c) { \
    spud::decode::iq3::verify_rows<N, C>(w, x, y, k, c); \
}
// The host launches four waves per workgroup. Two channels leave
// more waves resident for short windows. Wider windows amortize the
// extra registers by sharing the activation across four channels.
SPUD_IQ_VERIFY(2, 2)
SPUD_IQ_VERIFY(3, 2)
SPUD_IQ_VERIFY(4, 2)
SPUD_IQ_VERIFY(5, 2)
SPUD_IQ_VERIFY(6, 4)
SPUD_IQ_VERIFY(7, 4)
SPUD_IQ_VERIFY(8, 4)
SPUD_IQ_VERIFY(9, 4)
#undef SPUD_IQ_VERIFY
