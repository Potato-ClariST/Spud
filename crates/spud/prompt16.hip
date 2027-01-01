// Kernels of prompt16.hpp for the formats of Qwen4.
#include "prompt16.hpp"

KERNEL void p16_pack(const float *x, _Float16 *out, U pitch, U cols, U count) {
    p16::store<16>(out, cols, count, [&](U row, U col) { return p16::load8(x + size_t(row) * pitch + col); });
}
KERNEL void p16_pack_pairs(const float *x, _Float16 *out, U pitch, U cols, U count) {
    p16::store<p16::PAIR_SPAN>(out, cols, count, [&](U row, U col) { return p16::load8(x + size_t(row) * pitch + col); });
}

KERNEL void p16_swiglu(const float *gate, const float *up, _Float16 *out, U cols, U count) {
    p16::store<p16::PAIR_SPAN>(out, cols, count, [&](U row, U col) {
        const p16::F8 g = p16::load8(gate + size_t(row) * cols + col), u = p16::load8(up + size_t(row) * cols + col);
        p16::F8 v;
#pragma unroll
        for (U e = 0; e < 8; ++e) v[e] = g[e] * u[e] / (1.f + expf(-g[e]));
        return v;
    });
}

#define P16_DENSE(name, enc, r, t, waves, seg) \
    KERNEL void name(const unsigned char *data, const _Float16 *x, float *out, U rows, U cols, U count, U first) { \
        p16::dense<p16::Decoder<p16::enc, 16 * r, seg, 32 * waves>, r, t, waves, seg>(data, x, out, rows, cols, count, first); \
    }
#define P16(name, enc) P16_DENSE(p16_##name, enc, 4, 4, 8, 256) P16_DENSE(p16_##name##_tail, enc, 1, 4, 2, 256)
P16(q8, Q8_0)
P16(q4, Q4_K)
P16(q5, Q5_K)
P16(q6, Q6_K)
P16_DENSE(p16_q8_4, Q8_0, 4, 4, 4, 128)
P16_DENSE(p16_router, F32, 4, 4, 8, 64)

// Whole 64-row by 512-token tiles. Tell clang the eight-wave bound so
// that the Q8 decoder can keep its prefetched blocks in registers.
#define P16_FULL(name, enc, seg) \
    KERNEL __launch_bounds__(256) void name(const unsigned char *data, const _Float16 *x, float *out, \
                                             U rows, U cols, U count, U first) { \
        p16::dense<p16::Decoder<p16::enc, 64, seg, 256>, 4, 4, 8, seg, true>(data, x, out, rows, cols, count, first); \
    }
P16_FULL(p16_q4_full, Q4_K, 256)
P16_FULL(p16_iq4_full, IQ4_XS, 256)
P16_FULL(p16_q5_full, Q5_K, 256)
P16_FULL(p16_q6_full, Q6_K, 256)
P16_FULL(p16_q8_full, Q8_0, 128)
#undef P16_FULL
