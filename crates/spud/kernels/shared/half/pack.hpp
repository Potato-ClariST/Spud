// Isolated Wave32 trials. Include after prompt16.hip.
// One wave converts 256 FP32 values, exactly as in p16::store. Spread
// them over consecutive tokens so consecutive lanes share output lines.
#pragma once
namespace half_tiles {
using H4 = _Float16 __attribute__((ext_vector_type(4)));

template<U Span, U Rows, bool Narrow, bool Stream>
__device__ __forceinline__ void pack(const float *__restrict__ x, _Float16 *__restrict__ out,
                                     U pitch, U cols, U count) {
    static_assert(Span == 16 || Span == 64);
    static_assert(Rows == 2 || Rows == 4 || Rows == 8 || Rows == 16);
    constexpr U Width = 256 / Rows;
    const U lane = threadIdx.x % 32, wave = blockIdx.x * 8 + threadIdx.x / 32;
    const U per = cols / 256;
    // Whole bands cover Rows * cols values. Remaining waves retain the
    // original single-row layout, including partial last workgroups.
    if (wave >= (count / Rows) * Rows * per) {
        const U row = wave / per;
        if (row >= count) return;
        const U col = wave % per * 256 + lane * 8;
        const auto v = p16::load8(x + size_t(row) * pitch + col);
        const size_t at = (size_t(col / Span) * count + row) * Span + col % Span;
        *reinterpret_cast<p16::H8 *>(out + at) = __builtin_convertvector(v * p16::XS, p16::H8);
        return;
    }

    const U row0 = wave / (per * Rows) * Rows, col0 = wave % (per * Rows) * Width;
    if constexpr (Narrow) {
        // Each transaction reads four adjacent floats per lane, with no
        // gaps for the other transaction in the same input cache line.
#pragma unroll
        for (U i = 0; i < 2; ++i) {
            const U part = lane * 4 + i * 128;
            const U row = row0 + part / Width, col = col0 + part % Width;
            const auto *src = reinterpret_cast<const p16::F4 *>(x + size_t(row) * pitch + col);
            const p16::F4 v = Stream ? __builtin_nontemporal_load(src) : *src;
            const size_t at = (size_t(col / Span) * count + row) * Span + col % Span;
            *reinterpret_cast<H4 *>(out + at) = __builtin_convertvector(v * p16::XS, H4);
        }
    } else {
        const U row = row0 + lane / (Width / 8), col = col0 + (lane * 8) % Width;
        const auto v = p16::load8(x + size_t(row) * pitch + col);
        const size_t at = (size_t(col / Span) * count + row) * Span + col % Span;
        *reinterpret_cast<p16::H8 *>(out + at) = __builtin_convertvector(v * p16::XS, p16::H8);
    }
}
} // namespace half_tiles

#define HALF_PACK(name, span, rows, narrow, stream) \
    KERNEL void name(const float *x, _Float16 *out, U pitch, U cols, U count) { \
        half_tiles::pack<span, rows, narrow, stream>(x, out, pitch, cols, count); \
    }
HALF_PACK(p16x_pack_fold,    16,  4, false, false)
HALF_PACK(p16x_pack_stripe,  16, 16, false, false)
HALF_PACK(p16x_pack_split,   16, 16, true,  false)
HALF_PACK(p16x_pack_stream,  16, 16, true,  true)
HALF_PACK(p16x_pack_band,    16,  4, true,  false)
HALF_PACK(p16x_pairs_fold,   p16::PAIR_SPAN, 2, false, false)
HALF_PACK(p16x_pairs_stripe, p16::PAIR_SPAN, 4, false, false)
HALF_PACK(p16x_pairs_split,  p16::PAIR_SPAN, 4, true,  false)
HALF_PACK(p16x_pairs_stream, p16::PAIR_SPAN, 4, true,  true)
#undef HALF_PACK
