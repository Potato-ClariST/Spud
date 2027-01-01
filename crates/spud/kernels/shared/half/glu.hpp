// Isolated Wave32 trials for the FP16 gated projection operand.
// Include after prompt16_formats.hip, with the original p16_glu_pack intact.
#pragma once
namespace half_tiles {
using GluHalf4 = _Float16 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ p16::F4 gated(p16::F4 g, p16::F4 u, U gelu) {
    p16::F4 v;
#pragma unroll
    for (U e = 0; e < 4; ++e) {
        const float a = gelu ? 0.5f * (1.f + tanhf(0.7978845608f * g[e] * (1.f + 0.044715f * g[e] * g[e])))
                             : 1.f / (1.f + expf(-g[e]));
        v[e] = g[e] * a * u[e];
    }
    return v;
}

// Interleave two four-float reads with adjacent lanes.
// Each wave writes exactly 256 half elements. No speculative tail reads.
template<U Rows, bool Stream>
__device__ __forceinline__ void glu(const float *gate, const float *up, _Float16 *out,
                                    U k, U count, U gelu) {
    constexpr U Width = 256 / Rows;
    const U lane = threadIdx.x % 32, wave = blockIdx.x * 8 + threadIdx.x / 32, per = k / 256;
    const bool full = wave < count / Rows * Rows * per;
    U row0, col0;
    if (full) {
        row0 = wave / (per * Rows) * Rows;
        col0 = wave % (per * Rows) * Width;
    } else {
        row0 = wave / per;
        if (row0 >= count) return;
        col0 = wave % per * 256;
    }
    auto read = [&](const float *p) {
        const auto *src = reinterpret_cast<const p16::F4 *>(p);
        return Stream ? __builtin_nontemporal_load(src) : *src;
    };
    p16::F4 g[2], u[2];
    size_t at[2];
#pragma unroll
    for (U i = 0; i < 2; ++i) {
        const U part = lane * 4 + 128 * i;
        const U row = row0 + (full ? part / Width : 0);
        const U col = col0 + (full ? part % Width : part);
        const size_t index = size_t(row) * k + col;
        g[i] = read(gate + index);
        u[i] = read(up + index);
        at[i] = (size_t(col / 16) * count + row) * 16 + col % 16;
    }
#pragma unroll
    for (U i = 0; i < 2; ++i) {
        const p16::F4 v = gated(g[i], u[i], gelu);
        *reinterpret_cast<GluHalf4 *>(out + at[i]) = __builtin_convertvector(v * p16::XS, GluHalf4);
    }
}
} // namespace half_tiles

#define HALF_GLU(name, rows, stream) \
    KERNEL void name(const float *gate, const float *up, _Float16 *out, U k, U count, U gelu) { \
        half_tiles::glu<rows, stream>(gate, up, out, k, count, gelu); \
    }
HALF_GLU(p16x_glu_flat4,   1, false)
HALF_GLU(p16x_glu_split,   4, false)
HALF_GLU(p16x_glu_tile,   16, false)
HALF_GLU(p16x_glu_stream,  4, true)
HALF_GLU(p16x_glu_tall,   16, true)
#undef HALF_GLU
