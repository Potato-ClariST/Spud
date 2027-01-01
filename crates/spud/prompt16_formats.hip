// Prompt products of prompt16.hpp for the encodings without a tuned decoder.
// A format supplies eight decoded columns, scaled by WS. IQ codebooks are the
// vendored ggml tables, see ops/embed.hip.
#include "prompt16_experts.hpp"

namespace p16 {
using Quad = int __attribute__((ext_vector_type(2), aligned(1)));
using Word = U __attribute__((aligned(1)));

__device__ __forceinline__ H8 join(H2 a, H2 b, H2 c, H2 d) {
    const H2 v[4] = {a, b, c, d};
    return __builtin_bit_cast(H8, v);
}
// Two words of byte codes c as (c - center) * scale + offset. widen() gives
// BASE + c, and the difference to any center used here is exact in FP16.
template<U SHIFT, bool OFFSET = false>
__device__ __forceinline__ H8 values(U lo, U hi, float scale, float center, float offset = 0) {
    constexpr U EXP = 25 - SHIFT, BASE = (EXP << 10) * 0x10001u;
    H2 v[4];
    widen<SHIFT, BASE>(lo, v[0], v[1]);
    widen<SHIFT, BASE>(hi, v[2], v[3]);
    const H2 s = both(scale * WS), c = both(float(1u << (EXP - 15)) + center), m = both(offset * WS);
#pragma unroll
    for (U i = 0; i < 4; ++i)
        if constexpr (OFFSET) v[i] = __builtin_elementwise_fma(v[i] - c, s, m);
        else v[i] = (v[i] - c) * s;
    return __builtin_bit_cast(H8, v);
}
// Sixteen signed bytes, stored plus 128, picked by four-bit codes.
template<U T0, U T1, U T2, U T3>
__device__ __forceinline__ U pick(U x) {
    const U at = x & 0x07070707u;
    return perm(perm(T3, T2, at), perm(T1, T0, at), ((x >> 1) & 0x04040404u) | 0x03020100u);
}
// Four bits to the low bits of four bytes.
__device__ __forceinline__ U spread(U bits) { return ((bits & 15u) * 0x00204081u) & 0x01010101u; }
// Bytes of magnitudes with one sign bit each.
__device__ __forceinline__ H8 signs(U lo, U hi, U negative, float scale) {
    H2 v[4];
    byte_pairs(lo, v);
    byte_pairs(hi, v + 2);
    // Duplicate the eight signs 15 bits apart. Each adjacent pair then
    // needs a single shift and mask to reach both FP16 sign positions.
    const U bits = (negative & 255u) * 0x8001u;
    const H2 s = both(scale * WS);
#pragma unroll
    for (U i = 0; i < 4; ++i) {
        const U flip = (bits << (15 - 2 * i)) & 0x80008000u;
        v[i] = (v[i] - H2{1024, 1024}) * __builtin_bit_cast(H2, __builtin_bit_cast(U, s) ^ flip);
    }
    return __builtin_bit_cast(H8, v);
}

template<U T> struct Format;
#define P16_FORMAT(kind, columns, size) \
    template<> struct Format<kind> { \
        static constexpr U BLOCK = columns, BYTES = size; \
        __device__ __forceinline__ static H8 eight(const B *p, U i); \
    }; \
    __device__ __forceinline__ H8 Format<kind>::eight(const B *p, U i)
// Eight codes of a 32-column block, low halves first.
#define P16_NIBBLES(at) \
    const Quad q = *reinterpret_cast<const Quad *>(p + (at) + 8 * (i % 2)); \
    const U lo = (U(q[0]) >> 4 * (i / 2)) & 0x0f0f0f0fu, hi = (U(q[1]) >> 4 * (i / 2)) & 0x0f0f0f0fu

P16_FORMAT(0, 32, 128) {
    F8 v;
    __builtin_memcpy(&v, p + 32 * i, sizeof(v));
    return __builtin_convertvector(v * WS, H8);
}
P16_FORMAT(1, 32, 64) { return *reinterpret_cast<const H8 *>(p + 16 * i) * H(WS); }
P16_FORMAT(2, 32, 64) {
    using S8 = unsigned short __attribute__((ext_vector_type(8)));
    using U8 = U __attribute__((ext_vector_type(8)));
    const U8 v = __builtin_convertvector(*reinterpret_cast<const S8 *>(p + 16 * i), U8) << 16;
    return __builtin_convertvector(__builtin_bit_cast(F8, v) * WS, H8);
}
P16_FORMAT(3, 32, 34) {
    const Quad q = *reinterpret_cast<const Quad *>(p + 2 + 8 * i);
    return __builtin_convertvector(__builtin_bit_cast(C8, q), H8) * H(half_at(p) * WS);
}
#ifndef SPUD_NO_SLOT_PANEL
// Slot rows need eight consecutive values. Share the original-order
// decoder with embeddings, leaving the tuned whole-matrix tiles intact.
template<U Kind>
__device__ __forceinline__ H8 k_weights(const B *p, U i) {
    float v[8];
    if constexpr (Kind == 4 || Kind == 5) ::dense::unpack<Kind>(p, i, v);
    else {
#pragma unroll
        for (U j = 0; j < 8; ++j) v[j] = ::dense::load(p, 8 * i + j, Kind);
    }
    return __builtin_convertvector(__builtin_bit_cast(F8, v) * WS, H8);
}
P16_FORMAT(4, 256, 144) { return k_weights<4>(p, i); }
P16_FORMAT(5, 256, 176) { return k_weights<5>(p, i); }
P16_FORMAT(6, 256, 210) { return k_weights<6>(p, i); }
#endif
P16_FORMAT(7, 256, 136) {
    const U g = i / 4, scale = ((U(p[4 + g / 2]) >> 4 * (g % 2)) & 15u) | (((U(p[2 + g / 4]) >> 2 * (g % 4)) & 3u) << 4);
    const Quad q = *reinterpret_cast<const Quad *>(p + 8 + 16 * g + 8 * (i % 2));
    const U shift = 4 * (i / 2 % 2);
    return values<2>(iq4_table((U(q[0]) >> shift) & 0x0f0f0f0fu), iq4_table((U(q[1]) >> shift) & 0x0f0f0f0fu),
                     half_at(p) * (float(scale) - 32.f), 128);
}
P16_FORMAT(8, 32, 18) {
    P16_NIBBLES(2);
    return values<2>(iq4_table(lo), iq4_table(hi), half_at(p), 128);
}
P16_FORMAT(9, 256, 292) {
    const int d = *reinterpret_cast<const int *>(p);
    const Quad q = *reinterpret_cast<const Quad *>(p + 4 + 8 * i);
    const F8 v = __builtin_convertvector(__builtin_bit_cast(C8, q), F8);
    return __builtin_convertvector(v * (__builtin_bit_cast(float, d) * WS), H8);
}
P16_FORMAT(10, 256, 98) {
    const U g = i / 4, s = *reinterpret_cast<const Word *>(p + 66 + 4 * g);
    return signs(iq3xxs_grid[p[2 + 2 * i]], iq3xxs_grid[p[3 + 2 * i]], ksigns_iq2xs[(s >> 7 * (i % 4)) & 127u],
                 half_at(p) * (float(s >> 28) + 0.5f) * 0.5f);
}
P16_FORMAT(11, 256, 82) {
    const U at = p[2 + i] | (((U(p[66 + i / 4]) >> 2 * (i % 4)) & 3u) << 8);
    const uint64_t w = iq2s_grid[at];
    return signs(U(w), U(w >> 32), p[34 + i], half_at(p) * (float((U(p[74 + i / 4]) >> 4 * (i / 2 % 2)) & 15u) + 0.5f) * 0.25f);
}
P16_FORMAT(12, 256, 110) {
    const U top = U(p[66 + i / 4]) >> 2 * (i % 4);
    return signs(iq3s_grid[p[2 + 2 * i] | ((top & 1u) << 8)], iq3s_grid[p[3 + 2 * i] | ((top & 2u) << 7)], p[74 + i],
                 half_at(p) * float(1u + 2u * ((U(p[106 + i / 8]) >> 4 * (i / 4 % 2)) & 15u)));
}
P16_FORMAT(13, 32, 18) {
    P16_NIBBLES(2);
    return values<6>(lo, hi, half_at(p), 8);
}
P16_FORMAT(14, 32, 20) {
    P16_NIBBLES(4);
    return values<6, true>(lo, hi, half_at(p), 0, half_at(p + 2));
}
P16_FORMAT(15, 32, 22) {
    P16_NIBBLES(6);
    return values<5>(lo | spread(p[2 + i]) << 4, hi | spread(p[2 + i] >> 4) << 4, half_at(p), 16);
}
P16_FORMAT(16, 32, 24) {
    P16_NIBBLES(8);
    return values<5, true>(lo | spread(p[4 + i]) << 4, hi | spread(p[4 + i] >> 4) << 4, half_at(p), 0, half_at(p + 2));
}
P16_FORMAT(17, 256, 84) {
    const Quad q = *reinterpret_cast<const Quad *>(p + 16 + 32 * (i / 16) + 8 * (i % 4));
    const U shift = 2 * (i / 4 % 4), s = p[i / 2];
    return values<6, true>((U(q[0]) >> shift) & 0x03030303u, (U(q[1]) >> shift) & 0x03030303u, half_at(p + 80) * float(s & 15u), 0,
                           -half_at(p + 82) * float(s >> 4));
}
P16_FORMAT(18, 256, 110) {
    const Quad q = *reinterpret_cast<const Quad *>(p + 32 + 32 * (i / 16) + 8 * (i % 4)), h = *reinterpret_cast<const Quad *>(p + 8 * (i % 4));
    const U shift = 2 * (i / 4 % 4), top = i / 4, g = i / 2;
    const U code = ((U(p[96 + g % 8]) >> 4 * (g / 8)) & 15u) | (((U(p[104 + g % 4]) >> 2 * (g / 4)) & 3u) << 4);
    const U lo = ((U(q[0]) >> shift) & 0x03030303u) | (((U(h[0]) >> top) & 0x01010101u) << 2);
    const U hi = ((U(q[1]) >> shift) & 0x03030303u) | (((U(h[1]) >> top) & 0x01010101u) << 2);
    return values<6>(lo, hi, half_at(p + 108) * (float(code) - 32.f), 4);
}
__device__ __forceinline__ H8 fp4(U lo, U hi, float d) {
    const auto table = pick<0x83828180u, 0x8c888684u, 0x7d7e7f80u, 0x74787a7cu>;
    return values<2>(table(lo), table(hi), d, 128);
}
P16_FORMAT(19, 32, 17) {
    P16_NIBBLES(1);
    const U e = p[0];
    return fp4(lo, hi, __uint_as_float(e < 2 ? 0x200000u << e : (e - 1) << 23));
}
P16_FORMAT(20, 256, 66) {
    const U s = *reinterpret_cast<const Word *>(p + 6 + 8 * (i / 4));
    const uint64_t w = iq2xxs_grid[p[2 + 8 * (i / 4) + i % 4]];
    return signs(U(w), U(w >> 32), ksigns_iq2xs[(s >> 7 * (i % 4)) & 127u], half_at(p) * (float(s >> 28) + 0.5f) * 0.25f);
}
P16_FORMAT(21, 256, 74) {
    const U at = p[2 + 2 * i] | U(p[3 + 2 * i]) << 8;
    const uint64_t w = iq2xs_grid[at & 511u];
    return signs(U(w), U(w >> 32), ksigns_iq2xs[at >> 9], half_at(p) * (float((U(p[66 + i / 4]) >> 4 * (i / 2 % 2)) & 15u) + 0.5f) * 0.25f);
}
// Ternary codes 0, 1 and 2, minus one, shifted by an eighth.
__device__ __forceinline__ H8 ternary(U grid, bool negative, float d) {
    return values<6>(grid & 0x0f0f0f0fu, (grid >> 4) & 0x0f0f0f0fu, d, negative ? 1.125f : 0.875f);
}
P16_FORMAT(22, 256, 50) {
    const U g = i / 4, h = p[34 + 2 * g] | U(p[35 + 2 * g]) << 8;
    return ternary(iq1s_grid_gpu[p[2 + i] | (((h >> 3 * (i % 4)) & 7u) << 8)], h >> 15, half_at(p) * float(2u * ((h >> 12) & 7u) + 1u));
}
P16_FORMAT(23, 256, 56) {
    const U high = (U(p[32 + i / 2]) >> 4 * (i % 2)) & 15u, g = i / 4, h = p[48 + 2 * (g / 2)] | U(p[49 + 2 * (g / 2)]) << 8;
    const U scale = (p[49] >> 4) | (U(p[51] >> 4) << 4) | (U(p[53] >> 4) << 8) | (U(p[55] >> 4) << 12);
    const float d = __half2float(__ushort_as_half(scale)) * float(2u * ((h >> 3 * (i / 2 % 2 + 2 * (g % 2))) & 7u) + 1u);
    return ternary(iq1s_grid_gpu[p[i] | ((high & 7u) << 8)], high >> 3, d);
}
P16_FORMAT(24, 64, 36) {
    const U c = p[i / 2], e = c >> 3, m = c & 7u, shift = 4 * (i % 2);
    const Quad q = *reinterpret_cast<const Quad *>(p + 4 + 8 * (i / 2));
    const float d = c > 126 ? NAN : e ? __uint_as_float(((e + 119) << 23) | (m << 20)) : float(m) * 0x1p-10f;
    return fp4((U(q[0]) >> shift) & 0x0f0f0f0fu, (U(q[1]) >> shift) & 0x0f0f0f0fu, d);
}
template<U Kind>
__device__ __forceinline__ H8 low_weights(const B *p, U i) {
    using F = spud_quant::Low<Kind>;
    const Quad q = {int(F::four(p, i * 8)), int(F::four(p, i * 8 + 4))};
    return __builtin_convertvector(__builtin_bit_cast(C8, q), H8) * H(F::scale(p) * WS);
}
#define LOW_FORMAT(id) P16_FORMAT(id, spud_quant::Low<id>::BLOCK, spud_quant::Low<id>::BYTES) { return low_weights<id>(p, i); }
LOW_FORMAT(25) LOW_FORMAT(26) LOW_FORMAT(27) LOW_FORMAT(28)
#undef LOW_FORMAT
#undef P16_FORMAT
#undef P16_NIBBLES

// A row of routed weights, eight columns per 16-wide step and lane half.
template<U T>
struct Any {
    using F = Format<T>;
    static constexpr size_t SUPER = 256 / F::BLOCK * F::BYTES;
    __device__ __forceinline__ static size_t row_bytes(U cols) { return size_t(cols / F::BLOCK) * F::BYTES; }
    __device__ __forceinline__ static void quarter(const B *p, U q, U hi, H8 (&out)[4]) {
#pragma unroll
        for (U k = 0; k < 4; ++k) {
            const U at = 8 * q + 2 * k + hi, per = F::BLOCK / 8;
            out[k] = F::eight(p + size_t(at / per) * F::BYTES, at % per);
        }
    }
};

template<U T, U ROWS, U SEG, U THREADS>
struct AnyDecoder {
    using F = Format<T>;
    static constexpr U UNITS = ROWS * SEG / 8, MINE = UNITS / THREADS;
    static_assert(MINE > 0 && MINE * THREADS == UNITS && 256 % SEG == 0);
    __host__ __device__ static constexpr size_t row_bytes(U cols) { return size_t(cols / F::BLOCK) * F::BYTES; }
    H8 value[MINE];

    __device__ __forceinline__ void fetch(const B *data, size_t stride, U row0, U rows, U col, U tid) {
#pragma unroll
        for (U i = 0; i < MINE; ++i) {
            const U id = i * THREADS + tid, row = id / (SEG / 8), at = col / 8 + id % (SEG / 8);
            const B *p = data + min(row0 + row, rows - 1) * stride + size_t(at / (F::BLOCK / 8)) * F::BYTES;
            value[i] = F::eight(p, at % (F::BLOCK / 8));
        }
    }
    __device__ __forceinline__ void decode(U, U tid, H (&tile)[SEG / 16][ROWS][16]) {
#pragma unroll
        for (U i = 0; i < MINE; ++i) {
            const U id = i * THREADS + tid, row = id / (SEG / 8), at = id % (SEG / 8);
            *reinterpret_cast<H8 *>(&tile[at / 2][row][8 * (at % 2)]) = value[i];
        }
    }
};
}

// RMSNorm and the gated activation straight into the operand, as in dense_operand.hpp.
KERNEL void p16_norm_pack(const float *x, const float *gain, _Float16 *out, U k, U count, U eps, U offset) {
    const U row = blockIdx.x;
    x += size_t(row) * k;
    double sum = 0;
    for (U i = threadIdx.x; i < k; i += 256) sum = fma(double(x[i]), double(x[i]), sum);
    const float inv = dense::rms_scale(sum, k, __uint_as_float(eps)), bias = __uint_as_float(offset);
    for (U i = threadIdx.x * 8; i < k; i += 2048) {
        const p16::F8 v = p16::load8(x + i) * inv * (p16::load8(gain + i) + bias);
        *reinterpret_cast<p16::H8 *>(out + (size_t(i / 16) * count + row) * 16 + i % 16) = __builtin_convertvector(v * p16::XS, p16::H8);
    }
}
KERNEL void p16_glu_pack(const float *gate, const float *up, _Float16 *out, U k, U count, U gelu) {
    p16::store<16>(out, k, count, [&](U row, U col) {
        const p16::F8 g = p16::load8(gate + size_t(row) * k + col), u = p16::load8(up + size_t(row) * k + col);
        p16::F8 v;
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const float a = gelu ? 0.5f * (1.f + tanhf(0.7978845608f * g[e] * (1.f + 0.044715f * g[e] * g[e]))) : 1.f / (1.f + expf(-g[e]));
            v[e] = g[e] * a * u[e];
        }
        return v;
    });
}

#define P16_ANY(kind) \
    KERNEL void p16_any_##kind(const unsigned char *data, const _Float16 *x, float *out, U rows, U cols, U count, U first) { \
        p16::dense<p16::AnyDecoder<kind, 64, 256, 256>, 4, 4, 8, 256>(data, x, out, rows, cols, count, first); \
    } \
    KERNEL void p16_any_##kind##_tail(const unsigned char *data, const _Float16 *x, float *out, U rows, U cols, U count, U first) { \
        p16::dense<p16::AnyDecoder<kind, 16, 256, 64>, 1, 4, 2, 256>(data, x, out, rows, cols, count, first); \
    }
P16_ANY(0) P16_ANY(1) P16_ANY(2) P16_ANY(7) P16_ANY(8) P16_ANY(9) P16_ANY(10) P16_ANY(11) P16_ANY(12) P16_ANY(13)
P16_ANY(14) P16_ANY(15) P16_ANY(16) P16_ANY(17) P16_ANY(18) P16_ANY(19) P16_ANY(20) P16_ANY(21) P16_ANY(22) P16_ANY(23)
P16_ANY(24) P16_ANY(25) P16_ANY(26) P16_ANY(27) P16_ANY(28)
#undef P16_ANY
#ifdef SPUD_WMMA_TRIAL
#include "wmma_window.hpp"
// A short final panel can use half as many accumulators. Keep the full
// activation stride and the same K reduction order as p16_any_10.
KERNEL __launch_bounds__(256) void p16_any_10_short(const unsigned char *data, const _Float16 *x, float *out,
                                                    U rows, U cols, U count, U first_token) {
    p16::dense<p16::AnyDecoder<10, 64, 256, 256>, 4, 2, 8, 256>(data, x, out, rows, cols, count, 0, first_token);
}
#endif
// The same formats for routed experts, whose blocks differ per layer.
P16_ROUTED(any_0, Any<0>) P16_ROUTED(any_1, Any<1>) P16_ROUTED(any_2, Any<2>) P16_ROUTED(any_3, Any<3>) P16_ROUTED(any_8, Any<8>)
P16_ROUTED(any_9, Any<9>) P16_ROUTED(any_10, Any<10>) P16_ROUTED(any_11, Any<11>) P16_ROUTED(any_12, Any<12>)
P16_ROUTED(any_13, Any<13>) P16_ROUTED(any_14, Any<14>) P16_ROUTED(any_15, Any<15>) P16_ROUTED(any_16, Any<16>)
P16_ROUTED(any_17, Any<17>) P16_ROUTED(any_18, Any<18>) P16_ROUTED(any_19, Any<19>) P16_ROUTED(any_20, Any<20>)
P16_ROUTED(any_21, Any<21>) P16_ROUTED(any_22, Any<22>) P16_ROUTED(any_23, Any<23>) P16_ROUTED(any_24, Any<24>)
P16_ROUTED(any_25, Any<25>) P16_ROUTED(any_26, Any<26>) P16_ROUTED(any_27, Any<27>) P16_ROUTED(any_28, Any<28>)

// Latent experts of NemoChonk: pointers per expert, squared clamped tanh, and
// token lists of any length. Most of these matrices stay in system memory, so
// a group first copies its rows to shared memory in one contiguous read, then
// multiplies up to 256 slots with them.
namespace p16 {
struct Run { const B *up, *down; U offset, count; };
static_assert(sizeof(Run) == 24);

template<U Kind, U R, U COLS, class Row, class Emit>
__device__ __forceinline__ void run_slots(const B *__restrict__ data, const H *__restrict__ x, U rows, U cols, U pitch,
                                          U count, Row &&row_of, Emit &&emit) {
    using F = Format<Kind>;
    using Q = U __attribute__((ext_vector_type(4)));
    constexpr U T = 4, ROWS = 16 * R, SEG = R == 1 ? 256 : 128, UNITS = ROWS * SEG / 8;
    constexpr U PANEL = ROWS * (COLS / F::BLOCK) * F::BYTES;
    static_assert(PANEL % 16 == 0 && UNITS % 128 == 0);
    // A complete wide-format panel may exceed the 64 KiB LDS budget.
    // Stream those weights into the same bounded half tile one segment at a time.
    constexpr bool CACHE = PANEL + ROWS * SEG * sizeof(H) <= 64 * 1024;
    __shared__ __align__(16) Q panel[CACHE ? PANEL / 16 : 1];
    __shared__ __align__(16) H tile[SEG / 16][ROWS][16];
    const U tid = threadIdx.x, wave = tid / 32, c = tid % 16, hi = tid % 32 / 16, row0 = blockIdx.x * ROWS;
    const U first = wave * 16 * T, stride = cols / F::BLOCK * F::BYTES, bytes = min(ROWS, rows - row0) * stride;
    const B *matrix = data + size_t(row0) * stride;
    if constexpr (CACHE) {
        const Q *from = reinterpret_cast<const Q *>(matrix);
        for (U i = tid; i < bytes / 16; i += 128) panel[i] = from[i];
        matrix = reinterpret_cast<const B *>(panel);
    }
    const H *a[T];
#pragma unroll
    for (U t = 0; t < T; ++t) a[t] = x + size_t(row_of(min(first + t * 16 + c, count - 1))) * 16 + 8 * hi;
    F8 sum[R][T] = {};
#pragma unroll 1
    for (U j = 0; j < cols; j += SEG) {
        __syncthreads();
#pragma unroll
        for (U i = 0; i < UNITS / 128; ++i) {
            const U id = i * 128 + tid, row = id / (SEG / 8), at = id % (SEG / 8), unit = j / 8 + at;
            if (row * stride < bytes)
                *reinterpret_cast<H8 *>(&tile[at / 2][row][8 * (at % 2)]) = F::eight(
                    matrix + row * stride + unit / (F::BLOCK / 8) * F::BYTES, unit % (F::BLOCK / 8));
        }
        __syncthreads();
        if (first < count)
#pragma unroll 2
            for (U k = 0; k < SEG / 16; ++k) {
                H8 v[R], u[T];
                const size_t part = size_t(j / 16 + k) * pitch * 16;
#pragma unroll
                for (U t = 0; t < T; ++t) u[t] = *reinterpret_cast<const H8 *>(a[t] + part);
#pragma unroll
                for (U r = 0; r < R; ++r) v[r] = *reinterpret_cast<const H8 *>(&tile[k][r * 16 + c][8 * hi]);
#pragma unroll
                for (U r = 0; r < R; ++r)
#pragma unroll
                    for (U t = 0; t < T; ++t) sum[r][t] = mma(u[t], v[r], sum[r][t]);
            }
    }
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U at = first + t * 16 + hi * 8 + e;
            if (at >= count) continue;
#pragma unroll
            for (U r = 0; r < R; ++r) {
                const U row = row0 + r * 16 + c;
                if (row < rows) emit(at, row, settle(sum[r][t][e] * OUT));
            }
        }
}
// `direct` slots of one matrix, or run Y of a list when it is zero.
__device__ __forceinline__ Run run_at(const B *&w, const U *&slots, U direct, bool down) {
    Run run{w, w, 256 * blockIdx.y, 0};
    if (direct) run.count = min(256u, direct - run.offset);
    else {
        run = reinterpret_cast<const Run *>(w)[blockIdx.y];
        w = down ? run.down : run.up;
    }
    slots += run.offset;
    return run;
}
}
// Hidden rows follow the slot list from `base` on, in a buffer of `room` rows.
template<U Kind>
__device__ __forceinline__ void nano_run_up(const unsigned char *w, const _Float16 *x, const U *slots, _Float16 *out, U cols, U rows, U top,
                       U tokens, U room, U base, U direct, U clamp) {
    const p16::Run run = p16::run_at(w, slots, direct, false);
    const float c = __uint_as_float(clamp);
    p16::run_slots<Kind, 4, 768>(w, x, rows, cols, tokens, run.count, [&](U i) { return slots[i] / top; }, [&](U i, U row, float v) {
        v = v > 0.f ? (c > 0.f ? c * tanhf(v / c) : v) : v < 0.f ? 0.f : v * 0.f;
        out[(size_t(row / 16) * room + run.offset - base + i) * 16 + row % 16] = p16::settle(_Float16(v * v * p16::XS));
    });
}
template<U Kind>
__device__ __forceinline__ void nano_run_down(const unsigned char *w, const _Float16 *x, const U *slots, float *out, U cols, U rows, U room,
                         U base, U direct) {
    const p16::Run run = p16::run_at(w, slots, direct, true);
    p16::run_slots<Kind, 1, 4096>(w, x, rows, cols, room, run.count, [&](U i) { return run.offset - base + i; },
                   [&](U i, U row, float v) { out[size_t(slots[i]) * rows + row] = v; });
}

#define NANO_RUN(suffix, kind) \
KERNEL void p16_run_up##suffix(const unsigned char *w, const _Float16 *x, const U *slots, _Float16 *out, \
                               U cols, U rows, U top, U tokens, U room, U base, U direct, U clamp) { \
    nano_run_up<kind>(w, x, slots, out, cols, rows, top, tokens, room, base, direct, clamp); \
} \
KERNEL void p16_run_down##suffix(const unsigned char *w, const _Float16 *x, const U *slots, float *out, \
                                 U cols, U rows, U room, U base, U direct) { \
    nano_run_down<kind>(w, x, slots, out, cols, rows, room, base, direct); \
}
NANO_RUN(_f32, 0) NANO_RUN(_f16, 1) NANO_RUN(_bf16, 2) NANO_RUN(_q8, 3)
NANO_RUN(_q4, 4) NANO_RUN(_q5, 5) NANO_RUN(_q6, 6) NANO_RUN(_iq4, 7)
NANO_RUN(_nl, 8) NANO_RUN(_q8k, 9) NANO_RUN(_iq3xxs, 10) NANO_RUN(_iq2s, 11)
NANO_RUN(_iq3, 12) NANO_RUN(_q4_0, 13) NANO_RUN(_q4_1, 14) NANO_RUN(_q5_0, 15)
NANO_RUN(_q5_1, 16) NANO_RUN(_q2, 17) NANO_RUN(_q3, 18) NANO_RUN(, 19)
NANO_RUN(_iq2xxs, 20) NANO_RUN(_iq2xs, 21) NANO_RUN(_iq1s, 22) NANO_RUN(_iq1m, 23)
NANO_RUN(_nvfp4, 24) NANO_RUN(_q1_0, 25) NANO_RUN(_q2_0, 26) NANO_RUN(_tq1_0, 27) NANO_RUN(_tq2_0, 28)
#undef NANO_RUN
