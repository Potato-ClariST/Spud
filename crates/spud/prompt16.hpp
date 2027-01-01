#pragma once
// Prompt products with FP16 operands on the matrix units.
//
// The Q8_1 kernels turn an integer into FP32 after every 32 columns, which
// costs as much as the products themselves. FP16 activations need no such step,
// and they keep more of the input. Two memory rules carry the speed:
//  * Operands are stored as the 16 x 16 tiles that one wave loads: 16 columns
//    of every token, then the next 16 columns. Token rows would sit a power of
//    two apart and evict each other from the first cache.
//  * Decoded weights go to shared memory in the same tiles. Row-major rows
//    would meet in the same memory banks.
// Activations carry the factor 1/16 and weights 256, which keeps both clear of
// FP16 overflow and subnormals. Accumulation is FP32.
#include "wave.hpp"
#include <type_traits>

namespace p16 {
using B = unsigned char;
using H = _Float16;
using H2 = _Float16 __attribute__((ext_vector_type(2)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
using C8 = signed char __attribute__((ext_vector_type(8)));
using I4 = int __attribute__((ext_vector_type(4), aligned(2)));
using I2 = int __attribute__((ext_vector_type(2), aligned(2)));
using I1 = int __attribute__((aligned(2)));
// Routed pairs pick scattered tokens. Their operand keeps 64 columns, a cache
// line, of each token together.
constexpr U PAIR_SPAN = 64;
// Weights carry WS. The scale of a block, its minimum and each weight are
// rounded to FP16 with that factor, so any of them near 256 or above can
// overflow. The products are NaN then, see settle(). The largest scale times
// code in the two published Qwen4 packs is 14.5.
constexpr float XS = 1.f / 16, WS = 256.f, OUT = 1.f / 16;
// F32 here means a plane of BF16 values, such as the expert router.
enum Enc : U { Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F32 };

// Finite values pass unchanged. An infinite one becomes NaN, because a sigmoid
// or softmax would turn it into a plausible number. A NaN reaches the router
// or the logits, which end the request with an error.
template<class V>
__device__ __forceinline__ V settle(V v) { return v + v * V(0); }

__device__ __forceinline__ F8 mma(H8 a, H8 b, F8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ U perm(U hi, U lo, U sel) { return __builtin_amdgcn_perm(hi, lo, sel); }
__device__ __forceinline__ H2 both(float v) { return H2{H(v), H(v)}; }
__device__ __forceinline__ float half_at(const B *p) { return float(*reinterpret_cast<const H *>(p)); }

constexpr U block_bytes(U enc) {
    return enc == Q8_0 ? 34 : enc == Q4_K ? 144 : enc == Q5_K ? 176 : enc == Q6_K ? 210 : 136;
}
__host__ __device__ constexpr size_t row_bytes(U enc, U cols) {
    return enc == F32 ? size_t(cols) * 4 : size_t(cols / (enc == Q8_0 ? 32 : 256)) * block_bytes(enc);
}

// Four codes, one per byte, as BASE + code in FP16. BASE is the power of two
// whose spacing puts the code right below the leading one. Subtract BASE before
// scaling, which is exact. Folded into the offset, its rounding would dominate
// the error of small codes, and it can overflow where every weight is finite.
template<U SHIFT, U BASE>
__device__ __forceinline__ void widen(U codes, H2 &a, H2 &b) {
    a = __builtin_bit_cast(H2, (perm(0, codes, 0x0c010c00u) << SHIFT) | BASE);
    b = __builtin_bit_cast(H2, (perm(0, codes, 0x0c030c02u) << SHIFT) | BASE);
}

// One byte permute per pair gives 1024 + code in FP16. Subtracting
// 1024 and the format's zero point is exact for all byte values.
__device__ __forceinline__ void byte_pairs(U codes, H2 *out) {
    out[0] = __builtin_bit_cast(H2, perm(0x64u, codes, 0x04010400u));
    out[1] = __builtin_bit_cast(H2, perm(0x64u, codes, 0x04030402u));
}

__device__ __forceinline__ U iq4_table(U x) {
    // Values plus 128, so that every entry is a positive byte. Bit 3 of each
    // index picks between the two halves of the table.
    constexpr U T0 = 0x3f2d1801u, T1 = 0x766a5d4fu, T2 = 0xa6998d81u, T3 = 0xf1d9c5b5u;
    const U at = x & 0x07070707u;
    return perm(perm(T3, T2, at), perm(T1, T0, at), ((x >> 1) & 0x04040404u) | 0x03020100u);
}

// Eight columns, 32 g + 8 part on, for every group g of 32 in SEG columns of
// one matrix row. `fetch` only issues loads, so they can overlap the products.
template<U ENC, U SEG>
struct Unit {
    static constexpr U GROUPS = SEG / 32;
    I4 head;
    I2 q[ENC == Q6_K || ENC == IQ4_XS ? GROUPS : GROUPS / 2], top[ENC == Q6_K ? GROUPS / 4 : 1], extra[GROUPS / 4];
    H2 s[8], c[8];

    __device__ __forceinline__ void fetch(const B *p, U part, U first) {
        if constexpr (ENC == Q4_K || ENC == Q5_K) {
            if (!first) head = *reinterpret_cast<const I4 *>(p);
            if constexpr (ENC == Q5_K) top[0] = *reinterpret_cast<const I2 *>(p + 16 + 8 * part);
#pragma unroll
            for (U g = 0; g < GROUPS; g += 2)
                q[g / 2] = *reinterpret_cast<const I2 *>(p + (ENC == Q4_K ? 16 : 48) + 16 * (first + g) + 8 * part);
        } else if constexpr (ENC == Q6_K) {
            head[0] = *reinterpret_cast<const unsigned short *>(p + 208);
#pragma unroll
            for (U h = 0; h < GROUPS / 4; ++h) {
                const U at = first / 4 + h;
                q[2 * h] = *reinterpret_cast<const I2 *>(p + 64 * at + 8 * part);
                q[2 * h + 1] = *reinterpret_cast<const I2 *>(p + 64 * at + 32 + 8 * part);
                top[h] = *reinterpret_cast<const I2 *>(p + 128 + 32 * at + 8 * part);
                extra[h] = *reinterpret_cast<const I2 *>(p + 192 + 8 * at);
            }
        } else {
            if (!first) head.lo = *reinterpret_cast<const I2 *>(p);
#pragma unroll
            for (U g = 0; g < GROUPS; ++g) q[g] = *reinterpret_cast<const I2 *>(p + 8 + 16 * (first + g) + 8 * (part % 2));
        }
    }

    // Once per 256 columns. Q4_K and Q5_K values are s * code - m.
    __device__ __forceinline__ void scales() {
        const H2 dd = __builtin_bit_cast(H2, int(head[0]));
        const float d = float(dd[0]) * WS;
        if constexpr (ENC == Q4_K || ENC == Q5_K) {
            const float dm = float(dd[1]) * WS;
            const U u0 = head[1], u1 = head[2], u2 = head[3];
            const U a[2] = {u0 & 0x3f3f3f3fu, (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u)};
            const U m[2] = {u1 & 0x3f3f3f3fu, ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u)};
#pragma unroll
            for (U g = 0; g < 8; ++g) {
                const float sg = d * float((a[g / 4] >> 8 * (g % 4)) & 255u);
                const float mg = dm * float((m[g / 4] >> 8 * (g % 4)) & 255u);
                s[g] = both(sg);
                c[g] = both(-mg);
            }
        } else if constexpr (ENC == IQ4_XS) {
            const U hi = U(head[0]) >> 16, lo = head[1];
#pragma unroll
            for (U g = 0; g < 8; ++g)
                s[g] = both(d * (float(((lo >> 4 * g) & 15u) | (((hi >> 2 * g) & 3u) << 4)) - 32.f));
        }
    }

    __device__ __forceinline__ H8 columns(U part, U first, U g) const {
        H2 v[4];
        if constexpr (ENC == Q4_K || ENC == Q5_K) {
#pragma unroll
            for (U i = 0; i < 2; ++i) {
                U code = (U(q[g / 2][i]) >> 4 * (g % 2)) & 0x0f0f0f0fu;
                if constexpr (ENC == Q5_K) code |= ((U(top[0][i]) >> (first + g)) & 0x01010101u) << 4;
                byte_pairs(code, &v[2 * i]);
            }
            const H2 ss = s[first + g], cc = c[first + g], base = both(1024.f);
#pragma unroll
            for (U i = 0; i < 4; ++i) v[i] = __builtin_elementwise_fma(v[i] - base, ss, cc);
        } else if constexpr (ENC == Q6_K) {
            const U h = g / 4, k = g % 4, at = 2 * k + part / 2;
            const float d = float(__builtin_bit_cast(H2, int(head[0]))[0]) * WS;
            const H2 ss = both(d * float(int(U(extra[h][at / 4]) << (24 - 8 * (at % 4))) >> 24));
#pragma unroll
            for (U i = 0; i < 2; ++i) {
                const U code = ((U(q[2 * h + k % 2][i]) >> 4 * (k / 2)) & 0x0f0f0f0fu) | (((U(top[h][i]) >> 2 * k) & 0x03030303u) << 4);
                widen<4, 0x54005400u>(code, v[2 * i], v[2 * i + 1]);
            }
#pragma unroll
            for (U i = 0; i < 4; ++i) v[i] = (v[i] - H2{96, 96}) * ss;
        } else {
            const H2 ss = s[first + g];
#pragma unroll
            for (U i = 0; i < 2; ++i)
                byte_pairs(iq4_table((U(q[g][i]) >> 4 * (part / 2)) & 0x0f0f0f0fu), &v[2 * i]);
#pragma unroll
            for (U i = 0; i < 4; ++i) v[i] = (v[i] - H2{1152, 1152}) * ss;
        }
        return __builtin_bit_cast(H8, v);
    }
};

// Weights of ROWS rows and SEG columns, decoded by THREADS threads.
template<U ENC, U ROWS, U SEG, U THREADS>
struct Decoder {
    static constexpr U UNITS = ENC == F32 ? ROWS * SEG / 16 : ENC == Q8_0 ? ROWS * SEG / 32 : ROWS * 4, MINE = UNITS / THREADS;
    static_assert(MINE > 0 && MINE * THREADS == UNITS && 256 % SEG == 0);
    __host__ __device__ static constexpr size_t row_bytes(U cols) { return p16::row_bytes(ENC, cols); }
    struct Q8 { I4 q[2]; H d; };
    struct Plane { F4 v[4]; };
    std::conditional_t<ENC == F32, Plane, std::conditional_t<ENC == Q8_0, Q8, Unit<ENC, SEG>>> unit[MINE];

    __device__ __forceinline__ void fetch(const B *data, size_t stride, U row0, U rows, U col, U tid) {
#pragma unroll
        for (U i = 0; i < MINE; ++i) {
            const U id = i * THREADS + tid;
            if constexpr (ENC == F32) {
                const F4 *p = reinterpret_cast<const F4 *>(data + min(row0 + id / (SEG / 16), rows - 1) * stride) + col / 4 + id % (SEG / 16) * 4;
#pragma unroll
                for (U e = 0; e < 4; ++e) unit[i].v[e] = p[e];
            } else if constexpr (ENC == Q8_0) {
                const U row = id / (SEG / 32), b = id % (SEG / 32);
                const B *p = data + min(row0 + row, rows - 1) * stride + size_t(col / 32 + b) * 34;
                unit[i].d = *reinterpret_cast<const H *>(p);
                unit[i].q[0] = reinterpret_cast<const I4 *>(p + 2)[0];
                unit[i].q[1] = reinterpret_cast<const I4 *>(p + 2)[1];
            } else {
                const B *p = data + min(row0 + id / 4, rows - 1) * stride + size_t(col / 256) * block_bytes(ENC);
                unit[i].fetch(p, id % 4, col % 256 / 32);
            }
        }
    }

    __device__ __forceinline__ void decode(U col, U tid, H (&tile)[SEG / 16][ROWS][16]) {
#pragma unroll
        for (U i = 0; i < MINE; ++i) {
            const U id = i * THREADS + tid;
            if constexpr (ENC == F32) {
#pragma unroll
                for (U h = 0; h < 2; ++h) {
                    F8 v;
                    v.lo = unit[i].v[2 * h];
                    v.hi = unit[i].v[2 * h + 1];
                    *reinterpret_cast<H8 *>(&tile[id % (SEG / 16)][id / (SEG / 16)][8 * h]) = __builtin_convertvector(v * WS, H8);
                }
            } else if constexpr (ENC == Q8_0) {
                const U row = id / (SEG / 32), b = id % (SEG / 32);
                const H d = unit[i].d * H(WS);
#pragma unroll
                for (U h = 0; h < 4; ++h) {
                    H8 &dst = *reinterpret_cast<H8 *>(&tile[2 * b + h / 2][row][8 * (h % 2)]);
                    if constexpr (SEG == 128 && THREADS == 256) {
                        // Bias each signed byte by 128 before widening.
                        H2 p[4];
#pragma unroll
                        for (U j = 0; j < 2; ++j) {
                            const U z = U(unit[i].q[h / 2][h % 2 * 2 + j]) ^ 0x80808080u;
                            byte_pairs(z, &p[2 * j]);
                        }
#pragma unroll
                        for (U j = 0; j < 4; ++j) p[j] = (p[j] - H2{1152,1152}) * H2{d,d};
                        dst = __builtin_bit_cast(H8, p);
                    } else {
                        const int pair[2] = {unit[i].q[h / 2][h % 2 * 2], unit[i].q[h / 2][h % 2 * 2 + 1]};
                        dst = __builtin_convertvector(__builtin_bit_cast(C8, pair), H8) * d;
                    }
                }
            } else {
                const U row = id / 4, part = id % 4;
                if (col % 256 == 0) unit[i].scales();
#pragma unroll
                for (U n = 0; n < 256 / SEG; ++n)
                    if (n == col % 256 / SEG)
#pragma unroll
                        for (U g = 0; g < SEG / 32; ++g)
                            *reinterpret_cast<H8 *>(&tile[2 * g + part / 2][row][8 * (part % 2)]) =
                                unit[i].columns(part, n * SEG / 32, g);
            }
        }
    }
};

// 16 R rows and 16 T WAVES tokens per group, from row `row0` on.
template<class Decoder, U R, U T, U WAVES, U SEG, bool Full = false>
__device__ __forceinline__ void dense(const B *__restrict__ data, const H *__restrict__ x, float *__restrict__ out,
                                      U rows, U cols, U count, U row0, U token_base = 0) {
    constexpr U ROWS = 16 * R, THREADS = 32 * WAVES;
    // Two half-width Q8 panels fit in the original LDS reservation.
    // The next barrier publishes one panel and retires the other.
    constexpr bool staged = Full && SEG == 128;
    __shared__ __align__(16) H tile[staged ? 2 : 1][SEG / 16][ROWS][16];
    const U tid = threadIdx.x, wave = tid / 32, c = tid % 16, hi = tid % 32 / 16;
    row0 += blockIdx.x * ROWS;
    const U tok0 = token_base + (blockIdx.y * WAVES + wave) * 16 * T;
    const size_t stride = Decoder::row_bytes(cols);
    const H *a[T];
#pragma unroll
    for (U t = 0; t < T; ++t) {
        const U tok = tok0 + t * 16 + c;
        a[t] = x + size_t(Full ? tok : min(tok, count - 1)) * 16 + 8 * hi;
    }
    F8 sum[R][T] = {};
    Decoder decoder;
    decoder.fetch(data, stride, row0, rows, 0, tid);
    if constexpr (staged) decoder.decode(0, tid, tile[0]);
#pragma unroll 1
    for (U j = 0; j < cols; j += SEG) {
        const U at = staged ? (j / SEG) & 1u : 0u;
        if constexpr (!staged) decoder.decode(j, tid, tile[0]);
        __syncthreads();
        if (j + SEG < cols) decoder.fetch(data, stride, row0, rows, j + SEG, tid);
        if (Full || tok0 < count)
#pragma unroll 2
            for (U k = 0; k < SEG / 16; ++k) {
                H8 v[R], u[T];
                const size_t part = size_t(j / 16 + k) * count * 16;
#pragma unroll
                for (U t = 0; t < T; ++t) u[t] = *reinterpret_cast<const H8 *>(a[t] + part);
#pragma unroll
                for (U r = 0; r < R; ++r) v[r] = *reinterpret_cast<const H8 *>(&tile[at][k][r * 16 + c][8 * hi]);
#pragma unroll
                for (U r = 0; r < R; ++r)
#pragma unroll
                    for (U t = 0; t < T; ++t) sum[r][t] = mma(u[t], v[r], sum[r][t]);
            }
        if constexpr (staged) {
            if (j + SEG < cols) decoder.decode(j + SEG, tid, tile[at ^ 1]);
        } else {
            __syncthreads();
        }
    }
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U tok = tok0 + t * 16 + hi * 8 + e;
            if (!Full && tok >= count) continue;
#pragma unroll
            for (U r = 0; r < R; ++r) {
                const U row = row0 + r * 16 + c;
                if (Full || row < rows) out[size_t(tok) * rows + row] = settle(sum[r][t][e] * OUT);
            }
        }
}

// Eight waves per group. Each wave reads 256 neighbouring values of one row.
template<U SPAN, class V>
__device__ __forceinline__ void store(H *__restrict__ out, U cols, U count, V &&value) {
    const U part = blockIdx.x * 8 + threadIdx.x / 32, per = cols / 256, row = part / per;
    const U col = part % per * 256 + threadIdx.x % 32 * 8;
    if (row >= count) return;
    const F8 v = value(row, col);
    *reinterpret_cast<H8 *>(out + (size_t(col / SPAN) * count + row) * SPAN + col % SPAN) = __builtin_convertvector(v * XS, H8);
}
__device__ __forceinline__ F8 load8(const float *p) {
    F8 v;
    v.lo = reinterpret_cast<const F4 *>(p)[0];
    v.hi = reinterpret_cast<const F4 *>(p)[1];
    return v;
}
}
