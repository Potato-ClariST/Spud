#pragma once
// L0 only. Include after prompt_hc.hip. Keep the production ABI, the
// 2,048-column RMS reduction tree and the D4 (n+64)-row panel layout.
namespace normx {

// Correct a rounded multiply by 1/127 with its exact residual. For
// normal a/127, the residual is within a few ulps of a and the nearest
// binary32 midpoint is at least 1/254 ulp from the exact quotient (127
// is odd). The correction error is much smaller. Subnormal quotients
// always encode as half zero. Infinite peaks still write +infinity.
__device__ __forceinline__ float d4_scale(float a) {
    constexpr float r = 1.f / 127.f;
    const float y = __fmul_rn(a, r);
    const float e = __fmaf_rn(-127.f, y, a);
    return isfinite(a) ? float((_Float16)__fmaf_rn(e, r, y)) : a;
}

// In D4 there is no sum to write. Treat any non-finite operand as an
// infinite peak, just as pack_eight does. Positive floats sort by bits.
template<bool Corrected = false, int N>
__device__ __forceinline__ void pack(const float (&v)[N], block_q8_1 *q, U stride,
                                     U b, U col) {
    static_assert(N == 4 || N == 8);
    U peak = 0;
#pragma unroll
    for (U e = 0; e < N; ++e) peak = max(peak, __float_as_uint(v[e]) & 0x7fffffffu);
    peak = max(peak, wave_partner<1>(peak));
    peak = max(peak, wave_partner<2>(peak));
    if constexpr (N == 4) peak = max(peak, wave_partner<4>(peak));
    const float a = __uint_as_float(min(peak, 0x7f800000u));
    const bool live = peak > 0 && peak < 0x7f800000u;
    const float inv = live ? 127.f / a : 0.f;
    U bytes[N / 4] = {};
#pragma unroll
    for (U e = 0; e < N; ++e) {
        const int code = live ? int(nearbyintf(v[e] * inv)) : 0;
        bytes[e / 4] |= U(uint8_t(code)) << (8 * (e % 4));
    }
    auto &dst = reinterpret_cast<block_q8_1_mmq *>(q)[(b % 4 * 16 + col / 128) * stride + b / 4];
    __builtin_memcpy(dst.qs + col % 128, bytes, N);
    if (col % 32 == 0)
        dst.d4[col / 32 % 4] = Corrected ? d4_scale(a) : float((_Float16)(a / 127.f));
}

// Injection and stream writes must address exactly the same float4.
template<bool Coalesced>
__device__ __forceinline__ U input_col(U t, U h) {
    return Coalesced ? t + h * 256 : 2 * t + h;
}

// C streams share the same barriers. A pair is either two streams of
// one token (reuse the injected values) or one stream of two tokens
// (reuse the gain). Only the last unpaired token takes the C=1 path.
template<int C, bool Tokens, bool Coalesced = false>
__device__ __forceinline__ void contiguous(float *streams, const float *code, const float *values,
        const float *gain, float *scales, block_q8_1 *q, U width, U stride, U base,
        float4 (*saved)[512], float (*sums)[8]) {
    const U t = threadIdx.x, lane = t % 32;
    float4 x[C][2], g[Tokens ? 1 : C][2], add[Tokens ? C : 1][2];
#pragma unroll
    for (U j = 0; j < (Tokens ? 1 : C); ++j)
#pragma unroll
        for (U h = 0; h < 2; ++h)
            g[j][h] = reinterpret_cast<const float4 *>(gain + (base + j) % 4 * 2048)[2 * t + h];
    if (code) {
#pragma unroll
        for (U j = 0; j < (Tokens ? C : 1); ++j)
#pragma unroll
            for (U h = 0; h < 2; ++h)
                add[j][h] = reinterpret_cast<const float4 *>(values + (base / 4 + j) * 2048)
                            [input_col<Coalesced>(t, h)];
    }
#pragma unroll
    for (U j = 0; j < C; ++j) {
        const U b = base + j * (Tokens ? 4 : 1);
        auto *row = reinterpret_cast<float4 *>(streams + b * 2048);
        const float c = code ? code[(b / 4) * 260 + 256 + b % 4] : 0.f;
#pragma unroll
        for (U h = 0; h < 2; ++h) {
            const U at = input_col<Coalesced>(t, h);
            float4 v = row[at];
            if (code) {
                v += c * add[Tokens ? j : 0][h];
                row[at] = v;
            }
            saved[j][at] = x[j][h] = v;
        }
    }
    __syncthreads();
#pragma unroll
    for (U j = 0; j < C; ++j) {
        float ss = 0.f;
#pragma unroll
        for (U i = 0; i < 8; ++i) {
            const float y = reinterpret_cast<const float *>(saved[j])[t + i * 256];
            ss = __fmaf_rn(y, y, ss);
        }
        const float z = wave_sum(ss);
        if (!lane) sums[j][t / 32] = z;
    }
    // Separate slots per stream. No second barrier is needed after the
    // read since the workgroup never reuses these slots.
    __syncthreads();
#pragma unroll
    for (U j = 0; j < C; ++j) {
        const U b = base + j * (Tokens ? 4 : 1);
        const float ss = wave_sum(lane < 8 ? sums[j][lane] : 0.f);
        const float r = 1.f / sqrtf(ss / (Coalesced ? 2048.f : float(width)) + 1.e-6f);
        if (!t) scales[b] = r;
        float v[8];
#pragma unroll
        for (U h = 0; h < 2; ++h) {
            const auto a = Coalesced ? saved[j][2 * t + h] : x[j][h], m = g[Tokens ? 0 : j][h];
            v[4 * h] = a.x * (r * m.x);
            v[4 * h + 1] = a.y * (r * m.y);
            v[4 * h + 2] = a.z * (r * m.z);
            v[4 * h + 3] = a.w * (r * m.w);
        }
        pack<Coalesced>(v, q, stride, b, t * 8);
    }
}

// One or two consecutive columns per lane. Deposit the post-injection
// values and the partial RMS totals before the same barrier. Reading the
// tile back in groups of eight preserves the lower D4 packing cost.
template<int C>
__device__ __forceinline__ void stripes(float *streams, const float *code, const float *values,
        const float *gain, float *scales, block_q8_1 *q, U stride) {
    static_assert(C == 1 || C == 2);
    __shared__ __align__(16) float saved[C][2048];
    __shared__ float sums[C][8];
    constexpr U T = 256 / C;
    const U t = threadIdx.x % T, lane = t % 32, stream = threadIdx.x / T;
    const U b = blockIdx.x * C + stream;
    const float c = code ? code[b / 4 * 260 + 256 + b % 4] : 0.f;
    float ss[C] = {};
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U at = t * C + 256 * i;
        float v[C];
        __builtin_memcpy(v, streams + b * 2048 + at, sizeof(v));
        if (code) {
            float add[C];
            __builtin_memcpy(add, values + b / 4 * 2048 + at, sizeof(add));
#pragma unroll
            for (U j = 0; j < C; ++j) v[j] = __fmaf_rn(c, add[j], v[j]);
            __builtin_memcpy(streams + b * 2048 + at, v, sizeof(v));
        }
        __builtin_memcpy(&saved[stream][at], v, sizeof(v));
#pragma unroll
        for (U j = 0; j < C; ++j) ss[j] = __fmaf_rn(v[j], v[j], ss[j]);
    }
    float z;
    if constexpr (C == 1) z = wave_sum(ss[0]);
    else z = half_wave_sum(ss[0]) + half_wave_sum(ss[1]);
    if (!(t % (32 / C))) sums[stream][t / (32 / C)] = z;
    __syncthreads();
    const float sum = wave_sum(lane < 8 ? sums[stream][lane] : 0.f);
    const float r = 1.f / sqrtf(sum / 2048.f + 1.e-6f);
    if (!t) scales[b] = r;
#pragma unroll
    for (U j = 0; j < C; ++j) {
        const U col = (t + j * T) * 8;
        float v[8], g[8];
        __builtin_memcpy(v, &saved[stream][col], sizeof(v));
        __builtin_memcpy(g, gain + b % 4 * 2048 + col, sizeof(g));
#pragma unroll
        for (U e = 0; e < 8; ++e) v[e] *= r * g[e];
        pack<true>(v, q, stride, b, col);
    }
}
} // namespace normx

#define NORMX_ARGS float *streams, const float *code, const float *values, \
                   const float *gain, float *scales, block_q8_1 *q, U width, U, U stride
#define NORMX_IN streams, code, values, gain, scales, q, width, stride

KERNEL __launch_bounds__(256) void normx_stream(NORMX_ARGS) {
    __shared__ float4 saved[1][512];
    __shared__ float sums[1][8];
    normx::contiguous<1, false>(NORMX_IN, blockIdx.x, saved, sums);
}

KERNEL __launch_bounds__(256) void normx_pair(NORMX_ARGS) {
    __shared__ float4 saved[2][512];
    __shared__ float sums[2][8];
    normx::contiguous<2, false>(NORMX_IN, 2 * blockIdx.x, saved, sums);
}

KERNEL __launch_bounds__(256) void normx_reuse(NORMX_ARGS) {
    __shared__ float4 saved[2][512];
    __shared__ float sums[2][8];
    const U b = blockIdx.x / 4 * 8 + blockIdx.x % 4;
    if (b / 4 + 1 < stride - 64)
        normx::contiguous<2, true>(NORMX_IN, b, saved, sums);
    else
        normx::contiguous<1, true>(NORMX_IN, b, saved, sums);
}

KERNEL __launch_bounds__(256) void normx_coal(NORMX_ARGS) {
    __shared__ float4 saved[1][512];
    __shared__ float sums[1][8];
    normx::contiguous<1, false, true>(NORMX_IN, blockIdx.x, saved, sums);
}

// Keep neighbouring D4 writes and gain reads close together for eight
// tokens. Leave any partial group in its original token-major order.
KERNEL __launch_bounds__(256) void normx_order(NORMX_ARGS) {
    __shared__ float4 saved[1][512];
    __shared__ float sums[1][8];
    const U i = blockIdx.x, start = i / 32 * 32;
    const U b = start + 32 <= gridDim.x ? start + i % 8 * 4 + i % 32 / 8 : i;
    normx::contiguous<1, false, true>(NORMX_IN, b, saved, sums);
}

KERNEL __launch_bounds__(256) void normx_once(NORMX_ARGS) {
    normx::stripes<1>(streams, code, values, gain, scales, q, stride);
}

KERNEL __launch_bounds__(256) void normx_zip(NORMX_ARGS) {
    normx::stripes<2>(streams, code, values, gain, scales, q, stride);
}

// Across each 256-column stripe a lane owns eight consecutive columns.
// Four lanes now implement one old wave. The last three XOR exchanges
// combine the eight nonnegative wave totals without LDS or a barrier.
KERNEL __launch_bounds__(256) void normx_wave(NORMX_ARGS) {
    const U lane = threadIdx.x % 32, b = blockIdx.x * 8 + threadIdx.x / 32;
    if (b / 4 >= stride - 64) return;
    const float c = code ? code[b / 4 * 260 + 256 + b % 4] : 0.f;
    float x[8][8], ss[8] = {};
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U col = lane * 8 + i * 256;
        auto *row = streams + b * 2048 + col;
        __builtin_memcpy(x[i], row, sizeof(x[i]));
        if (code) {
            float add[8];
            __builtin_memcpy(add, values + b / 4 * 2048 + col, sizeof(add));
#pragma unroll
            for (U e = 0; e < 8; ++e) x[i][e] = __fmaf_rn(c, add[e], x[i][e]);
            __builtin_memcpy(row, x[i], sizeof(x[i]));
        }
#pragma unroll
        for (U e = 0; e < 8; ++e) ss[e] = __fmaf_rn(x[i][e], x[i][e], ss[e]);
    }
#pragma unroll
    for (U e = 0; e < 8; ++e) {
        ss[e] += __uint_as_float(wave_partner<2>(__float_as_uint(ss[e])));
        ss[e] += __uint_as_float(wave_partner<1>(__float_as_uint(ss[e])));
    }
    float z = ((ss[0] + ss[4]) + (ss[2] + ss[6])) + ((ss[1] + ss[5]) + (ss[3] + ss[7]));
    z += __uint_as_float(wave_partner<16>(__float_as_uint(z)));
    z += __uint_as_float(wave_partner<8>(__float_as_uint(z)));
    z += __uint_as_float(wave_partner<4>(__float_as_uint(z)));
    const float r = 1.f / sqrtf(z / 2048.f + 1.e-6f);
    if (!lane) scales[b] = r;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U col = lane * 8 + i * 256;
        float g[8];
        __builtin_memcpy(g, gain + b % 4 * 2048 + col, sizeof(g));
#pragma unroll
        for (U e = 0; e < 8; ++e) x[i][e] *= r * g[e];
        normx::pack<true>(x[i], q, stride, b, col);
    }
}

// Four streams per workgroup. Lane t owns the four consecutive columns
// 4*t+[0,3] of each 256-column stripe. The old XOR16/8/4 steps become
// XOR4/2/1, then the old XOR2/1 steps are local to the lane. Each group
// of eight lanes emits exactly one of the original eight wave totals.
KERNEL __launch_bounds__(256) void normx_quad(NORMX_ARGS) {
    __shared__ float sums[4][8];
    const U t = threadIdx.x % 64, lane = t % 32, s = threadIdx.x / 64;
    const U b = blockIdx.x * 4 + s;
    auto *row = reinterpret_cast<float4 *>(streams + b * 2048);
    const float c = code ? code[blockIdx.x * 260 + 256 + s] : 0.f;
    float4 x[8];
    float ss[4] = {};
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U at = t + i * 64;
        float4 v = row[at];
        if (code) {
            v += c * reinterpret_cast<const float4 *>(values + blockIdx.x * 2048)[at];
            row[at] = v;
        }
        x[i] = v;
        ss[0] = __fmaf_rn(v.x, v.x, ss[0]);
        ss[1] = __fmaf_rn(v.y, v.y, ss[1]);
        ss[2] = __fmaf_rn(v.z, v.z, ss[2]);
        ss[3] = __fmaf_rn(v.w, v.w, ss[3]);
    }
#pragma unroll
    for (U h = 0; h < 4; ++h) {
        ss[h] += __uint_as_float(wave_partner<4>(__float_as_uint(ss[h])));
        ss[h] += __uint_as_float(wave_partner<2>(__float_as_uint(ss[h])));
        ss[h] += __uint_as_float(wave_partner<1>(__float_as_uint(ss[h])));
    }
    if (!(t % 8)) sums[s][t / 8] = (ss[0] + ss[2]) + (ss[1] + ss[3]);
    __syncthreads();
    const float total = wave_sum(lane < 8 ? sums[s][lane] : 0.f);
    const float r = 1.f / sqrtf(total / width + 1.e-6f);
    if (!t) scales[b] = r;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U at = t + i * 64;
        const float4 g = reinterpret_cast<const float4 *>(gain + s * 2048)[at];
        float v[4] = {x[i].x * (r * g.x), x[i].y * (r * g.y),
                      x[i].z * (r * g.z), x[i].w * (r * g.w)};
        normx::pack(v, q, stride, b, at * 4);
    }
}
#undef NORMX_IN
#undef NORMX_ARGS

namespace hcx {
using prompt_hc::I2;
using prompt_hc::I8;
using p16::F4;
using p16::F8;

template<class T>
__device__ __forceinline__ T load(const void *p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// Both K16 fragments of the same (stream, column, half) go in distinct
// planes. Consecutive WMMA lanes read consecutive I2 values. Four extra
// slots per K32 group stagger the cooperative writes across LDS banks.
struct Tile {
    I2 w[8][260];
    float d[8][68];

    __device__ __forceinline__ void stage(const block_q8_0 *data) {
        const U t = threadIdx.x;
#pragma unroll
        for (U j = 0; j < 2; ++j) {
            const U r = t / 8 + j * 32, k = t % 8;
            const auto &b = data[(blockIdx.x * 16 + r % 16 + r / 16 * 2048) * 8 + k];
            d[k][r] = __half2float(b.d);
#pragma unroll
            for (U h = 0; h < 4; ++h)
                w[k][h / 2 * 128 + r / 16 * 32 + h % 2 * 16 + r % 16] = load<I2>(b.qs + h * 8);
        }
    }
};

// No alignment beyond that of float is required for x, gain or scales.
// A half-wave owns eight tokens. Broadcast the four RMS coefficients per
// token from one vector read instead of loading all 32 as scalars.
__device__ __forceinline__ void mix(const float *x, const float *gain, const float *scales,
        const F8 (&gates)[4], float *__restrict__ out, U first, U col, U n) {
    if (first >= n) return;
    const auto coeff = load<F4>(scales + 4 * min(first + threadIdx.x % 8, n - 1));
    const float *src = x + first * 8192 + col;
    float *dst = out + first * 2048 + col;
#pragma unroll
    for (U e = 0; e < 8; ++e) {
        if (first + e >= n) continue;
        float v = 0.f;
#pragma unroll
        for (U s = 0; s < 4; ++s) {
            const float r = __shfl(coeff[s], e, 16);
            const float a = src[e * 8192 + s * 2048] * (r * gain[s * 2048 + col]);
            v = fmaf(a, sig(gates[s][e]), v);
        }
        dst[e * 2048] = .25f * v;
    }
}

// Swapping the WMMA operands gives a lane one token and eight consecutive
// channels. Keep the original order of stream products and FMAs.
__device__ __forceinline__ void mix_cols(const float *x, const float *gain, const float *scales,
        const F8 (&gates)[4], float *out, U p, U col, U n) {
    if (p >= n) return;
    const auto coeff = load<F4>(scales + p * 4);
    F8 v = {};
#pragma unroll
    for (U s = 0; s < 4; ++s) {
        const U i = s * 2048 + col;
        const F8 a = load<F8>(x + p * 8192 + i) * (coeff[s] * load<F8>(gain + i));
#pragma unroll
        for (U e = 0; e < 8; ++e) v[e] = fmaf(a[e], sig(gates[s][e]), v[e]);
    }
    v *= .25f;
    __builtin_memcpy(out + p * 2048 + col, &v, sizeof(v));
}

enum Mode { READ, LDS, SWAP };

// A single live K group trades independent WMMA work for shorter
// lifetimes of the two operand fragments, scales and integer dots.
template<Mode M, int Groups, int Rows>
__device__ __forceinline__ void apply(const Tile &tile, const float (*factors)[Rows],
        const block_q8_1_mmq *q, const float *x, const float *gain, const float *scales,
        float *out, U n, U base, U off) {
    const U lane = threadIdx.x % 32, c = lane % 16, hi = lane / 16;
    const U first = base + off, col = blockIdx.x * 16;
    if (first >= n) return;
    F8 gates[4] = {};
#pragma unroll Groups
    for (U k = 0; k < 8; ++k) {
        const auto *panel = q + (k / 4) * (n + 64);
        const auto &act = panel[min(first + c, n - 1)];
        const auto *bytes = act.qs + 32 * (k % 4) + 8 * hi;
        const I2 a0 = load<I2>(bytes), a1 = load<I2>(bytes + 16);
        F8 scale;
        if constexpr (M == LDS) {
            scale = load<F8>(&factors[k][off + hi * 8]);
        } else if constexpr (M == READ) {
            const U p = min(first + hi * 8 + c % 8, n - 1);
            const float d = panel[p].d4[k % 4];
#pragma unroll
            for (U e = 0; e < 8; ++e) scale[e] = __shfl(d, e, 16);
        }
#pragma unroll
        for (U s = 0; s < 4; ++s) {
            const I2 b0 = tile.w[k][s * 32 + lane], b1 = tile.w[k][128 + s * 32 + lane];
            I8 dot = {};
            if constexpr (M == SWAP) {
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b0, true, a0, dot, true);
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b1, true, a1, dot, true);
                const F8 d = load<F8>(&tile.d[k][16 * s + hi * 8]);
                gates[s] += __builtin_convertvector(dot, F8) * d * act.d4[k % 4];
            } else {
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, dot, true);
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, dot, true);
                gates[s] += __builtin_convertvector(dot, F8) * tile.d[k][16 * s + c] * scale;
            }
        }
    }
    if constexpr (M == SWAP)
        mix_cols(x, gain, scales, gates, out, first + c, col + hi * 8, n);
    else
        mix(x, gain, scales, gates, out, first + hi * 8, col + c, n);
}

// A second 128-token batch can reuse the same transposed weights. Stage
// both sets of D4 factors up front to avoid a second synchronization.
template<Mode M, int Groups, int Batches>
__device__ __forceinline__ void run(const block_q8_0 *data, const block_q8_1_mmq *q,
        const float *x, const float *gain, const float *scales, float *out, U n) {
    __shared__ Tile tile;
    constexpr int Rows = M == LDS ? 128 * Batches : 1;
    __shared__ __align__(16) float factors[M == LDS ? 8 : 1][Rows];
    const U tid = threadIdx.x, base = blockIdx.y * 128 * Batches;
    if constexpr (M == LDS) {
#pragma unroll
        for (U batch = 0; batch < Batches; ++batch) {
            const U row = tid % 128 + batch * 128, panel = tid / 128;
            const auto f = load<F4>(q[panel * (n + 64) + min(base + row, n - 1)].d4);
#pragma unroll
            for (U h = 0; h < 4; ++h) factors[panel * 4 + h][row] = f[h];
        }
    }
    tile.stage(data);
    __syncthreads();
#pragma unroll 1
    for (U batch = 0; batch < Batches; ++batch)
        apply<M, Groups, Rows>(tile, factors, q, x, gain, scales, out, n, base, batch * 128 + tid / 32 * 16);
}
} // namespace hcx

#define HCX(name, mode, groups, batches) \
KERNEL __launch_bounds__(256) void name(const block_q8_0 *data, const block_q8_1_mmq *q, \
        const float *x, const float *gain, const float *scales, float *out, U n) { \
    hcx::run<hcx::mode, groups, batches>(data, q, x, gain, scales, out, n); \
}
HCX(hcx_read, READ, 2, 1)
HCX(hcx_lds, LDS, 2, 1)
HCX(hcx_swap, SWAP, 2, 1)
HCX(hcx_direct, READ, 1, 1)
HCX(hcx_compact, LDS, 1, 1)
HCX(hcx_cols, SWAP, 1, 1)
HCX(hcx_batch, LDS, 2, 2)
HCX(hcx_batch_cols, SWAP, 1, 2)
#undef HCX
