#pragma once
// Routed experts of long prompts on the matrix units. See prompt16.hpp.
#include "prompt16.hpp"
namespace p16 {
// Eight of 64 columns for every 16-wide step, from two groups of 32. `hi` is
// the lane's half of a step. All loads of the four steps go out together.
template<U ENC>
__device__ __forceinline__ void quarter(const B *p, U q, U hi, H8 (&out)[4]) {
    H2 v[4][4];
    if constexpr (ENC == Q4_K || ENC == Q5_K) {
        const I4 head = *reinterpret_cast<const I4 *>(p);
        const B *codes = p + (ENC == Q4_K ? 16 : 48) + 32 * q + 8 * hi;
        const I2 low[2] = {reinterpret_cast<const I2 *>(codes)[0], reinterpret_cast<const I2 *>(codes)[2]};
        I2 top[2] = {};
        if constexpr (ENC == Q5_K) {
            top[0] = *reinterpret_cast<const I2 *>(p + 16 + 8 * hi);
            top[1] = *reinterpret_cast<const I2 *>(p + 32 + 8 * hi);
        }
        const H2 dd = __builtin_bit_cast(H2, int(head[0]));
        const float d = float(dd[0]) * WS, dm = float(dd[1]) * WS;
        const U u0 = head[1], u1 = head[2], u2 = head[3];
        const U a = (q < 2 ? u0 & 0x3f3f3f3fu : (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u)) >> 16 * (q % 2);
        const U m = (q < 2 ? u1 & 0x3f3f3f3fu : ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u)) >> 16 * (q % 2);
#pragma unroll
        for (U g = 0; g < 2; ++g) {
            const float sg = d * float((a >> 8 * g) & 255u), mg = dm * float((m >> 8 * g) & 255u);
            const H2 ss = both(sg), cc = both(-mg), base = both(1024.f);
#pragma unroll
            for (U k = 0; k < 2; ++k)
#pragma unroll
                for (U i = 0; i < 2; ++i) {
                    U code = (U(low[k][i]) >> 4 * g) & 0x0f0f0f0fu;
                    if constexpr (ENC == Q5_K) code |= ((U(top[k][i]) >> (2 * q + g)) & 0x01010101u) << 4;
                    H2 *to = &v[2 * g + k][2 * i];
                    byte_pairs(code, to);
                    to[0] = __builtin_elementwise_fma(to[0] - base, ss, cc);
                    to[1] = __builtin_elementwise_fma(to[1] - base, ss, cc);
                }
        }
    } else if constexpr (ENC == Q6_K) {
        const U h = q / 2, n = q % 2;
        const B *codes = p + 64 * h + 8 * hi, *tops = p + 128 + 32 * h + 8 * hi;
        const I2 top[2] = {reinterpret_cast<const I2 *>(tops)[0], reinterpret_cast<const I2 *>(tops)[2]};
        const int scale = *reinterpret_cast<const I1 *>(p + 192 + 4 * q);
        const float d = half_at(p + 208) * WS;
#pragma unroll
        for (U s = 0; s < 4; ++s) {
            const I2 low = reinterpret_cast<const I2 *>(codes)[2 * s];
            const H2 ss = both(d * float(int(U(scale) << (24 - 8 * s)) >> 24));
#pragma unroll
            for (U i = 0; i < 2; ++i) {
                const U code = ((U(low[i]) >> 4 * n) & 0x0f0f0f0fu) | (((U(top[s % 2][i]) >> (4 * n + 2 * (s / 2))) & 0x03030303u) << 4);
                H2 *to = &v[s][2 * i];
                byte_pairs(code, to);
                to[0] = (to[0] - H2{1056, 1056}) * ss;
                to[1] = (to[1] - H2{1056, 1056}) * ss;
            }
        }
    } else {
        const I2 head = *reinterpret_cast<const I2 *>(p);
        const B *codes = p + 8 + 32 * q + 8 * hi;
        const float d = float(__builtin_bit_cast(H2, int(head[0]))[0]) * WS;
        const U more = U(head[0]) >> (16 + 4 * q), less = U(head[1]) >> 8 * q;
#pragma unroll
        for (U g = 0; g < 2; ++g) {
            const I2 low = reinterpret_cast<const I2 *>(codes)[2 * g];
            const float sg = d * (float(((less >> 4 * g) & 15u) | (((more >> 2 * g) & 3u) << 4)) - 32.f);
            const H2 ss = both(sg);
#pragma unroll
            for (U k = 0; k < 2; ++k)
#pragma unroll
                for (U i = 0; i < 2; ++i) {
                    H2 *to = &v[2 * g + k][2 * i];
                    byte_pairs(iq4_table((U(low[i]) >> 4 * k) & 0x0f0f0f0fu), to);
                    to[0] = (to[0] - H2{1152, 1152}) * ss;
                    to[1] = (to[1] - H2{1152, 1152}) * ss;
                }
        }
    }
#pragma unroll
    for (U k = 0; k < 4; ++k) out[k] = __builtin_bit_cast(H8, v[k]);
}

// Weights of a routed kernel. SUPER is the size of 256 columns.
template<U ENC>
struct Tuned {
    static constexpr size_t SUPER = block_bytes(ENC);
    __device__ __forceinline__ static size_t row_bytes(U cols) { return p16::row_bytes(ENC, cols); }
    __device__ __forceinline__ static void quarter(const B *p, U q, U hi, H8 (&out)[4]) { p16::quarter<ENC>(p, q, hi, out); }
};

template<class W>
constexpr bool paired_k = std::is_same_v<W, Tuned<Q4_K>> || std::is_same_v<W, Tuned<Q5_K>>;

// The routed grids use 128 threads. Tell the allocator for the two
// register-heavy K formats so it need not reserve space for 1024.
// IQ2_S and IQ3_S also share their high bits and scales across quarters.
// Keep register lifetimes within one quarter for these table decoders.
template<U T> struct Any;
template<class W>
constexpr bool shared_header = paired_k<W> || std::is_same_v<W, Any<10>> || std::is_same_v<W, Any<11>>
                            || std::is_same_v<W, Any<12>> || std::is_same_v<W, Any<20>> || std::is_same_v<W, Any<21>>;

template<class W>
constexpr int expert_threads = shared_header<W> ? 128 : 1024;

// Routed experts. A tile holds up to 64 pairs of one expert: {expert, first
// pair, pairs}. `tokens` is the stride of x, and `pairs` names each pair's
// token there. Without it the pairs are the rows of x.
// So few tokens cannot pay for decoding into shared memory, whose bandwidth
// then limits the products. One wave decodes 16 R rows for the whole tile.
template<class W, U R, class Out>
__device__ __forceinline__ void expert(const B *__restrict__ data, const H *__restrict__ x, Out *__restrict__ out,
                                       U cols, U rows, U tokens, const uint3 *__restrict__ tiles,
                                       const U *__restrict__ pairs) {
    constexpr U T = 4;
    static_assert(PAIR_SPAN == 64);
    const U lane = threadIdx.x % 32, c = lane % 16, hi = lane / 16;
    const uint3 run = tiles[blockIdx.y];
    const U row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16 * R;
    // Prefetched groups keep a tile for experts that no token chose.
    if (!run.z) return;
    const size_t stride = W::row_bytes(cols);
    data += (size_t(run.x) * rows + row0 + c) * stride;
    const H *a[T];
#pragma unroll
    for (U t = 0; t < T; ++t) {
        const U pair = run.y + min(t * 16 + c, run.z - 1), token = pairs ? pairs[pair] >> 8 : pair;
        a[t] = x + size_t(token) * PAIR_SPAN + 8 * hi;
    }
    // Resolve the quarter index inside a K superblock. Keep the generic
    // loop for other formats and the separate FP32 projections.
    constexpr int Unroll = std::is_same_v<Out, H> && (shared_header<W> || std::is_same_v<W, Tuned<Q6_K>>) ? 4 : 1;
    F8 sum[R][T] = {};
#pragma unroll Unroll
    for (U j = 0; j < cols / 64; ++j) {
        // Limit register lifetimes across quarters without a device fence.
        if constexpr (shared_header<W> && Unroll > 1) __builtin_amdgcn_sched_barrier(0);
        H8 v[R][4], u[T][4];
#pragma unroll
        for (U t = 0; t < T; ++t)
#pragma unroll
            for (U k = 0; k < 4; ++k) u[t][k] = reinterpret_cast<const H8 *>(a[t] + size_t(j) * tokens * PAIR_SPAN)[2 * k];
#pragma unroll
        for (U r = 0; r < R; ++r) W::quarter(data + r * 16 * stride + size_t(j / 4) * W::SUPER, j % 4, hi, v[r]);
#pragma unroll
        for (U k = 0; k < 4; ++k)
#pragma unroll
            for (U t = 0; t < T; ++t)
#pragma unroll
                for (U r = 0; r < R; ++r) sum[r][t] = mma(u[t][k], v[r][k], sum[r][t]);
    }
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U p = t * 16 + hi * 8 + e;
            if (p < run.z)
#pragma unroll
                for (U r = 0; r < R; ++r)
                    // FP16 rows keep the factor of an operand.
                    out[size_t(run.y + p) * rows + row0 + r * 16 + c] = settle(Out(sum[r][t][e] * (sizeof(Out) == 2 ? OUT * XS : OUT)));
        }
}

// Gate and up of one tile with their SwiGLU, stored as the operand of the down
// projection. Each wave owns 16 rows of both matrices, so nothing else has to
// carry the two FP32 rows of a pair.
template<class W>
__device__ __forceinline__ void gate_up(const B *__restrict__ gate, const B *__restrict__ up, const H *__restrict__ x,
                                        H *__restrict__ out, U cols, U rows, U n, U tokens,
                                        const uint3 *__restrict__ tiles, const U *__restrict__ pairs) {
    constexpr U T = 4;
    const U lane = threadIdx.x % 32, c = lane % 16, hi = lane / 16;
    const uint3 run = tiles[blockIdx.y];
    if (!run.z) return;
    const U row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16 + c;
    const size_t stride = W::row_bytes(cols), base = (size_t(run.x) * rows + row) * stride;
    const B *w[2] = {gate + base, up + base};
    const H *a[T];
#pragma unroll
    for (U t = 0; t < T; ++t) a[t] = x + size_t(pairs[run.y + min(t * 16 + c, run.z - 1)] >> 8) * PAIR_SPAN + 8 * hi;
    // Reuse packed headers across all four quarters of a superblock.
    constexpr int Unroll = shared_header<W> || std::is_same_v<W, Tuned<IQ4_XS>> ? 4 : 1;
    F8 sum[2][T] = {};
#pragma unroll Unroll
    for (U j = 0; j < cols / 64; ++j) {
        if constexpr (shared_header<W>) __builtin_amdgcn_sched_barrier(0);
        H8 v[2][4], u[T][4];
#pragma unroll
        for (U t = 0; t < T; ++t)
#pragma unroll
            for (U k = 0; k < 4; ++k) u[t][k] = reinterpret_cast<const H8 *>(a[t] + size_t(j) * tokens * PAIR_SPAN)[2 * k];
#pragma unroll
        for (U r = 0; r < 2; ++r) W::quarter(w[r] + size_t(j / 4) * W::SUPER, j % 4, hi, v[r]);
#pragma unroll
        for (U k = 0; k < 4; ++k)
#pragma unroll
            for (U t = 0; t < T; ++t)
#pragma unroll
                for (U r = 0; r < 2; ++r) sum[r][t] = mma(u[t][k], v[r][k], sum[r][t]);
    }
    out += size_t(row / PAIR_SPAN) * n * PAIR_SPAN + row % PAIR_SPAN;
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U p = t * 16 + hi * 8 + e;
            const float g = sum[0][t][e] * OUT, v = g * (sum[1][t][e] * (OUT * XS)) / (1.f + expf(-g));
            if (p < run.z) out[size_t(run.y + p) * PAIR_SPAN] = settle(H(v));
        }
}
}

#define P16_EXPERT(name, weights, type) \
    KERNEL __launch_bounds__(p16::expert_threads<p16::weights>) \
    void name(const unsigned char *data, const _Float16 *x, type *out, U cols, U rows, U tokens, \
                     const uint3 *tiles, const U *pairs) { \
        p16::expert<p16::weights, 2>(data, x, out, cols, rows, tokens, tiles, pairs); \
    }
#define P16_GATE_UP(name, weights) \
    KERNEL __launch_bounds__(p16::expert_threads<p16::weights>) \
    void name(const unsigned char *gate, const unsigned char *up, const _Float16 *x, _Float16 *out, U cols, \
                     U rows, U n, U tokens, const uint3 *tiles, const U *pairs) { \
        p16::gate_up<p16::weights>(gate, up, x, out, cols, rows, n, tokens, tiles, pairs); \
    }
#define P16_ROUTED(name, weights) \
    P16_EXPERT(p16_expert_##name, weights, float) \
    P16_EXPERT(p16_down_##name, weights, _Float16) \
    P16_GATE_UP(p16_gate_up_##name, weights)
