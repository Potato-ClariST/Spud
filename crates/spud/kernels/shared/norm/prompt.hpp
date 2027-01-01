#pragma once
// Wave32 prompt normalization. The row geometry, injection and output
// policy are independent of the calling model. This path retains the
// ordered FP32 sum of squares and x * (inv * gain) of norm_pack_prompt.
#include "wave.hpp"
#include <type_traits>

namespace shared_norm {
using V4 = float __attribute__((ext_vector_type(4)));
using V8 = float __attribute__((ext_vector_type(8)));

// A row may have multiple interleaved residual streams. The accumulator
// belongs to the operation, not the storage type. Preserve the sequence
// thread, thread+256, ... for either the FP32 or FP64 reference.
template<U Width, U Streams>
struct Layout {
    static_assert(Width % 256 == 0 && Streams > 0);
    static constexpr U stripes = Width / 256;

    __device__ static __forceinline__ size_t at(U token, U stream, U pitch) {
        return (size_t(token) * Streams + stream) * pitch;
    }

    template<class Acc, class Input>
    __device__ static __forceinline__ Acc squares(Input get) {
        Acc sum = 0;
#pragma unroll
        for (U i = 0; i < stripes; ++i) {
            const Acc y = get(i);
            if constexpr (std::is_same_v<Acc, float>) sum = __fmaf_rn(y, y, sum);
            else sum = fma(y, y, sum);
        }
        return sum;
    }
};

// Like gw12_barrier in strata.hip. Only LDS crosses waves. Each lane
// owns its input updates and no thread reads the global outputs here.
// In particular, do not serialize the pending reads of gain.
__device__ __forceinline__ void lds_ready() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
    __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __asm__ volatile("" ::: "memory");
#else
    __syncthreads();
#endif
}

template<int Xor>
__device__ __forceinline__ float partner(float x) {
    return __uint_as_float(wave_partner<Xor>(__float_as_uint(x)));
}

// A wave loads eight stripes of 32 columns. Lane 4*i+j initially holds
// stripe i, columns 8*j+[0,7]. Exchange one lane bit and one register
// bit per step to form a column's eight terms, in their original order.
template<int Bit>
__device__ __forceinline__ void exchange(V8 &x, U lane) {
    const bool high = (lane & (4 * Bit)) != 0;
#pragma unroll
    for (U e = 0; e < 8; ++e) {
        if (e & Bit) continue;
        const float a = x[e], b = x[e + Bit];
        const float remote = partner<4 * Bit>(high ? a : b);
        x[e] = high ? remote : a;
        x[e + Bit] = high ? b : remote;
    }
}

__device__ __forceinline__ float tile_sum(V8 x, U lane) {
    exchange<1>(x, lane);
    exchange<2>(x, lane);
    exchange<4>(x, lane);
    float sum = Layout<2048, 1>::squares<float>([&](U i) { return x[i]; });
    // Logical lane 8*j+i now lives in physical lane 4*i+j.
    sum += partner<2>(sum);
    sum += partner<1>(sum);
    sum += partner<16>(sum);
    sum += partner<8>(sum);
    sum += partner<4>(sum);
    return sum;
}

struct D4 {
    float d[4];
    signed char codes[128];

    // The spacing at 1.5 * 2^23 is one. Round the scaled value to FP32
    // before adding this bias. Its low byte is the signed RN-even code.
    // Keep the ordinary conversion for an overflowing reciprocal.
    __device__ static __forceinline__ U biased_byte(float v, float inv) {
#pragma clang fp contract(off)
        const float scaled = v * inv;
        if (!isfinite(inv)) return U(int(nearbyintf(scaled))) & 255u;
        return __float_as_uint(scaled + 0x1.8p23f) & 255u;
    }

    // Contiguous groups of eight values per lane. Keep the original
    // half-rounded D4 scale and round-to-nearest-even integer codes.
    template<bool Biased = false>
    __device__ __forceinline__ void put(V8 v, U col) {
        float peak = 0.f;
#pragma unroll
        for (U e = 0; e < 8; ++e)
            peak = fmaxf(peak, isfinite(v[e]) ? fabsf(v[e]) : INFINITY);
        peak = fmaxf(peak, partner<1>(peak));
        peak = fmaxf(peak, partner<2>(peak));
        const float inv = peak > 0.f ? 127.f / peak : 0.f;
        const bool live = peak > 0.f && isfinite(peak);
        U bytes[2] = {};
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U byte = !live ? 0u : Biased ? biased_byte(v[e], inv)
                                              : U(uint8_t(int(nearbyintf(v[e] * inv))));
            bytes[e / 4] |= byte << (8 * (e % 4));
        }
        __builtin_memcpy(codes + col % 128, bytes, 8);
        if (!(col % 32)) d[col / 32 % 4] = float((_Float16)(peak / 127.f));
    }
};
static_assert(sizeof(D4) == 144);

// The same row path serves single or multiple residual streams. The
// injected values are shared by all streams of the token. With no gate
// coefficients neither the injection buffer nor stream stores are used.
enum Cache { Cached, StreamLoad, StreamStore, StreamBoth };

template<U Width>
__device__ __forceinline__ float finish(const float *partial, U lane, float epsilon) {
    // The two omitted upper XORs in total() only add +0 to these
    // nonnegative wave totals. No later operation reuses this LDS.
    float ss = partial[lane % 8];
    ss += partner<4>(ss);
    ss += partner<2>(ss);
    ss += partner<1>(ss);
    return 1.f / sqrtf(ss / float(Width) + epsilon);
}

__device__ __forceinline__ U tile_col(U t) {
    return (t / 32) * 32 + (t % 32 / 4) * 256 + (t % 4) * 8;
}

template<U Width, U Streams, U GatePitch, U GateBase>
struct Rows {
    static_assert(Width == 2048 && Streams > 0 && GateBase + Streams <= GatePitch);
    using Shape = Layout<Width, Streams>;
    float *x;
    const float *code, *values, *gain;

    template<Cache Policy>
    __device__ static __forceinline__ V4 fetch(const V4 *p) {
        if constexpr (Policy == StreamLoad || Policy == StreamBoth)
            return __builtin_nontemporal_load(p);
        return *p;
    }

    template<Cache Policy>
    __device__ static __forceinline__ void inject(V4 *p, V4 &a, V4 add, float c) {
#pragma unroll
        for (U j = 0; j < 4; ++j) a[j] = __fmaf_rn(c, add[j], a[j]);
        if constexpr (Policy == StreamStore || Policy == StreamBoth)
            __builtin_nontemporal_store(a, p);
        else *p = a;
    }

    template<Cache Policy>
    __device__ __forceinline__ V4 read(V4 *p, U token, U col, float c) const {
        V4 a = fetch<Policy>(p);
        if (code) {
            const auto add = *reinterpret_cast<const V4 *>(values + token * Width + col);
            inject<Policy>(p, a, add, c);
        }
        return a;
    }

    template<bool Registers, Cache Policy, bool Prefetch>
    __device__ __forceinline__ void pack(float *scales, D4 *out, U stride, float epsilon) const {
        __shared__ __align__(16) float saved[Registers ? 1 : Width];
        __shared__ float partial[8];
        const U b = blockIdx.x, t = threadIdx.x, lane = t % 32;
        const U token = b / Streams, stream = b % Streams;
        const U col = Registers ? tile_col(t) : t * 8;
        const float c = code ? code[token * GatePitch + GateBase + stream] : 0.f;
        const U pos = Registers ? col : t * 4;
        constexpr U step = Registers ? 4 : 1024;
        auto *row = reinterpret_cast<V4 *>(x + Shape::at(token, stream, Width) + pos);
        V4 a, d;
        if constexpr (Prefetch) {
            // Issue both pairs of inputs before the first in-place store.
            a = fetch<Policy>(row);
            d = fetch<Policy>(row + step / 4);
            if (code) {
                const auto *src = reinterpret_cast<const V4 *>(values + token * Width + pos);
                const V4 a0 = src[0], a1 = src[step / 4];
                inject<Policy>(row, a, a0, c);
                inject<Policy>(row + step / 4, d, a1, c);
            }
        } else {
            a = read<Policy>(row, token, pos, c);
            d = read<Policy>(row + step / 4, token, pos + step, c);
        }
        V8 g, v;
        __builtin_memcpy(&g, gain + stream * Width + col, sizeof(g));
        float sum = 0.f;
        if constexpr (Registers) {
            v = __builtin_shufflevector(a, d, 0, 1, 2, 3, 4, 5, 6, 7);
            sum = tile_sum(v, lane);
        } else {
            __builtin_memcpy(saved + pos, &a, sizeof(a));
            __builtin_memcpy(saved + pos + 1024, &d, sizeof(d));
            lds_ready();
            __builtin_memcpy(&v, saved + col, sizeof(v));
            sum = Shape::template squares<float>([&](U i) { return saved[t + i * 256]; });
            sum = wave_sum(sum);
        }
        if (!lane) partial[t / 32] = sum;
        lds_ready();
        const float r = finish<Width>(partial, lane, epsilon);
        if (!t) scales[b] = r;
        const U panel = (stream * Width + col) / 128;
        out[panel * stride + token].put(v * (r * g), col);
    }

    // Amortize one pair of value reads and the LDS barrier across
    // consecutive streams of the same token. No grouping across tokens.
    template<U Count, bool Biased>
    __device__ __forceinline__ void grouped(float *scales, D4 *out, U stride, float epsilon) const {
        static_assert(Streams % Count == 0);
        __shared__ float partial[Count][8];
        const U b = blockIdx.x * Count, token = b / Streams, s = b % Streams;
        const U t = threadIdx.x, lane = t % 32, col = tile_col(t);
        auto *base = reinterpret_cast<V4 *>(x + Shape::at(token, s, Width) + col);
        V4 a[Count], d[Count];
#pragma unroll
        for (U j = 0; j < Count; ++j) {
            a[j] = fetch<StreamBoth>(base + j * (Width / 4));
            d[j] = fetch<StreamBoth>(base + j * (Width / 4) + 1);
        }
        if (code) {
            const auto *src = reinterpret_cast<const V4 *>(values + token * Width + col);
            const V4 first = src[0], second = src[1];
#pragma unroll
            for (U j = 0; j < Count; ++j) {
                const float c = code[token * GatePitch + GateBase + s + j];
                inject<StreamBoth>(base + j * (Width / 4), a[j], first, c);
                inject<StreamBoth>(base + j * (Width / 4) + 1, d[j], second, c);
            }
        }
        V8 g[Count], v[Count];
#pragma unroll
        for (U j = 0; j < Count; ++j) {
            __builtin_memcpy(&g[j], gain + (s + j) * Width + col, sizeof(V8));
            v[j] = __builtin_shufflevector(a[j], d[j], 0, 1, 2, 3, 4, 5, 6, 7);
            const float sum = tile_sum(v[j], lane);
            if (!lane) partial[j][t / 32] = sum;
        }
        lds_ready();
#pragma unroll
        for (U j = 0; j < Count; ++j) {
            const float r = finish<Width>(partial[j], lane, epsilon);
            if (!t) scales[b + j] = r;
            const U panel = ((s + j) * Width + col) / 128;
            out[panel * stride + token].put<Biased>(v[j] * (r * g[j]), col);
        }
    }
};
} // namespace shared_norm
