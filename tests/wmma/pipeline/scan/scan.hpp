// Derived from crates/spud/strata.hip, adapted from Strata 68d642db.
// Copyright (c) 2026 Niko1221 and the Strata contributors, MIT.
// Include after strata.hip in the isolated gfx1201 trial only.
#pragma once
namespace strata {
static_assert(GW_CK == 16 && GW_NW == 8 && S == 128);

// Rotate successive panels of eight features by eight half elements.
// Keep both WMMA loads per row contiguous and 16-byte aligned.
template<bool Pad>
__device__ __forceinline__ int gdnx_offset(int feature) {
    return feature * GW_CK + (Pad ? (feature & ~7) : 0);
}

__device__ __forceinline__ float gdnx_norm_factor(const float *p) {
    const gw_f4 n0 = *reinterpret_cast<const gw_f4 *>(p),
                n1 = *reinterpret_cast<const gw_f4 *>(p + 4);
    const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
    return rsqrtf(ss * (1.0f / S) + eps);
}

__device__ __forceinline__ gw_f8 gdnx_read8(const float *p) {
    gw_f8 v;
    v.lo = *reinterpret_cast<const gw_f4 *>(p);
    v.hi = *reinterpret_cast<const gw_f4 *>(p + 4);
    return v;
}

enum GdnxOption : unsigned {
    ZFirst = 1, AdjacentHeads = 2, PairedHalfStore = 4, VectorFactors = 8
};

template<bool Pad, bool LateNorm, bool CacheExp, int Ahead, bool Dpp, unsigned Options = 0>
__device__ __forceinline__ void gdnx_scan(float *__restrict__ state, const float *__restrict__ hf,
                        const float *__restrict__ gate, const float *__restrict__ beta,
                        const float *__restrict__ z, const float *__restrict__ gamma,
                        const unsigned *__restrict__ tp, _Float16 *__restrict__ y, int64_t T) {
    constexpr bool EarlyZ = Options & ZFirst, Adjacent = Options & AdjacentHeads;
    constexpr bool PairStore = Options & PairedHalfStore, Factors = Options & VectorFactors;
    static_assert((!Factors || CacheExp) && (!EarlyZ || LateNorm));
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP],
        skt[S * GW_CK + (Pad ? S : 0)], stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * S], so[GW_CK * S], sn[GW_CK * GW_NW];
    __shared__ __attribute__((aligned(Factors ? 16 : 4))) float sg[GW_CK], sb[GW_CK], sgam[S], sd[GW_CK];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK; // T, P
    // Consecutive blocks in the paired schedule read the same Q/K head.
    const int vh = Adjacent ? blockIdx.x / 2 + (blockIdx.x % 2) * HK : blockIdx.x;
    const int qh = vh % HK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    gw_f8 s[S / 16]; // the state: rows 16j + 8 * hi + v, column col
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v)
            s[j][v] = state[(vh * S + col) * S + 16 * j + 8 * hi + v];
    if (threadIdx.x < S) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf((float)S);
    GwChunk cur;
    gw_load(cur, hf, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float *o = &so[st * S + sr];
        // The writer owns eight adjacent features of the same row. LateNorm
        // needs a single reduction of the eight wave totals per such slice.
        float scale;
        if constexpr (LateNorm) scale = gdnx_norm_factor(&sn[st * GW_NW]);
        gw_f8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float unit = o[i];
            if constexpr (LateNorm) unit = unit * scale * sgam[sr + i];
            r[i] = unit * sig(i < 4 ? z0[i] : z1[i - 4]);
        }
        const int col0 = vh * S + sr;
        const int64_t offset = (col0 / 16 * T + c0 + st) * 16 + col0 % 16;
        *reinterpret_cast<gw_h8 *>(y + offset) = __builtin_convertvector(r * p16::XS, gw_h8);
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        { // stage this chunk
            gw_h8 kh, qq;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = (_Float16)(i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq[i] = (_Float16)(i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                if constexpr (!PairStore) skt[gdnx_offset<Pad>(sr + i) + st] = kh[i];
            }
            if constexpr (PairStore) {
                // Half waves see consecutive tokens. Exchange two halves
                // at a time and have each lane write one aligned pair.
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const unsigned bits = __builtin_bit_cast(unsigned, (gw_h2{kh[i], kh[i+1]}));
                    const unsigned peer = wave_partner<16>(bits);
                    const unsigned word = hi ? (bits & 0xffff0000u) | (peer >> 16)
                                             : (bits & 0xffffu) | (peer << 16);
                    _Float16 *dst = skt + gdnx_offset<Pad>(sr + i + hi) + (st & ~1);
                    *reinterpret_cast<gw_h2 *>(dst) = __builtin_bit_cast(gw_h2, word);
                }
            }
            *reinterpret_cast<uint4 *>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4 *>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
            *reinterpret_cast<gw_f4 *>(&sv[st * S + sr]) = cur.v0;
            *reinterpret_cast<gw_f4 *>(&sv[st * S + sr + 4]) = cur.v1;
            reinterpret_cast<unsigned *>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < GW_CK) { // past the end: gate 0, beta 0
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                if constexpr (CacheExp) {
                    const float last = __shfl(g, GW_CK - 1, GW_CK);
                    sg[l] = __expf(g);
                    sd[l] = __expf(last - g);
                } else {
                    sg[l] = g;
                }
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        auto load_z = [&]() {
            const int64_t tz = std::min<int64_t>(t0 + st, T - 1);
            z0 = *reinterpret_cast<const gw_f4 *>(z + tz * C + vh * S + sr);
            z1 = *reinterpret_cast<const gw_f4 *>(z + tz * C + vh * S + sr + 4);
        };
        // Issue this chunk's gate before queuing the next chunk's loads.
        if constexpr (EarlyZ) load_z();
        if (t0 + GW_CK < T) {
            gw_load(cur, hf, gate, beta, tp, t0 + GW_CK, T, vh, qh);
        }
        const unsigned touch_now = Ahead ? gw_touch(hf, z, t0 + Ahead * GW_CK, T, vh, qh) : 0;
        // All readers of the previous sn/so tile must finish before reuse.
        gw12_barrier<LB>();
        if constexpr (!LateNorm) {
            if (t0 > 0) store_rows(t0 - GW_CK);
        }
        if constexpr (Ahead) {
            __asm__ volatile("" ::"v"(touched));
            touched = touch_now;
        }
        if constexpr (!EarlyZ) load_z();
        gw_f8 x = {}, qs = {}; // K S0 and Q S0, this wave's columns
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const gw_h8 b = gw_acc_to_b12(s[j]);
            x = gw_mma12(gw_ld8(sk + c * GW_KP + 16 * j + 8 * hi), b, x);
            qs = gw_mma12(gw_ld8(sq + c * GW_KP + 16 * j + 8 * hi), b, qs);
        }
        // All lanes in each half wave use the same eight factors. Keep
        // their order and read two contiguous float4 vectors per table.
        const gw_f8 gx = Factors ? gdnx_read8(sg + 8 * hi) : gw_f8{};
        const gw_f8 bx = Factors ? gdnx_read8(sb + 8 * hi) : gw_f8{};
        const gw_f8 dx = Factors ? gdnx_read8(sd + 8 * hi) : gw_f8{};
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            if constexpr (Factors) y[v] = bx[v] * (sv[t * S + col] - gx[v] * x[v]);
            else y[v] = sb[t] * (sv[t * S + col] - (CacheExp ? sg[t] : __expf(sg[t])) * x[v]);
        }
        const gw_f8 d = gw_mma12(gw_ld8(st_ + c * GW_CK + 8 * hi), gw_acc_to_b12(y), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v)
            if constexpr (Factors) o[v] = gx[v] * qs[v];
            else o[v] = (CacheExp ? sg[8 * hi + v] : __expf(sg[8 * hi + v])) * qs[v];
        o = gw_mma12(gw_ld8(sp_ + c * GW_CK + 8 * hi), gw_acc_to_b12(d), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            if constexpr (LateNorm) so[(8 * hi + v) * S + col] = o[v];
            float p = o[v] * o[v];
            if constexpr (Dpp) {
                // The scan's ascending XOR order differs from half_wave_sum.
                p += __uint_as_float(wave_partner<1>(__float_as_uint(p)));
                p += __uint_as_float(wave_partner<2>(__float_as_uint(p)));
                p += __uint_as_float(wave_partner<4>(__float_as_uint(p)));
                p += __uint_as_float(wave_partner<8>(__float_as_uint(p)));
            } else {
#pragma unroll
                for (int m = 1; m < 16; m <<= 1)
                    p += __shfl_xor(p, m);
            }
            if (c == 0) sn[(8 * hi + v) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v)
            if constexpr (Factors) dd[v] = dx[v] * d[v];
            else dd[v] = (CacheExp ? sd[8 * hi + v] : __expf(gl - sg[8 * hi + v])) * d[v];
        const gw_h8 db = gw_acc_to_b12(dd);
        const float eg = CacheExp ? gl : __expf(gl);
#pragma unroll
        for (int j = 0; j < S / 16; ++j)
            s[j] = gw_mma12(gw_ld8(skt + gdnx_offset<Pad>(16 * j + c) + 8 * hi), db, s[j] * eg);
        gw12_barrier<LB>(); // All wave totals and (LateNorm) unscaled rows are ready.
        if constexpr (LateNorm) {
            store_rows(t0);
        } else {
            const float g_col = sgam[col];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 8 * hi + v;
                so[t * S + col] = o[v] * gdnx_norm_factor(&sn[t * GW_NW]) * g_col;
            }
        }
    }
    if constexpr (Ahead) __asm__ volatile("" ::"v"(touched));
    if constexpr (!LateNorm) {
        gw12_barrier<LB>();
        store_rows((T - 1) / GW_CK * GW_CK);
    }
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v)
            state[(vh * S + col) * S + 16 * j + 8 * hi + v] = s[j][v];
}

#define GDNX_KERNEL(name, ...) \
    KERNEL void __launch_bounds__(GW_NW * 32) name(float *state, const float *hf, const float *gate, \
        const float *beta, const float *z, const float *gamma, const unsigned *tp, _Float16 *y, int64_t T) { \
        gdnx_scan<__VA_ARGS__>(state, hf, gate, beta, z, gamma, tp, y, T); \
    }
GDNX_KERNEL(gdnx_norm,  false, true,  false, GW_AHEAD, false)
GDNX_KERNEL(gdnx_bank,  true,  false, false, GW_AHEAD, false)
GDNX_KERNEL(gdnx_flow,  true,  true,  true,  GW_AHEAD, false)
GDNX_KERNEL(gdnx_wave,  true,  true,  true,  GW_AHEAD, true)
GDNX_KERNEL(gdnx_ahead, true,  true,  true,  0,        true)
GDNX_KERNEL(gdnx_early, true,  true,  true,  0,        true, ZFirst)
GDNX_KERNEL(gdnx_duo,   true,  true,  true,  0,        true, AdjacentHeads)
GDNX_KERNEL(gdnx_half,  true,  true,  true,  0,        true, PairedHalfStore)
GDNX_KERNEL(gdnx_mix,   true,  true,  true,  0,        true, ZFirst | AdjacentHeads | PairedHalfStore)
GDNX_KERNEL(gdnx_fac,   true,  true,  true,  0,        true, VectorFactors)
#undef GDNX_KERNEL
} // namespace strata
