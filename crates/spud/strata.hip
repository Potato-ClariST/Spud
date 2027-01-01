// Adapted from Strata 68d642db, q4_gdn_wmma_g11.inc (shared helpers)
// and q4_gdn_wmma_g12.inc. Copyright (c) 2026 Niko1221 and the Strata
// contributors, MIT. Spud uses the GGUF head order, fused QKV/Z stride,
// [value,key] state, and an optional packed output for the FP16 projection.
#include <algorithm>
#include "prompt16.hpp"
namespace strata {
constexpr int S = 128, HK = 16, HV = 32, C = 12288;
constexpr bool LB = true;
constexpr float eps = 1.e-6f;
constexpr int GW_CK = 16;       // tokens per chunk (a WMMA tile)
constexpr int GW_NW = S / 16;   // the scan's waves per block: one per 16 value columns
constexpr int GW_VPK = HV / HK; // value heads per key head: the prep's waves per block
constexpr int GW_KP = S + 8;    // the scan's padded FP16 k / q rows
constexpr int GW_AHEAD = 3;     // the scan warms the cache this many chunks ahead
typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4
    __attribute__((ext_vector_type(4))); // (HIP's float4 copies through memcpy, which kept a staged
                                         // copy in scratch: a store that waits for the load)
// A thread's slice of a chunk in the scan (token threadIdx / 16, columns (threadIdx % 16) * 8 .. + 7): k, q
// and v, loaded a chunk ahead, and one word of the chunk's T and P; lanes 0..15 of wave 0 also gate and beta
// of token l. Rows past the end read the last row (finite: their gate and beta become 0 at staging, which
// keeps them out of the state, of the real rows' products and of the output) - no select on the loaded
// values, which would wait for them.
struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    float g, b;
    unsigned tp;
};
__device__ __forceinline__ void gw_load(GwChunk &in, const float *__restrict__ h,
                                        const float *__restrict__ gate, const float *__restrict__ beta,
                                        const unsigned *__restrict__ tp, int64_t t0, int64_t T, int vh,
                                        int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const float *ht = h + std::min<int64_t>(t0 + t, T - 1) * C;
    in.tp = tp[((t0 / GW_CK) * HV + vh) * (GW_CK * GW_CK) + threadIdx.x];
    in.k0 = *reinterpret_cast<const gw_f4 *>(ht + HK * S + qh * S + r);
    in.k1 = *reinterpret_cast<const gw_f4 *>(ht + HK * S + qh * S + r + 4);
    in.q0 = *reinterpret_cast<const gw_f4 *>(ht + qh * S + r);
    in.q1 = *reinterpret_cast<const gw_f4 *>(ht + qh * S + r + 4);
    in.v0 = *reinterpret_cast<const gw_f4 *>(ht + 2 * HK * S + vh * S + r);
    in.v1 = *reinterpret_cast<const gw_f4 *>(ht + 2 * HK * S + vh * S + r + 4);
    if (threadIdx.x < GW_CK) {
        const int64_t tl = std::min<int64_t>(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}
// Brings a later chunk's lines (this block's k, q, v and z rows: 256 lines of 128 bytes, one a thread) into
// the cache with a load whose result is not used, so the real loads of that chunk hit the cache.  An ordinary
// load: the compiler tracks it, and the result is consumed (by an empty asm) one chunk later, after the store
// of the previous chunk's output rows, where the wait for the loads issued before that point also covers it.
__device__ __forceinline__ unsigned gw_touch(const float *__restrict__ h, const float *__restrict__ z,
                                             int64_t t0, int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    const float *p = kind == 0   ? h + (t0 + t) * C + HK * S + qh * S
                     : kind == 1 ? h + (t0 + t) * C + qh * S
                     : kind == 2 ? h + (t0 + t) * C + 2 * HK * S + vh * S
                                 : z + (t0 + t) * C + vh * S;
    return __float_as_uint(p[32 * (part & 3)]);
}
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_GDN_WMMA12 1
#endif
__device__ __forceinline__ gw_f8 gw_mma12(gw_h8 a, gw_h8 b, gw_f8 c) {
#if defined(STRATA_GDN_WMMA12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    (void)c;
    __builtin_trap(); // not a gfx12 device pass: the runtime gate never launches it
#endif
}
__device__ __forceinline__ gw_h8 gw_acc_to_b12(gw_f8 x) {
    gw_h8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        r[i] = (_Float16)x[i];
    return r;
}
// A barrier over LDS only (LB): __syncthreads() is a workgroup fence over all memory, which also waits for
// the global loads of the next chunk that the scan keeps in flight (the same reason gfx11 has
// gw_lds_barrier).  gfx12: wait for this wave's LDS accesses (DScnt), then the barrier; the compiler still
// waits for each load before its first use.
template <bool LB> __device__ __forceinline__ void gw12_barrier() {
#if defined(STRATA_GDN_WMMA12)
    if (LB) {
        __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
        __builtin_amdgcn_s_barrier();
        __asm__ volatile("" ::: "memory");
    } else {
        __syncthreads();
    }
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ gw_h8 gw_ld8(const _Float16 *p) {
    return *reinterpret_cast<const gw_h8 *>(p);
} // 16 bytes of LDS
KERNEL void __launch_bounds__(32 * GW_VPK)
    gdn_w12_prep_kernel(const float *__restrict__ hf, const float *__restrict__ gate,
                        const float *__restrict__ beta, _Float16 *__restrict__ tp, int64_t T) {
    __shared__ float sa[GW_VPK][GW_CK * GW_CK], sg[GW_VPK][GW_CK], sb[GW_VPK][GW_CK];
    const int qh = blockIdx.x, ch = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15,
              hi = l >> 4;
    const int vh = qh + HK * w;
    const int64_t t0 = (int64_t)ch * GW_CK;
    gw_f8 kk = {}, qk = {}; // k_t.k_i and q_t.k_i (lane: column i = c, rows t = 8 * hi + v)
    {
        const bool ok = t0 + c < T; // past the end: zero rows
        const float *ht = hf + (ok ? t0 + c : 0) * C;
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            gw_h8 ka, qa;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const gw_f4 k4 =
                    *reinterpret_cast<const gw_f4 *>(ht + HK * S + qh * S + 16 * j + 8 * hi + 4 * i);
                const gw_f4 q4 = *reinterpret_cast<const gw_f4 *>(ht + qh * S + 16 * j + 8 * hi + 4 * i);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    ka[4 * i + e] = (_Float16)(ok ? k4[e] : 0.0f);
                    qa[4 * i + e] = (_Float16)(ok ? q4[e] : 0.0f);
                }
            }
            kk = gw_mma12(ka, ka,
                          kk); // B = K^T: lane i holds column i of K^T = row i of K, the A operand itself
            qk = gw_mma12(qa, ka, qk);
        }
    }
    if (l < GW_CK) { // past the end: gate 0, beta 0
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    __syncthreads();
    _Float16 *out = tp + ((int64_t)ch * HV + vh) * (2 * GW_CK * GW_CK);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 8 * hi + v;
        sa[w][t * GW_CK + c] = c < t ? sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v] : 0.0f;
        out[GW_CK * GW_CK + t * GW_CK + c] = (_Float16)(c <= t ? __expf(sg[w][t] - sg[w][c]) * qk[v] : 0.0f);
    }
    __syncthreads();
    if (l < GW_CK) { // lane c: column c of T = (I + A)^-1 by forward substitution
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k)
                v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + c] = (_Float16)v;
        }
    }
}

template<class Output>
__device__ __forceinline__ void scan(float *__restrict__ state, const float *__restrict__ hf,
                        const float *__restrict__ gate, const float *__restrict__ beta,
                        const float *__restrict__ z, const float *__restrict__ gamma,
                        const unsigned *__restrict__ tp, Output *__restrict__ y, int64_t T) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * GW_CK],
        stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * S], so[GW_CK * S], sn[GW_CK * GW_NW];
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[S];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK; // T, P
    const int vh = blockIdx.x, qh = vh % HK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15,
              hi = l >> 4;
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
        // Gate in FP32 for both paths. When the next product consumes
        // p16_pack tiles, write the same scaled halves straight to them.
        gw_f8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            r[i] = o[i] * sig(i < 4 ? z0[i] : z1[i - 4]);
        if constexpr (std::is_same_v<Output, _Float16>) {
            const int col0 = vh * S + sr;
            const int64_t offset = (col0 / 16 * T + c0 + st) * 16 + col0 % 16;
            *reinterpret_cast<gw_h8 *>(y + offset) = __builtin_convertvector(r * p16::XS, gw_h8);
        } else {
            *reinterpret_cast<gw_f8 *>(y + (c0 + st) * HV * S + vh * S + sr) = r;
        }
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        { // stage this chunk
            gw_h8 kh, qq;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = (_Float16)(i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq[i] = (_Float16)(i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                skt[(sr + i) * GW_CK + st] = kh[i];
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
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < T) {
            gw_load(cur, hf, gate, beta, tp, t0 + GW_CK, T, vh, qh);
        }
        const unsigned touch_now = gw_touch(hf, z, t0 + GW_AHEAD * GW_CK, T, vh, qh);
        gw12_barrier<LB>(); // (1) this chunk staged; the previous chunk's norm in so
        if (t0 > 0) store_rows(t0 - GW_CK);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int64_t tz = std::min<int64_t>(t0 + st, T - 1);
            z0 = *reinterpret_cast<const gw_f4 *>(z + tz * C + vh * S + sr);
            z1 = *reinterpret_cast<const gw_f4 *>(z + tz * C + vh * S + sr + 4);
        }
        gw_f8 x = {}, qs = {}; // K S0 and Q S0, this wave's columns
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const gw_h8 b = gw_acc_to_b12(s[j]);
            x = gw_mma12(gw_ld8(sk + c * GW_KP + 16 * j + 8 * hi), b, x);
            qs = gw_mma12(gw_ld8(sq + c * GW_KP + 16 * j + 8 * hi), b, qs);
        }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            y[v] = sb[t] * (sv[t * S + col] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma12(gw_ld8(st_ + c * GW_CK + 8 * hi), gw_acc_to_b12(y), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v)
            o[v] = __expf(sg[8 * hi + v]) * qs[v];
        o = gw_mma12(gw_ld8(sp_ + c * GW_CK + 8 * hi), gw_acc_to_b12(d), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1)
                p += __shfl_xor(p, m);
            if (c == 0) sn[(8 * hi + v) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v)
            dd[v] = __expf(gl - sg[8 * hi + v]) * d[v];
        const gw_h8 db = gw_acc_to_b12(dd);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < S / 16; ++j)
            s[j] = gw_mma12(gw_ld8(skt + (16 * j + c) * GW_CK + 8 * hi), db, s[j] * eg);
        gw12_barrier<LB>(); // (2) the sums of o^2
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            const gw_f4 n0 = *reinterpret_cast<const gw_f4 *>(&sn[t * GW_NW]),
                        n1 = *reinterpret_cast<const gw_f4 *>(&sn[t * GW_NW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * S + col] = o[v] * rsqrtf(ss * (1.0f / S) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    gw12_barrier<LB>();
    store_rows((T - 1) / GW_CK * GW_CK);
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v)
            state[(vh * S + col) * S + 16 * j + 8 * hi + v] = s[j][v];
}
#define GDN_SCAN(name, output) \
    KERNEL void __launch_bounds__(GW_NW * 32) name(float *state, const float *hf, const float *gate, \
        const float *beta, const float *z, const float *gamma, const unsigned *tp, output *y, int64_t T) { \
        scan(state, hf, gate, beta, z, gamma, tp, y, T); \
    }
GDN_SCAN(gdn_w12_scan_kernel, float)
GDN_SCAN(gdn_w12_scan_packed, _Float16)
#undef GDN_SCAN
} // namespace strata

KERNEL void scan_factors(const float *ba, const float *a, const float *bias, float *gate, float *beta) {
    U h = threadIdx.x, t = blockIdx.x;
    ba += 64 * t;
    float dt = ba[32 + h] + bias[h];
    gate[32 * t + h] = a[h] * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
    beta[32 * t + h] = sig(ba[h]);
}
