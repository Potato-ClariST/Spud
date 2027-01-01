#pragma once
// Expert grids of the routed and windowed decode paths. The exporting unit
// chooses the encodings. All of them share these grids and the wave reduction
// of spud_mmvq, so serial and window decode stay bit-exact.
// The tier split follows Radiance a0958bd6 core/place/mover.h and the short
// runs its r4d_moe_iqr.hip dot_run (Apache-2.0). See THIRD_PARTY.md.
// Expert rank is on the fast grid axis, so VRAM work can progress alongside
// mapped reads. The slow axis selects four output rows. One workgroup reads
// just one tier.
#include "mmvq.hpp"

// Rows of one routed expert. `first` slots lie in one allocation at `near`, the
// rest at `far`. With EXPERT_TABLE, `near` holds an address per slot instead,
// because temporary copies can span many allocations.
constexpr U EXPERT_TABLE = ~0u;
template<ggml_type T, int VDR, auto dot>
__device__ __forceinline__ void expert_rows(const void *near, const void *far, U first, U slot,
                                            const block_q8_1 *x, float *y, U k, U rows, U bx) {
    const void *w = slot < first ? near : far;
    U index = slot < first ? slot : slot - first;
    if (first == EXPERT_TABLE) {
        w = static_cast<const void *const *>(near)[slot];
        index = 0;
    }
    spud_mmvq<T, VDR, dot>(w, x, y, k, rows, index, bx);
}

// Gate and up of the shared Q8_0 expert and of eight ranks per token. A null
// shared matrix has another encoding and runs on its own.
template<ggml_type T, int VDR, auto dot>
__device__ __forceinline__ void routed_gu_impl(const void *sg, const void *su, const void *rg, const void *ru,
                      const void *hg, const void *hu, U first, const U *ids,
                      const block_q8_1 *x, float *gu) {
    const U part = blockIdx.x % 18, bx = blockIdx.y;
    ids += (blockIdx.x / 18)*16;
    x += (blockIdx.x / 18)*64;
    const U p = part / 2, up = part % 2;
    float *dst = gu + blockIdx.x * 512;
    if (!p && !(up ? su : sg)) return;
    if (!p)
        spud_mmvq<GGML_TYPE_Q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
            up ? su : sg, x, dst, 2048, 512, 0, bx);
    else
        expert_rows<T, VDR, dot>(up ? ru : rg, up ? hu : hg, first, ids[p - 1], x, dst, 2048, 512, bx);
}

template<ggml_type T, int VDR, auto dot>
__device__ __forceinline__ void routed_down_impl(const void *sd, const void *rd, const void *hd,
                        U first, const U *ids, const block_q8_1 *x, float *out) {
    const U p = blockIdx.x % 9, bx = blockIdx.y;
    ids += (blockIdx.x / 9)*16;
    x += (blockIdx.x / 9)*9*16;
    out += (blockIdx.x / 9)*9*2048;
    if (!p && !sd) return;
    if (!p)
        spud_mmvq<GGML_TYPE_Q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
            sd, x, out, 512, 2048, 0, bx);
    else
        expert_rows<T, VDR, dot>(rd, hd, first, ids[p - 1], x + p * 16, out + p * 2048, 512, 2048, bx);
}

// Resolve all three independent matrix addresses once per group. Otherwise
// each output workgroup must chase the same slot through a second GPU load.
// The source indices are 0..7, leaving the top nibble free for the run size.
struct WindowGroup {
    const void *gate, *up, *down;
    U src, dst;
};
static_assert(sizeof(WindowGroup) == 32);

// Adapted from llama.cpp 65c9b158 ggml-cuda/vecdotq.cuh (MIT).
// Each half-wave owns a native 144-byte Q4_K block. Load the 16-byte
// header once and share the decoded scale/min pair across all routed
// activations. Keep the original DP4A implementation and reduction order.
template<U N, bool Gate>
__device__ __forceinline__ void window_q4_expert(const void *w, const block_q8_1 *x,
                                                 float *y, U src, U dst) {
    static_assert(sizeof(block_q4_K) == 144 && QI4_K / VDR_Q4_K_Q8_1_MMVQ == 16);
    constexpr U cols = Gate ? 2048 : 512, rows = Gate ? 512 : 2048;
    const U lane = threadIdx.x % 32, row = blockIdx.y * 4 + threadIdx.x / 32;
    const U pair = (lane / 4) % 4, word = lane % 4;
    const U shift = 16 * (pair % 2);
    const auto *blocks = static_cast<const block_q4_K *>(w) + row * (cols / 256);
    float sums[N] = {};
#pragma unroll 2
    for (U b = lane / 16; b < cols / 256; b += 2) {
        const auto &block = blocks[b];
        uint4 h;
        __builtin_memcpy(&h, &block, sizeof(h));
        const half2 dm = __builtin_bit_cast(half2, h.x);
        const U sc = h.y >> shift, mn = h.z >> shift, extra = h.w >> shift;
        const U scale = pair < 2 ? sc & 0x3f3fu : ((sc >> 2) & 0x3030u) | (extra & 0x0f0fu);
        const U minimum = pair < 2 ? mn & 0x3f3fu : ((mn >> 2) & 0x3030u) | ((extra >> 4) & 0x0f0fu);
        const auto *q4 = reinterpret_cast<const int *>(block.qs) + 8 * pair + word;
        const int v[2] = {q4[0], q4[4]};
#pragma unroll
        for (U j = 0; j < N; ++j) {
            const U token = (src >> (8 * j)) & 255;
            const auto *a = x + token * (cols / 32) + b * 8 + 2 * pair;
            int u[4];
            float d8[2];
#pragma unroll
            for (U i = 0; i < 2; ++i) {
                const auto *q8 = reinterpret_cast<const int *>(a[i].qs) + word;
                u[2 * i] = q8[0];
                u[2 * i + 1] = q8[4];
                d8[i] = __low2float(a[i].ds);
            }
            sums[j] += vec_dot_q4_K_q8_1_impl_vmmq(v, u, reinterpret_cast<const uint8_t *>(&scale),
                                                    reinterpret_cast<const uint8_t *>(&minimum), dm, d8);
        }
    }
#pragma unroll
    for (U j = 0; j < N; ++j) {
        const float value = wave_sum(sums[j]);
        if (!lane) y[((dst >> (8 * j)) & 255) * rows + row] = value;
    }
}

template<ggml_type T, int VDR, auto dot, bool Gate = false>
__device__ inline void window_dot(const void *w, const block_q8_1 *x, float *y, U k, U rows, U n, U src, U dst) {
    if constexpr (T == GGML_TYPE_Q4_K) {
        if (n == 4) window_q4_expert<4, Gate>(w, x, y, src, dst);
        else if (n == 3) window_q4_expert<3, Gate>(w, x, y, src, dst);
        else if (n == 2) window_q4_expert<2, Gate>(w, x, y, src, dst);
        else window_q4_expert<1, Gate>(w, x, y, src, dst);
    } else if (n==4) spud_mmvq<T,VDR,dot,4,Gate>(w,x,y,k,rows,0,blockIdx.y,src,dst);
    else if (n==3) spud_mmvq<T,VDR,dot,3,Gate>(w,x,y,k,rows,0,blockIdx.y,src,dst);
    else if (n==2) spud_mmvq<T,VDR,dot,2,Gate>(w,x,y,k,rows,0,blockIdx.y,src,dst);
    else spud_mmvq<T,VDR,dot,1,Gate>(w,x,y,k,rows,0,blockIdx.y,src,dst);
}

template<ggml_type T, int VDR, auto dot>
__device__ __forceinline__ void window_gu_impl(const WindowGroup *groups, const block_q8_1 *x, float *gu) {
    const U group = blockIdx.x / 2, up = blockIdx.x % 2;
    const WindowGroup a = groups[group];
    const U n = a.src >> 28, src = a.src & 0x0fffffffu;
    if (!n) return;
    const void *w = up ? a.up : a.gate;
    const U dst = a.dst * 2 + up * 0x01010101u;
    if (group % 9 == 0) {
        if (w) window_dot<GGML_TYPE_Q8_0,VDR_Q8_0_Q8_1_MMVQ,vec_dot_q8_0_q8_1>(
            w, x, gu, 2048, 512, n, src, dst);
    } else {
        window_dot<T,VDR,dot,true>(w, x, gu, 2048, 512, n, src, dst);
    }
}

template<ggml_type T, int VDR, auto dot>
__device__ __forceinline__ void window_down_impl(const WindowGroup *groups, const block_q8_1 *x, float *out) {
    const WindowGroup a = groups[blockIdx.x];
    const U n = a.src >> 28;
    if (!n) return;
    if (blockIdx.x % 9 == 0) {
        if (a.down) window_dot<GGML_TYPE_Q8_0,VDR_Q8_0_Q8_1_MMVQ,vec_dot_q8_0_q8_1>(
            a.down, x, out, 512, 2048, n, a.dst, a.dst);
    } else {
        window_dot<T,VDR,dot>(a.down, x, out, 512, 2048, n, a.dst, a.dst);
    }
}
