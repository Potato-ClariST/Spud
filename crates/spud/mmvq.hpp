#pragma once
// Adapted from ggml-cuda/{mmvq.cu,quantize.cu,mmq.cuh}, llama.cpp 65c9b158.
// Copyright (c) 2023-2026 The ggml authors, MIT. See THIRD_PARTY.md.
// The device-only build reuses the upstream dot, tile loader, WMMA and
// writeback implementations. No ggml allocator, graph or stream is required.
#define GGML_USE_HIP
#include "ggml-cuda/mmq.cuh"
#include "kernels/shared/quant/formats.hpp"
#include "kernels/shared/quant/low_bits.hpp"
#include "kernels/shared/quant/group_dot.hpp"

#if !defined(RDNA4) || !defined(AMD_WMMA_AVAILABLE)
#error The Spud MMQ specializations require RDNA4 WMMA
#endif

__device__ inline void store_wave(int q, float d, block_q8_1 *out, U k, U layout, U stride, U row, U g) {
    U lane = threadIdx.x % 32;
    int sum = warp_reduce_sum<32, true>(q);
    if (!layout) {
        block_q8_1 &b = out[row * (k / 32) + g];
        b.qs[lane] = q;
        if (!lane) b.ds = make_half2(d, d * sum);
    } else {
        auto &b = reinterpret_cast<block_q8_1_mmq *>(out)[(g / 4) * stride + row];
        b.qs[32 * (g % 4) + lane] = q;
        if (!lane) {
            if (layout == 2)
                b.ds4[g % 4] = make_half2(d, d * sum);
            else
                b.d4[g % 4] = d;
        }
    }
}

__device__ inline void pack_wave(float v, block_q8_1 *out, U k, U layout, U stride, U row, U g) {
    float a = warp_reduce_max<32>(isfinite(v) ? fabsf(v) : INFINITY);
    float inv = a > 0 ? 127.f / a : 0.f;
    float d = layout && inv > 0.f ? 1.f / inv : a / 127.f;
    int q = a > 0 && isfinite(a) ? int(roundf(layout ? v * inv : v / d)) : 0;
    store_wave(q, d, out, k, layout, stride, row, g);
}

// Q8_1 with ties to even. Preserve the rounded codes and scale. Offset
// formats such as IQ1_S and Q4_1 also consume the scaled sum in ds.y.
template<bool StoredScale = false>
__device__ __forceinline__ void pack_even(float v, block_q8_1 &out) {
    const U lane = threadIdx.x % 32;
    float peak = isfinite(v) ? fabsf(v) : INFINITY;
    for (U j = 16; j; j /= 2) peak = fmaxf(peak, __shfl_xor(peak, j, 32));
    const float scale = peak / 127.f;
    const float d = StoredScale ? __half2float(__float2half(scale)) : scale;
    const int q = d > 0.f && isfinite(d) ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    const int sum = warp_reduce_sum<32, true>(q);
    if (!lane) out.ds = __halves2half2(__float2half(d), __float2half(d * sum));
    out.qs[lane] = static_cast<signed char>(q);
}

// GGML Q2_K D2S6: two scales and six partial sums per 128-value strip. The
// workgroup owns one strip, 128 threads wide.
__device__ inline void pack_strip(float a, block_q8_1 *out, U stride, U row, U strip) {
    __shared__ float peaks[4];
    U t = threadIdx.x, l = t%32;
    float m = warp_reduce_max<32>(isfinite(a) ? fabsf(a) : INFINITY);
    if (!l) peaks[t/32] = m;
    __syncthreads();
    float d = fmaxf(m, peaks[(t/32)^1])/127.f;
    int q = d > 0 && isfinite(d) ? int(roundf(a/d)) : 0;
    auto &b = reinterpret_cast<block_q8_1_mmq *>(out)[strip*stride+row];
    b.qs[t] = q;
    float s = q*d; // NaN for a nonfinite strip
    for (U j=8; j; j/=2) s += __shfl_xor(s, j, 32);
    if (!(t%64)) b.d2s6[t/64] = d;
    if (t<96 && !(t%16)) b.d2s6[2+t/16] = s;
}

// A stored Q8_K block has one FP32 scale for eight Q8_1 activation
// groups. The auxiliary sums remain in the model and are not needed here.
template<> struct ggml_cuda_type_traits<GGML_TYPE_Q8_K> {
    static constexpr int qk = 256, qi = 32;
};
#define VDR_Q8_K_Q8_1_MMVQ 1
__device__ inline float vec_dot_q8_K_q8_1(const void *w, const block_q8_1 *x, U index, U lane) {
    const auto &b = static_cast<const block_q8_K *>(w)[index];
    const auto &a = x[lane / 4];
    int sum = 0;
    #pragma unroll
    for (int j=0; j<8; ++j)
        sum += int(b.qs[8*lane+j]) * int(a.qs[8*(lane%4)+j]);
    return b.d * __low2float(a.ds) * sum;
}

// Adapt the ncols_dst loop from llama.cpp 65c9b158 mmvq.cu. One output row for
// N activation rows, which share its weight blocks. `Lanes` threads split the
// row and add their dots in increasing block order, so the caller's reduction
// alone decides the rounding. `at` gives the first block of an activation row.
template <ggml_type T, int VDR, auto dot, int N, int Lanes, int Unroll, bool StoredScale = false, class At>
__device__ __forceinline__ void row_sums(const void *w, const block_q8_1 *x, U k, U offset, U lane, At at,
                                         float (&sum)[N]) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr bool full = StoredScale && spud_quant::affine<T>;
    constexpr int per = full ? 1 : ggml_cuda_type_traits<T>::qi / VDR;
    static_assert(Lanes % per == 0);
#pragma unroll Unroll
    for (U b = lane / per; b < k / qk; b += Lanes / per) {
        if constexpr (full) {
            const spud_quant::AffineGroup<T> decoded(w, offset + b);
#pragma unroll
            for (int j = 0; j < N; ++j) sum[j] += decoded.dot(x[at(j) + b]);
#ifdef SPUD_MATRIX_TRIAL
        } else if constexpr (N > 1 && spud_quant::Prepared<T>::reuse) {
            static_assert(per * 32 == qk);
            const U group = lane % per;
            const typename spud_quant::Prepared<T>::Group decoded(w, offset + b, group);
#pragma unroll
            for (int j = 0; j < N; ++j)
                sum[j] += decoded.dot(x[at(j) + b * per + group]);
#endif
        } else {
#pragma unroll
            for (int j = 0; j < N; ++j)
                sum[j] += dot(w, x + at(j) + b * (qk / 32), offset + b, VDR * (lane % per));
        }
    }
}

// The verifier shares weight blocks across columns with the serial wave
// reduction tree.
template <ggml_type T, int VDR, auto dot, int N = 1, bool Gate = false>
__device__ inline void spud_mmvq(const void *w, const block_q8_1 *x, float *out, U k, U rows, U expert, U bx = blockIdx.x,
                                 U src = 0x03020100, U dst = 0x03020100) {
    static_assert(N >= 1 && N <= 4);
    U row = bx * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    U offset = (row + expert * rows) * (k / ggml_cuda_type_traits<T>::qk);
    float sum[N] = {};
    // Overlap Q8_0 weight and activation loads in short verification
    // windows. Keep each lane's FP32 additions in increasing block order.
    // Window gate/up reads consecutive native blocks from either VRAM
    // or mapped host memory. Issue the next independent load early. Single
    // rows do the same, which is 2% of Muse's decode.
    constexpr bool pair = Gate && (T == GGML_TYPE_IQ4_XS || T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K);
    constexpr int Unroll = T == GGML_TYPE_Q8_0 && N > 1 ? 4 : (pair || N == 1 ? 2 : 1);
    row_sums<T, VDR, dot, N, 32, Unroll>(w, x, k, offset, lane,
                                         [=](int j) { return ((src >> (8*j)) & 255)*(k/32); }, sum);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float v = wave_sum(sum[j]);
        if (!lane) out[((dst >> (8*j)) & 255)*rows + row] = v;
    }
}

#define WINDOW_MV(name, type, dot) \
    KERNEL void window_##name(const void *w, const block_q8_1 *x, float *out, U k, U rows, U n) { \
        const U start = 4 * blockIdx.y; \
        if (blockIdx.x * 4 + threadIdx.x / 32 >= rows) return; \
        x += start * (k / 32); \
        out += start * rows; \
        if (n - start >= 4) \
            spud_mmvq<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1, 4>(w, x, out, k, rows, 0); \
        else if (n - start == 3) \
            spud_mmvq<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1, 3>(w, x, out, k, rows, 0); \
        else if (n - start == 2) \
            spud_mmvq<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1, 2>(w, x, out, k, rows, 0); \
        else \
            spud_mmvq<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1>(w, x, out, k, rows, 0); \
    }

#define MMVQ(name, type, dot) \
    KERNEL void mmvq_##name(const void *w, const block_q8_1 *x, float *out, U k, U rows, \
                            unsigned long long ids, U broadcast) { \
        U p = blockIdx.y; \
        if (blockIdx.x * 4 + threadIdx.x / 32 >= rows) return; \
        spud_mmvq<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1>( \
            w, x + (broadcast ? 0 : p) * (k / 32), out + p * rows, k, rows, (ids >> (8 * (p%8))) & 255); \
    }

// Reuse the ordered vector dot for each pair in a prompt descriptor.
// This generic path consumes layout 0 and does not require an MMQ repack.
#define PROMPT_MV(name, type, dot) \
    KERNEL void prompt_##name(const void *w, const block_q8_1 *x, float *out, U k, U rows, \
                              U n, U, const uint3 *tiles) { \
        if (blockIdx.x * 4 + threadIdx.x / 32 >= rows) return; \
        const U start = blockIdx.y*64; \
        const uint3 t = tiles ? tiles[blockIdx.y] : make_uint3(0, start, min(64u,n-start)); \
        for (U p=t.y; p<t.y+t.z; ++p) \
            spud_mmvq<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1>( \
                w, x+p*(k/32), out+p*rows, k, rows, t.x); \
    }
