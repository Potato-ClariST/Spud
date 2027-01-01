#pragma once
// FP16 dense projections from p16_pack. The packed activation ABI, per-code
// rounding, K16 accumulation and FP32 output convention are those of p16.
// There are no model names, tensor labels or calibration choices here.
#include "prompt16.hpp"

namespace spud::projection {
using p16::B;
using p16::F8;
using p16::H;
using p16::H8;

// Rows and tokens are counts of 16-wide WMMA fragments per wave. Each
// thread decodes one Q5_K stripe or one Q8_0 block in the common shapes.
// K64 halves the ping-pong buffer footprint for compact launch shapes.
// D may supply another storage format. It must implement the p16::Decoder
// row_bytes/fetch/decode interface and publish the same scaled FP16 panel.
template<U Format, U Rows, U Tokens, U Waves, U Segment, bool LdsOnly = false, U Ahead = 1,
         class D = p16::Decoder<Format, 16*Rows, Segment, 32*Waves>>
struct Product {
    static_assert(Segment == 64 || Segment == 128 || Segment == 256);
    static_assert(!std::is_same_v<D, p16::Decoder<Format, 16*Rows, Segment, 32*Waves>>
                  || Format == p16::Q8_0 || (Format == p16::Q5_K && Segment == 256)
                  || (Rows == 4 && Waves == 8 && Segment == 128 &&
                      (Format == p16::Q4_K || Format == p16::Q5_K ||
                       Format == p16::Q6_K || Format == p16::IQ4_XS)));
    static constexpr U Height = 16*Rows, Span = 16*Tokens, Threads = 32*Waves;
    static constexpr U Steps = Segment/16, Banks = Segment == 256 ? 1 : 2;
    using Panel = H[Steps][Height][16];
    using Sum = F8[Rows][Tokens];
    using Decoder = D;

    // This workgroup exchanges only LDS writes. Global weights and packed
    // inputs are read-only. Every output slot has a single writer and no
    // consumer in this kernel. Retain release/acquire ordering for LDS.
    __device__ __forceinline__ static void sync() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
        if constexpr (LdsOnly) __barrier(__CLK_LOCAL_MEM_FENCE);
        else __syncthreads();
#else
        __syncthreads();
#endif
    }

    // The last partial wave receives a contiguous window from the end of
    // the input. Every other wave retains its original packed token offset.
    // Advance the activation queue by a single K16 on each iteration.
    __device__ __forceinline__ static void stream(const Panel &panel, const H *base,
                                                   Sum &sum, U count, U tid) {
        const U c = tid%16, hi = tid%32/16;
        auto load = [&](U k, H8 (&u)[Tokens]) {
            const H *p = base + size_t(k)*count*16;
#pragma unroll
            for (U t = 0; t < Tokens; ++t) u[t] = *reinterpret_cast<const H8 *>(p + t*256);
        };
        static_assert(Ahead > 0 && Ahead < Steps);
        H8 u[Ahead][Tokens];
#pragma unroll
        for (U k = 0; k < Ahead; ++k) load(k, u[k]);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (U k = 0; k < Steps; ++k) {
            H8 v[Rows], next[Tokens];
            if (k+Ahead < Steps) load(k+Ahead, next);
#pragma unroll
            for (U r = 0; r < Rows; ++r) v[r] = *reinterpret_cast<const H8 *>(&panel[k][r*16+c][8*hi]);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (U r = 0; r < Rows; ++r)
#pragma unroll
                for (U t = 0; t < Tokens; ++t) sum[r][t] = p16::mma(u[k%Ahead][t], v[r], sum[r][t]);
            __builtin_amdgcn_sched_barrier(0);
            if (k+Ahead < Steps)
#pragma unroll
                for (U t = 0; t < Tokens; ++t) u[k%Ahead][t] = next[t];
        }
    }

    // Less than one wave of tokens in the entire input. Wave zero consumes
    // masked lanes while every wave participates in the weight decoder.
    __device__ __forceinline__ static void tiny(const Panel &panel, const H *base,
                                                 Sum &sum, U count, U tid) {
        const U c = tid%16, hi = tid%32/16;
#pragma unroll 2
        for (U k = 0; k < Steps; ++k) {
            H8 u[Tokens], v[Rows];
#pragma unroll
            for (U t = 0; t < Tokens; ++t) {
                const U tok = min(t*16+c, count-1);
                u[t] = *reinterpret_cast<const H8 *>(base + (size_t(k)*count+tok)*16 + 8*hi);
            }
#pragma unroll
            for (U r = 0; r < Rows; ++r) v[r] = *reinterpret_cast<const H8 *>(&panel[k][r*16+c][8*hi]);
#pragma unroll
            for (U r = 0; r < Rows; ++r)
#pragma unroll
                for (U t = 0; t < Tokens; ++t) sum[r][t] = p16::mma(u[t], v[r], sum[r][t]);
        }
    }

    template<bool Whole>
    __device__ __forceinline__ static void write(float *out, const Sum &sum, U rows, U row0,
                                                  U tok0, U begin, U end, U tid) {
        const U c = tid%16, hi = tid%32/16;
#pragma unroll
        for (U t = 0; t < Tokens; ++t)
#pragma unroll
            for (U e = 0; e < 8; ++e) {
                const U slot = t*16 + hi*8 + e;
                if (!Whole && (slot < begin || slot >= end)) continue;
                const size_t off = size_t(tok0 + slot)*rows + row0 + c;
#pragma unroll
                for (U r = 0; r < Rows; ++r)
                    if (Whole || row0 + c + r*16 < rows)
                        out[off + 16*r] = p16::settle(sum[r][t][e]*p16::OUT);
            }
    }

    template<bool Slide, U Pitch = Waves*Span>
    __device__ __forceinline__ static void run(const B *__restrict__ data, const H *__restrict__ x,
                                                float *__restrict__ out, U rows, U cols, U count,
                                                U first, Panel (&tile)[Banks], U token_start = 0) {
        const U tid = threadIdx.x, row0 = first + blockIdx.x*Height;
        const U own = token_start + blockIdx.y*Pitch + (tid/32)*Span;
        if (!count || !cols || row0 >= rows) return;
        const U tok0 = Slide ? min(own, count-Span) : 0;
        const size_t stride = Decoder::row_bytes(cols);
        Sum sum = {};
        Decoder w;
        w.fetch(data, stride, row0, rows, 0, tid);
        if constexpr (Banks == 2) w.decode(0, tid, tile[0]);
#pragma unroll 1
        for (U j = 0; j < cols; j += Segment) {
            const U at = (j/Segment)%Banks;
            if constexpr (Banks == 1) w.decode(j, tid, tile[0]);
            sync();
            if (j + Segment < cols) w.fetch(data, stride, row0, rows, j + Segment, tid);
            if (own < count) {
                const H *base = x + size_t(j)*count;
                if constexpr (Slide)
                    stream(tile[at], base + size_t(tok0 + tid%16)*16 + 8*(tid%32/16), sum, count, tid);
                else
                    tiny(tile[at], base, sum, count, tid);
            }
            if constexpr (Banks == 2) {
                // The next barrier publishes the filled bank and retires
                // the current bank. No inactive wave can skip that barrier.
                if (j + Segment < cols) w.decode(j + Segment, tid, tile[at ^ 1]);
            } else {
                sync();
            }
        }
        if (own >= count) return;
        if (Slide && own == tok0 && rows - row0 >= Height)
            write<true>(out, sum, rows, row0, tok0, 0, Span, tid);
        else
            write<false>(out, sum, rows, row0, tok0, own - tok0, Slide ? Span : count, tid);
    }

    __device__ __forceinline__ static void launch(const B *data, const H *x, float *out,
                                                   U rows, U cols, U count, U first) {
        __shared__ __align__(16) Panel tile[Banks];
        if (count >= Span) run<true>(data, x, out, rows, cols, count, first, tile);
        else run<false>(data, x, out, rows, cols, count, first, tile);
    }
};
// Only the final workgroup may use a narrower wave. Its starting token
// remains based on the full workgroup pitch. Both layouts use the same LDS.
template<U Format, U Segment, bool Local, U Ahead>
__device__ __forceinline__ void edge(const B *data, const H *x, float *out,
                                      U rows, U cols, U count, U first) {
    using Bulk = Product<Format, 4, 4, 8, Segment, Local, Ahead>;
    using Tail = Product<Format, 4, 2, 8, Segment, Local, Ahead>;
    using Panel = typename Bulk::Panel;
    __shared__ __align__(16) Panel tile[Bulk::Banks];
    const U origin = blockIdx.y*512;
    if (origin >= count) return;
    if (count - origin > 256)
        Bulk::template run<true, 512>(data, x, out, rows, cols, count, first, tile);
    else if (count >= Tail::Span)
        Tail::template run<true, 512>(data, x, out, rows, cols, count, first, tile);
    else
        Tail::template run<false, 512>(data, x, out, rows, cols, count, first, tile);
}
} // namespace spud::projection

#ifndef SPUD_PROJECTION_TEMPLATE_ONLY
// All symbols use 256 threads, 64 output rows and the same seven arguments
// as p16_q5. The token tile is 512 for stream and 256 for short.
#define SPUD_PROJECTION(name, format, tokens, segment, local, depth) \
    KERNEL __launch_bounds__(256) void name(const unsigned char *data, const _Float16 *x, float *out, \
                                             U rows, U cols, U count, U first) { \
        spud::projection::Product<p16::format, 4, tokens, 8, segment, local, depth>::launch( \
            data, x, out, rows, cols, count, first); \
    }
SPUD_PROJECTION(sp_proj_q5_stream, Q5_K, 4, 256, false, 1)
SPUD_PROJECTION(sp_proj_q5_short,  Q5_K, 2, 256, false, 1)
SPUD_PROJECTION(sp_proj_q8_stream, Q8_0, 4, 128, false, 1)
SPUD_PROJECTION(sp_proj_q8_short,  Q8_0, 2, 128, false, 1)
#ifdef SPUD_PROJECTION_EXPERIMENTS
SPUD_PROJECTION(sp_proj_q5_local, Q5_K, 4, 256, true, 1)
SPUD_PROJECTION(sp_proj_q8_local, Q8_0, 4, 128, true, 1)
SPUD_PROJECTION(sp_proj_q5_ahead, Q5_K, 4, 256, true, 2)
SPUD_PROJECTION(sp_proj_q8_ahead, Q8_0, 4, 128, true, 2)
#define SPUD_PROJECTION_EDGE(name, format, segment) \
    KERNEL __launch_bounds__(256) void name(const unsigned char *data, const _Float16 *x, float *out, \
                                             U rows, U cols, U count, U first) { \
        spud::projection::edge<p16::format, segment, false, 1>(data, x, out, rows, cols, count, first); \
    }
SPUD_PROJECTION_EDGE(sp_proj_q5_edge, Q5_K, 256)
SPUD_PROJECTION_EDGE(sp_proj_q8_edge, Q8_0, 128)
#undef SPUD_PROJECTION_EDGE
SPUD_PROJECTION(sp_proj_q5_mini, Q5_K, 1, 256, false, 1)
SPUD_PROJECTION(sp_proj_q8_mini, Q8_0, 1, 128, false, 1)
#endif
#undef SPUD_PROJECTION
#endif
