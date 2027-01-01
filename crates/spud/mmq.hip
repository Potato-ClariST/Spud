#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#ifdef __HIP_DEVICE_COMPILE__
// Adapted from ggml-cuda/{mmvq.cu,quantize.cu,mmq.cuh}, llama.cpp 65c9b158.
// Copyright (c) 2023-2026 The ggml authors, MIT. See THIRD_PARTY.md.
// The device-only build reuses the upstream dot, tile loader, WMMA and
// writeback implementations. No ggml allocator, graph or stream is required.
#define GGML_USE_HIP
#include "ggml-cuda/mmq.cuh"

#if !defined(RDNA4) || !defined(AMD_WMMA_AVAILABLE)
#error The Spud MMQ specializations require RDNA4 WMMA
#endif

#ifdef SPUD_REPLAY
// The generic GLU epilogue pairs two halves of one lane's accumulator.
// gfx12 WMMA128 C is J-major: lane j owns rows 0..7, lane j+16 owns
// rows 8..15 of the same column. The latter are gate rows. Exchange
// before masking the tail so every live up lane reads its gate partner.
template <>
__device__ __forceinline__ void ggml_cuda_mmq_write_back_mma<GGML_TYPE_IQ4_XS, 16, false, GGML_PREC_Q8, true>(
        const float *sum, const int *ids, float *dst, const float *, int stride, int, int count,
        ggml_glu_op op, float limit, const float *, const float *) {
    static_assert(ggml_cuda_mmq_get_rows_per_warp(GGML_TYPE_IQ4_XS, 16, false, GGML_PREC_Q8) == 16);
    static_assert(GGML_CUDA_MMQ_FUSION_ROWS == 8);
    const int lane = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float gate = __shfl_xor(sum[i], 16, 32);
        if (lane < count)
            dst[ids[lane] * stride + threadIdx.y * 8 + i] = ggml_cuda_op_glu_single(op, gate, sum[i], limit);
    }
}
#endif

// Same force-tiling path as mul_mat_q. Sorted pairs are already contiguous,
// so the scatter is the identity. Each uint3 names expert, first pair, length.
template <ggml_type T, int J, bool tail, bool fused = false>
__device__ void spud_mmq(const char *w, const block_q8_1_mmq *x, float *out, U k, U rows, U n, U stride,
                         const uint3 *tiles, const char *gate = nullptr) {
    constexpr auto cfg = ggml_cuda_mmq_get_config(T, J, tail, GGML_PREC_Q8);
    static_assert(cfg.I == (J==128 ? 128 : 64) && cfg.nthreads == cfg.I*2 && cfg.K_vram == 256);
    static_assert(
        4 * (J + GGML_PAD(J * MMQ_TILE_Y_K, cfg.nthreads) + cfg.I * ggml_cuda_mmq_get_sram_stride(cfg.sram_layout)) <=
        (J==128 ? (T==GGML_TYPE_IQ2_S ? 61952 : 61440) : (T==GGML_TYPE_Q2_K?35072:32768)));
    extern __shared__ int ids_dst_shared[];
    const U j = threadIdx.y * 32 + threadIdx.x;
    if (j < J) ids_dst_shared[j] = j;
    __syncthreads();
    // The fused loader interleaves equal-sized up and gate row groups
    // within one 64-row tile. Write back 32 SwiGLU outputs per block.
    const U first = blockIdx.y * J;
    U row = blockIdx.x * (fused ? cfg.I / 2 : cfg.I);
    // In a paired (unfused) launch the second half of X writes the
    // independent up rows immediately after gate. Keep the FP32 epilogue.
    if (!fused && gate && row >= rows) {
        row -= rows;
        w = gate;
        out += n * rows;
    }
    const uint3 tile = tiles ? tiles[blockIdx.y] : make_uint3(0, first, min(U(J), n - first));
    const U blocks = k / ggml_cuda_type_traits<T>::qk;
    mul_mat_q_process_tile<T, J, tail, false, GGML_PREC_Q8, fused>(
        w, gate, (tile.x * rows + row) * blocks, reinterpret_cast<const int *>(x + tile.y), ids_dst_shared,
        out + tile.y * rows + row, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0, nullptr, nullptr, blocks, stride,
        rows, rows - row - 1, tile.z, 0, blocks);
}

#define SPUD_QUANT(name, type, dot, width, tail)                                                             \
    KERNEL void mmq_##name(const char *w, const block_q8_1_mmq *x, float *out, U k, U rows, U n, U stride,   \
                           const uint3 *tiles) {                                                             \
        spud_mmq<GGML_TYPE_##type, width, tail>(w, x, out, k, rows, n, stride, tiles);                       \
    }

SPUD_QUANT(q8, Q8_0, q8_0, 64, true)
SPUD_QUANT(q5, Q5_K, q5_K, 64, false)
SPUD_QUANT(q6, Q6_K, q6_K, 64, false)
SPUD_QUANT(iq3, IQ3_S, iq3_s, 16, false)
SPUD_QUANT(iq4, IQ4_XS, iq4_xs, 16, false)
SPUD_QUANT(q4, Q4_K, q4_K, 16, false)

#define EXPERT_MMQ(name, type, width) \
    KERNEL void mmq_##name(const char *w, const block_q8_1_mmq *x, float *out, U k, U rows, U n, \
                           U stride, const uint3 *tiles) { \
        spud_mmq<GGML_TYPE_##type, width, false>(w, x, out, k, rows, n, stride, tiles); \
    }
EXPERT_MMQ(op_8, IQ4_NL, 64)
EXPERT_MMQ(op_13, Q4_0, 64)
EXPERT_MMQ(op_14, Q4_1, 64)
EXPERT_MMQ(op_15, Q5_0, 64)
EXPERT_MMQ(op_16, Q5_1, 64)
EXPERT_MMQ(op_17, Q2_K, 64)
EXPERT_MMQ(op_18, Q3_K, 64)
EXPERT_MMQ(op_19, MXFP4, 64)
EXPERT_MMQ(op_20, IQ2_XXS, 64)
EXPERT_MMQ(op_21, IQ2_XS, 64)
EXPERT_MMQ(op_22, IQ1_S, 64)
EXPERT_MMQ(op_24, NVFP4, 64)
EXPERT_MMQ(iq3xxs_16, IQ3_XXS, 16)
EXPERT_MMQ(iq2s_16, IQ2_S, 16)
EXPERT_MMQ(iq2xs_16, IQ2_XS, 16)
EXPERT_MMQ(iq2xxs_16, IQ2_XXS, 16)
EXPERT_MMQ(q8_16, Q8_0, 16)
EXPERT_MMQ(q5_16, Q5_K, 16)
EXPERT_MMQ(q6_16, Q6_K, 16)
EXPERT_MMQ(iq3_64, IQ3_S, 64)
EXPERT_MMQ(iq3xxs_64, IQ3_XXS, 64)
EXPERT_MMQ(iq2s_64, IQ2_S, 64)
EXPERT_MMQ(dense_iq3xxs_128, IQ3_XXS, 128)
EXPERT_MMQ(dense_iq3s_128, IQ3_S, 128)
EXPERT_MMQ(dense_iq2s_128, IQ2_S, 128)
EXPERT_MMQ(iq4_64, IQ4_XS, 64)
EXPERT_MMQ(q4_64, Q4_K, 64)
// Only full dense grids use 128 columns. The expert guard is still 64.
EXPERT_MMQ(dense_q8_128, Q8_0, 128)
EXPERT_MMQ(dense_q5_128, Q5_K, 128)
EXPERT_MMQ(dense_q6_128, Q6_K, 128)
EXPERT_MMQ(dense_q4_128, Q4_K, 128)
EXPERT_MMQ(q8_full, Q8_0, 64)

// The 64-column scheduler already supplies the absolute first pair and
// live count. Every wave in a block takes the same path, including barriers.
// The guard after the last packed row remains sized for a 64-column load.
template <ggml_type T>
__device__ __forceinline__ void adaptive_mmq(const char *w, const block_q8_1_mmq *x, float *out,
                                            U k, U rows, U n, U stride, const uint3 *tiles, const char *up) {
    const U live = tiles[blockIdx.y].z;
    if (live <= 16)
        spud_mmq<T, 16, false>(w, x, out, k, rows, n, stride, tiles, up);
    else if (live <= 32)
        spud_mmq<T, 32, false>(w, x, out, k, rows, n, stride, tiles, up);
    else
        spud_mmq<T, 64, false>(w, x, out, k, rows, n, stride, tiles, up);
}

#ifdef SPUD_TEST
#define ADAPTIVE_MMQ(name, type) \
    KERNEL void mmq_##name##_adaptive(const char *w, const block_q8_1_mmq *x, float *out, U k, U rows, \
                                     U n, U stride, const uint3 *tiles, const char *up) { \
        adaptive_mmq<GGML_TYPE_##type>(w, x, out, k, rows, n, stride, tiles, up); \
    }
ADAPTIVE_MMQ(q4, Q4_K)
ADAPTIVE_MMQ(q5, Q5_K)
ADAPTIVE_MMQ(q6, Q6_K)
#endif

// Specialized RDNA4 path. Static LDS follows GGML's actual layout for T,J.
// The indexed gate/up variant reads packed token blocks directly, without
// materializing a second 2048-wide operand for each selected expert.
template <ggml_type T, int J, bool indexed, bool dense = false, bool tail = false>
__device__ __forceinline__ void expert_tile(const char *w, const block_q8_1_mmq *x, float *out,
        U k, U rows, U n, U stride, const uint3 *tiles, const char *up, const U *pairs) {
    constexpr auto cfg = ggml_cuda_mmq_get_config(T, J, tail, GGML_PREC_Q8);
    static_assert(cfg.I == (J == 128 ? 128 : 64) && cfg.nthreads == 2*cfg.I && cfg.K_vram == 256);
    constexpr U qk = ggml_cuda_type_traits<T>::qk;
    static_assert((qk == 256 || (dense && qk == 32)) && QK8_1_MMQ == 128);
    static_assert(sizeof(block_q8_1_mmq) == MMQ_TILE_Y_K*sizeof(int) && MMQ_TILE_Y_K == 36);
    constexpr auto load = ggml_cuda_mmq_get_load_tiles<T,J,tail,GGML_PREC_Q8,false>();
    constexpr auto dot = ggml_cuda_mmq_get_vec_dot<T,J,tail,GGML_PREC_Q8>();
    constexpr auto write = ggml_cuda_mmq_get_write_back<T,J,tail,GGML_PREC_Q8,false>();
    __shared__ int ids[J];
    __shared__ int a[cfg.I * ggml_cuda_mmq_get_sram_stride(cfg.sram_layout)];
    __shared__ __align__(16) int b[GGML_PAD(J*MMQ_TILE_Y_K, cfg.nthreads)];
    const U tid = threadIdx.y*32 + threadIdx.x;
    const U first = blockIdx.y * J;
    const uint3 tile = dense ? make_uint3(0, first, min(U(J), n-first)) : tiles[blockIdx.y];
    U row = blockIdx.x*cfg.I;
    if (up && row >= rows) {
        row -= rows;
        w = up;
        out += n*rows;
    }
    if (tid < J) ids[tid] = tid;
    const U blocks = k/qk;
    float sum[J*cfg.I/cfg.nthreads] = {};
    for (U kb = 0; kb < k/256; ++kb) {
        load(w, nullptr, a, (tile.x*rows+row)*blocks+kb*(256/qk), rows-row-1, blocks);
#pragma unroll
        for (U half = 0; half < 2; ++half) {
            const auto *src = x + (2*kb+half)*stride;
            if constexpr (indexed) {
#pragma unroll
                for (U i=0; i<J*9; i+=cfg.nthreads) {
                    const U p = i+tid;
                    if (p < J*9) {
                        const U token = p/9 < tile.z ? pairs[tile.y+p/9] >> 8 : 0;
                        reinterpret_cast<uint4 *>(b)[p] = reinterpret_cast<const uint4 *>(src+token)[p%9];
                    }
                }
            } else if constexpr (J == 128 && !dense) {
                // The standard pack has only 64 guard rows. Mask the last
                // incomplete 128-column run instead of increasing scratch.
#pragma unroll
                for (U i=0; i<J*MMQ_TILE_Y_K; i+=cfg.nthreads)
                    b[i+tid] = i+tid < tile.z*MMQ_TILE_Y_K ?
                        reinterpret_cast<const int *>(src+tile.y)[i+tid] : 0;
            } else {
#pragma unroll
                for (U i=0; i<J*MMQ_TILE_Y_K; i+=cfg.nthreads)
                    b[i+tid] = reinterpret_cast<const int *>(src+tile.y)[i+tid];
            }
            __syncthreads();
            dot(a, b, sum, half*MMQ_TILE_NE_K);
            __syncthreads();
        }
    }
    write(sum, ids, out+tile.y*rows+row, nullptr, rows, rows-row-1, tile.z,
          GGML_GLU_OP_SWIGLU, 0, nullptr, nullptr);
}

// Dense 128-column launches cover only complete tiles. The caller
// dispatches any trailing rows separately with the 64-column kernel.
#define STATIC_DENSE(name, type, width, tail) \
    KERNEL void mmq_tile_dense_##name(const char *w, const block_q8_1_mmq *x, float *out, U k, U rows, \
        U n, U stride, const uint3 *) { \
        expert_tile<GGML_TYPE_##type, width, false, true, tail>(w, x, out, k, rows, n, stride, nullptr, nullptr, nullptr); \
    }
STATIC_DENSE(q8_64, Q8_0, 64, false)
STATIC_DENSE(q5_128, Q5_K, 128, false)
STATIC_DENSE(q6_128, Q6_K, 128, false)
#undef STATIC_DENSE

#define EXPERT_TILE(name, type, width, indexed) \
    KERNEL void mmq_tile_##name##_##width(const char *w, const block_q8_1_mmq *x, float *out, U k, U rows, \
        U n, U stride, const uint3 *tiles, const char *up, const U *pairs) { \
        expert_tile<GGML_TYPE_##type, width, indexed>(w, x, out, k, rows, n, stride, tiles, up, pairs); \
    }
#define EXPERT_WIDTHS(name, type) \
    EXPERT_TILE(name, type, 16, false) \
    EXPERT_TILE(name, type, 32, false) \
    EXPERT_TILE(name, type, 64, false) \
    EXPERT_TILE(name##_idx, type, 16, true) \
    EXPERT_TILE(name##_idx, type, 32, true) \
    EXPERT_TILE(name##_idx, type, 64, true)
EXPERT_TILE(iq4, IQ4_XS, 64, false)
EXPERT_TILE(iq4_idx, IQ4_XS, 64, true)
EXPERT_WIDTHS(q4, Q4_K)
EXPERT_WIDTHS(q5, Q5_K)
EXPERT_WIDTHS(q6, Q6_K)
#ifdef SPUD_REPLAY
EXPERT_TILE(q4, Q4_K, 128, false)
EXPERT_TILE(q5, Q5_K, 128, false)
EXPERT_TILE(q6, Q6_K, 128, false)
#endif
#undef EXPERT_WIDTHS
#undef EXPERT_TILE
#ifdef SPUD_REPLAY
EXPERT_MMQ(iq4_32, IQ4_XS, 32)
EXPERT_MMQ(q4_32, Q4_K, 32)

KERNEL void mmq_iq4_glu(const char *up, const block_q8_1_mmq *x, float *out, U k, U rows, U n,
                        U stride, const uint3 *tiles, const char *gate) {
    spud_mmq<GGML_TYPE_IQ4_XS, 16, false, true>(up, x, out, k, rows, n, stride, tiles, gate);
}
#endif

#endif
