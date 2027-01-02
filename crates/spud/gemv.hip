#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Each wave owns one output. V2 stores contiguous quantization blocks.
using Byte = unsigned char;

struct Block {
    const Byte *data;
    __device__ unsigned operator[](unsigned i) const { return data[i]; }
    __device__ float scale(unsigned i) const {
        return __half2float(__ushort_as_half((*this)[i] | ((*this)[i+1] << 8)));
    }
};

__device__ float weight(unsigned type, Block b, unsigned i) {
    unsigned group = i / 32, lane = i % 32;
    if (type == 9) {
        const unsigned d = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24);
        return __uint_as_float(d) * static_cast<signed char>(b[4+i]);
    }
    if (type == 3) return b.scale(0) * static_cast<signed char>(b[2 + i]);
    if (type == 4 || type == 5) {
        unsigned scale, minimum;
        if (group < 4) {
            scale = b[group + 4] & 63;
            minimum = b[group + 8] & 63;
        } else {
            unsigned shared = b[group + 8];
            scale = (shared & 15) + ((b[group] >> 6) << 4);
            minimum = (shared >> 4) + ((b[group + 4] >> 6) << 4);
        }
        unsigned offset = type == 4 ? 16 : 48;
        unsigned value = (b[offset + (group / 2) * 32 + lane] >> (4 * (group % 2))) & 15;
        if (type == 5) value |= ((b[16 + lane] >> group) & 1) << 4;
        return b.scale(0) * (scale * value) - b.scale(2) * minimum;
    }
    if (type == 6) {
        unsigned lo = b[(i / 128) * 64 + i % 64] >> ((group & 2) * 2);
        unsigned hi = b[128 + (i / 128) * 32 + lane] >> (2 * (group % 4));
        int value = int((lo & 15) | ((hi & 3) << 4)) - 32;
        return b.scale(208) * (static_cast<signed char>(b[192 + i/16]) * value);
    }
    constexpr int levels[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    if (type == 8) {
        unsigned index = (b[2 + lane%16] >> (4 * (lane/16))) & 15;
        return b.scale(0) * levels[index];
    }
    int low = (b[4 + group/2] >> (4 * (group % 2))) & 15;
    int high = (b[2 + group/4] >> (2 * (group % 4))) & 3;
    unsigned index = (b[8 + 16*group + lane%16] >> (4 * (lane/16))) & 15;
    return b.scale(0) * ((low + 16*high - 32) * levels[index]);
}

__device__ float matrix_weight(const Byte *data, unsigned row, unsigned j,
                              unsigned cols, unsigned type, unsigned elements, unsigned bytes) {
    size_t index = size_t(row) * cols + j;
    float v;
    if (type == 0) v = reinterpret_cast<const float *>(data)[index];
    else if (type == 1) v = __half2float(reinterpret_cast<const __half *>(data)[index]);
    else if (type == 2) v = __uint_as_float(unsigned(reinterpret_cast<const unsigned short *>(data)[index]) << 16);
    else {
        size_t block = index / elements;
        Block b{data + block * bytes};
        v = weight(type, b, j % elements);
    }
    return v;
}

extern "C" __global__ void project(const Byte *data, const float *x, float *out,
                                  unsigned rows, unsigned cols, unsigned type,
                                  unsigned elements, unsigned bytes) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    unsigned lane = threadIdx.x % 32;
    float sum = 0;
    for (unsigned j = lane; j < cols; j += 32) {
        float v = matrix_weight(data, row, j, cols, type, elements, bytes);
        sum = fmaf(x[j], v, sum);
    }
    for (int distance = 16; distance; distance /= 2)
        sum += __shfl_down(sum, distance, 32);
    if (!lane) out[row] = sum;
}

// Resident matrices with contiguous quantization blocks. Keep project()'s
// lane ownership and FP32 reduction order. Only full four-row tiles enter.
template<unsigned Type, unsigned Bytes, unsigned K, unsigned Groups, unsigned Unroll,
         unsigned ExpertRows = 0>
__device__ void contiguous(const Byte *__restrict__ data, const float *__restrict__ x,
                           float *__restrict__ out) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if constexpr (ExpertRows) row %= ExpertRows;
    if constexpr (Type == 5) row = __builtin_amdgcn_readfirstlane(row);
    unsigned lane = threadIdx.x % 32;
    float sum = 0;
    constexpr unsigned blocks = K / (Groups * 32);
    static_assert(K % (Groups * 32) == 0 && blocks % Unroll == 0);
    #pragma unroll Unroll
    for (unsigned k = 0; k < blocks; ++k) {
        Block b{data + size_t(Bytes) * (size_t(blocks) * row + k)};
        #pragma unroll
        for (unsigned g = 0; g < Groups; ++g) {
            unsigned i = 32 * g + lane;
            sum = fmaf(x[Groups * 32 * k + i], weight(Type, b, i), sum);
        }
    }
    for (int distance = 16; distance; distance /= 2)
        sum += __shfl_down(sum, distance, 32);
    if (!lane) out[row] = sum;
}

extern "C" __global__ void project_q5(const Byte *data, const float *x, float *out) {
    contiguous<5, 176, 2048, 8, 4>(data, x, out);
}
// The Q5_K draft HC projection has 260 outputs, including four gates.
// Keep the FP32 dot order on this non-MMQ shape.
extern "C" __global__ void project_q5_hc(const Byte *data, const float *x, float *out) {
    contiguous<5, 176, 8192, 8, 4>(data, x, out);
}
extern "C" __global__ void project_q6(const Byte *data, const float *x, float *out) {
    contiguous<6, 210, 2048, 8, 4>(data, x, out);
}
extern "C" __global__ void project_q8_4096(const Byte *data, const float *x, float *out) {
    contiguous<3, 34, 4096, 1, 16>(data, x, out);
}
extern "C" __global__ void project_q8_2048(const Byte *data, const float *x, float *out) {
    contiguous<3, 34, 2048, 1, 16>(data, x, out);
}

// Per-pair GEMV indexing adapted from Niko1221/Strata 68d642db,
// engine/src/q4lite/q4_moe.cu (k_gemv). Copyright (c) 2026 Niko1221
// and the Strata contributors. MIT, see third_party/Strata/LICENSE.
// Flatten the pair grid and pass the one-token route list by value.
template<bool Down, bool Q5 = false, bool Q4Gate = false>
__device__ void routed(const Byte *weights, const float *x, float *out, unsigned long long ids,
                       const unsigned *routes = nullptr) {
    constexpr unsigned rows = Down ? 2048 : 512;
    const unsigned p = blockIdx.x / (rows / 4);
    const unsigned expert = routes ? routes[p] : (ids >> (8 * p)) & 255;
    const size_t stride = 4096 * (Q5 ? 176 : (Down || Q4Gate ? 144 : 136));
    const Byte *base = weights + expert * stride;
    if constexpr (Q5 && Down)
        contiguous<5, 176, 512, 8, 2, rows>(base, x + p * 512, out + p * rows);
    else if constexpr (Q5)
        contiguous<5, 176, 2048, 8, 4, rows>(base, x, out + p * rows);
    else if constexpr (Q4Gate)
        contiguous<4, 144, 2048, 8, 4, rows>(base, x, out + p * rows);
    else if constexpr (Down)
        contiguous<4, 144, 512, 8, 2, rows>(base, x + p * 512, out + p * rows);
    else
        contiguous<7, 136, 2048, 8, 4, rows>(base, x, out + p * rows);
}

extern "C" __global__ void routed_q5_gu(const Byte *data, const float *x, float *out, unsigned long long ids) {
    routed<false, true>(data, x, out, ids);
}
extern "C" __global__ void routed_q5_down(const Byte *data, const float *x, float *out, unsigned long long ids) {
    routed<true, true>(data, x, out, ids);
}

// Wide MTP heads use the same FP32 activation order as the generic reader.
template<unsigned Type, unsigned Bytes, unsigned Groups, bool Down>
__device__ void wide_draft(const Byte *w, const float *x, float *out, const unsigned *ids) {
    constexpr unsigned rows = Down ? 2048 : 512;
    constexpr unsigned k = Down ? 512 : 2048;
    unsigned rank = blockIdx.x / (rows / 4);
    w += size_t(ids[rank]) * (size_t(rows) * k / (32 * Groups) * Bytes);
    contiguous<Type, Bytes, k, Groups, 2, rows>(w, x + (Down ? rank * k : 0), out + rank * rows);
}
#define WIDE_DRAFT(suffix, type, bytes, groups) \
extern "C" __global__ void draft_gu_##suffix(const Byte *gate, const Byte *up, const float *x, float *out, const unsigned *ids) { \
    wide_draft<type,bytes,groups,false>(blockIdx.y ? up : gate, x, out + blockIdx.y*4096, ids); \
} \
extern "C" __global__ void draft_down_##suffix(const Byte *w, const float *x, float *out, const unsigned *ids) { \
    wide_draft<type,bytes,groups,true>(w,x,out,ids); \
}
WIDE_DRAFT(q6, 6, 210, 8)
WIDE_DRAFT(q8, 3, 34, 1)
WIDE_DRAFT(q8k, 9, 292, 8)
#undef WIDE_DRAFT

// Q4_K draft uses the same unquantized activation path as Q5_K.
extern "C" __global__ void draft_gu_q4(const Byte *gate, const Byte *up, const float *x, float *out,
                                       const unsigned *routes) {
    routed<false, false, true>(blockIdx.y ? up : gate, x, out + blockIdx.y * 4096, 0, routes);
}
extern "C" __global__ void draft_down_q4(const Byte *data, const float *x, float *out, const unsigned *routes) {
    routed<true>(data, x, out, 0, routes);
}

// The MTP layer is entirely local. Keep the device router's eight IDs in
// rank order and use the same Q5_K dots as the host-selected path.
extern "C" __global__ void draft_gu(const Byte *gate, const Byte *up, const float *x, float *out,
                                    const unsigned *routes) {
    routed<false, true>(blockIdx.y ? up : gate, x, out + blockIdx.y * 4096, 0, routes);
}
extern "C" __global__ void draft_down(const Byte *data, const float *x, float *out, const unsigned *routes) {
    routed<true, true>(data, x, out, 0, routes);
}

extern "C" __global__ void routed_iq4(const Byte *data, const float *x, float *out,
                                       unsigned long long ids) {
    routed<false>(data, x, out, ids);
}

extern "C" __global__ void routed_q4(const Byte *data, const float *x, float *out,
                                      unsigned long long ids) {
    routed<true>(data, x, out, ids);
}

#include "resident.hip"
#include "prefill.hip"

#ifdef __HIP_DEVICE_COMPILE__
#ifndef SPUD_CONTROL
#include "strata.hip"
#include "qsa.hip"
#ifdef SPUD_MATRIX_TRIAL
#define SPUD_PROMPT_COMPACT
#include "kernels/shared/prompt/conv.hpp"
#include "kernels/shared/prompt/scan.hpp"
#include "kernels/shared/gqa/gqa.hpp"
#include "kernels/shared/int8/hc.hpp"
#include "kernels/shared/int8/matrix.hpp"
#undef SPUD_PROMPT_COMPACT
#endif
// One diagnostic wave. Return raw per-lane fragments for the host to
// interpret independently. A and B arrive in ordinary row-major order.
#ifdef SPUD_TEST
extern "C" __global__ void probe_wmma12(const float *a, const float *b,
                                       const float *c, float *out, unsigned n) {
    unsigned lane = threadIdx.x, index = lane % 16;
    radiance::H x = {}, y = {};
    radiance::F z;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        unsigned k = (lane / 16) * 8 + i;
        if (index < n && k < n) {
            x[i] = a[index * 16 + k];
            y[i] = b[k * 16 + index];
        }
        z[i] = c[k * 16 + index];
    }
    auto product = radiance::wmma(x, y, z);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) out[lane * 8 + i] = product[i];
}
#endif
#include "ggml.hip"
#ifdef SPUD_MATRIX_TRIAL
// Match the contraction mode of row_sums and pair_row. The later strict
// sampling block changes Q8_K accumulations by a few low bits.
#include "kernels/shared/decode/wave_pair.hpp"
#include "kernels/shared/decode/verify.hpp"
#endif
#include "decode.hip"
#include "prompt.hip"
#include "prompt16.hip"
#include "prompt_hc.hip"
#include "prompt16_experts.hip"
#ifdef SPUD_DFLASH
#include "dflash.hip"
#endif
#ifdef SPUD_REPLAY
#include "gqa16_replay.hip"
#endif
// Rows, sampling and routing are shared by both workers.
#pragma clang fp contract(off)
#include "wave.hpp"
#include "dense_math.hpp"
#ifdef SPUD_MATRIX_TRIAL
#include "kernels/shared/norm/rms.hpp"
#include "kernels/shared/decode/chain.hpp"
#include "attention.hpp"
#include "kernels/shared/decode/attention/merge_tail.hpp"
#include "kernels/shared/decode/iq/bands.hpp"
#include "kernels/shared/decode/iq/verify.hpp"
#include "kernels/shared/decode/iqs/iqs.hpp"
#include "kernels/shared/decode/iqs/narrow.hpp"
#include "kernels/shared/decode/projection_bundle.hpp"
#endif
#include "ops/rows.hip"
#include "ops/mix.hip"
#include "ops/streams.hip"
#include "ops/pages.hip"
#include "ops/kv.hip"
#include "ops/select.hip"
#ifdef SPUD_MATRIX_TRIAL
#include "kernels/shared/decode/greedy.hpp"
#endif
#endif
#endif
