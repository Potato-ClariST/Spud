// Prompt hyper-connections. One wave owns the four gate rows for each
// channel of a 16-channel by 16-token tile. Consume the gates here instead
// of writing 8192 transient floats per token for read_streams to read back.
#include "prompt16.hpp"

namespace prompt_hc {
using p16::F8;
using I2 = int __attribute__((ext_vector_type(2)));
using I8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void mix(const float *x, const float *gain, const float *scales,
                                    const F8 (&gates)[4], float *out, U first, U col, U n) {
    // Match read_streams with explicit stream scales, in stream order.
#pragma unroll
    for (U e = 0; e < 8; ++e) {
        const U p = first + e;
        if (p >= n) continue;
        float v = 0.f;
#pragma unroll
        for (U s = 0; s < 4; ++s) {
            const U i = s * 2048 + col;
            v = fmaf(x[p * 8192 + i] * (scales[p * 4 + s] * gain[i]), sig(gates[s][e]), v);
        }
        out[p * 2048 + col] = .25f * v;
    }
}
} // namespace prompt_hc

// Same 16 ordered FP16 products as p16_q6. Each group decodes a single
// 256-column superblock from each of 16 rows in four different streams.
KERNEL __launch_bounds__(256) void prompt_hc_q6(const Byte *data, const _Float16 *q,
        const float *x, const float *gain, const float *scales, float *out, U n) {
    using namespace p16;
    __shared__ __align__(16) H tile[16][64][16];
    const U tid = threadIdx.x, c = tid % 16, hi = tid % 32 / 16;
    const U first = blockIdx.y * 128 + tid / 32 * 16;
    const U row = blockIdx.x * 16 + tid / 4 % 16 + tid / 64 * 2048;
    Decoder<Q6_K, 64, 256, 256> decoder;
    decoder.unit[0].fetch(data + row * block_bytes(Q6_K), tid % 4, 0);
    decoder.decode(0, tid, tile);
    __syncthreads();
    if (first >= n) return;
    F8 gates[4] = {};
#pragma unroll 2
    for (U k = 0; k < 16; ++k) {
        const auto *src = q + (size_t(k) * n + min(first + c, n - 1)) * 16 + hi * 8;
        const H8 a = *reinterpret_cast<const H8 *>(src);
#pragma unroll
        for (U s = 0; s < 4; ++s) {
            const H8 b = *reinterpret_cast<const H8 *>(&tile[k][s * 16 + c][8 * hi]);
            gates[s] = mma(a, b, gates[s]);
        }
    }
#pragma unroll
    for (U s = 0; s < 4; ++s)
#pragma unroll
        for (U e = 0; e < 8; ++e) gates[s][e] = settle(gates[s][e] * OUT);
    prompt_hc::mix(x, gain, scales, gates, out, first + hi * 8, blockIdx.x * 16 + c, n);
}

// Match ggml-cuda/mmq-vec-dot.cuh at llama.cpp 65c9b158 (MIT). Each
// integer dot spans 32 codes. Scale it by weight then activation before
// accumulating the next dot. hc_code_prompt supplies the D4 layout.
KERNEL __launch_bounds__(256) void prompt_hc_q8(const block_q8_0 *data, const block_q8_1_mmq *q,
        const float *x, const float *gain, const float *scales, float *out, U n) {
    using namespace prompt_hc;
    __shared__ I2 w[8][64][4];
    __shared__ float d[8][64];
    const U tid = threadIdx.x, c = tid % 16, hi = tid % 32 / 16;
    const U first = blockIdx.y * 128 + tid / 32 * 16;
#pragma unroll
    for (U j = 0; j < 2; ++j) {
        const U r = tid / 8 + j * 32, k = tid % 8;
        const auto &row = data[(blockIdx.x * 16 + r % 16 + r / 16 * 2048) * 8 + k];
        d[k][r] = __half2float(row.d);
#pragma unroll
        for (U i = 0; i < 4; ++i) __builtin_memcpy(&w[k][r][i], row.qs + 8 * i, 8);
    }
    __syncthreads();
    if (first >= n) return;
    F8 gates[4] = {};
#pragma unroll 2
    for (U k = 0; k < 8; ++k) {
        const auto &act = q[(k / 4) * (n + 64) + min(first + c, n - 1)];
        I2 a[2];
#pragma unroll
        for (U i = 0; i < 2; ++i) __builtin_memcpy(&a[i], act.qs + 32 * (k % 4) + 16 * i + 8 * hi, 8);
        F8 scale;
#pragma unroll
        for (U e = 0; e < 8; ++e) scale[e] = __shfl(act.d4[k % 4], 8 * hi + e, 32);
#pragma unroll
        for (U s = 0; s < 4; ++s) {
            const U row = 16 * s + c;
            I8 dot = {};
#pragma unroll
            for (U i = 0; i < 2; ++i)
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[i], true, w[k][row][2 * i + hi], dot, true);
            gates[s] += __builtin_convertvector(dot, F8) * d[k][row] * scale;
        }
    }
    mix(x, gain, scales, gates, out, first + hi * 8, blockIdx.x * 16 + c, n);
}
