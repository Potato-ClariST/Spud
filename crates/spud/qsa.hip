// Adapted from Radiance a0958bd6, libr4d/r4d_qsa_score_bf16.hip,
// r4d_attn_decode_h256_gqa6.hip and GQA8 BS4. The selection is in ops/pages.hip.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Spud keeps FP32 scores, reads the v1
// per-32 Q8_KV scales and fuses the sigmoid into the split reduction.

// Radiance's register tile for one contiguous sequence. Keep the original
// FP32 strided lane assignment, reduction tree and nonfinite propagation.
// wave_sum applies the same XOR butterfly through DPP instead of the LDS
// crossbar. Four queries share each key, four keys share each query. The selector
// applies the causal bound independently for each output row.
template<int Q>
__device__ inline void score_rows(const float *blocks, const float *query, float *scores, U count, U rows) {
    const U lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const U first = blockIdx.x * 32 + wave, row = blockIdx.y * Q;
    if (first >= count) return;
    float q[Q][4][4], k[4][4];
#pragma unroll
    for (U i = 0; i < 4; ++i) {
#pragma unroll
        for (U j = 0; j < 4; ++j) {
            U d = lane + 32 * j;
            k[i][j] = blocks[min(first + 8 * i, count - 1) * 128 + d];
            if (i < Q) {
#pragma unroll
                for (U h = 0; h < 4; ++h)
                    q[i][h][j] = query[min(row + i, rows - 1) * 512 + h * 128 + d];
            }
        }
    }
#pragma unroll
    for (U i = 0; i < 4; ++i) {
        U b = first + 8 * i;
#pragma unroll
        for (U r = 0; r < Q; ++r) {
            float dot[4] = {};
#pragma unroll
            for (U h = 0; h < 4; ++h)
#pragma unroll
                for (U j = 0; j < 4; ++j)
                    dot[h] += k[i][j] * q[r][h][j];
#pragma unroll
            for (U h = 0; h < 4; ++h)
                dot[h] = wave_sum(dot[h]);
            float sum = 0;
#pragma unroll
            for (U h = 0; h < 4; ++h)
                sum += isfinite(dot[h]) ? fmaxf(dot[h], 0.f) : NAN;
            if (!lane && b < count && row + r < rows) scores[(row + r) * count + b] = sum;
        }
    }
}

KERNEL void index_scores_tile(const float *blocks, const float *query, float *scores, U count, U rows) {
    score_rows<4>(blocks, query, scores, count, rows);
}

KERNEL void index_scores_single(const float *blocks, const float *query, float *scores, U count, U rows) {
    score_rows<1>(blocks, query, scores, count, rows);
}

// --wmma-scores: prompt tiles score with FP16 operands and FP32 accumulation,
// like the GQA8 attention product. Rounding differs from the FP32 kernels,
// so selected pages can change. A wave keeps the Q fragments of 16 rows and
// four heads in registers and steps through 16 key blocks at a time.
namespace qsa_wmma {
using H = _Float16 __attribute__((ext_vector_type(8)));
using F = float __attribute__((ext_vector_type(8)));
constexpr U SPAN = 1024;
__device__ inline H load8(const float *p) {
    const float4 a = *reinterpret_cast<const float4 *>(p), b = *reinterpret_cast<const float4 *>(p + 4);
    return __builtin_convertvector((F{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}), H);
}
}

KERNEL void index_scores_wmma(const float *blocks, const float *query, float *scores, U count, U rows) {
    using namespace qsa_wmma;
    const U lane = threadIdx.x % 32, c = lane % 16, hi = lane / 16;
    const U row = blockIdx.y * 64 + threadIdx.x / 32 * 16;
    if (row >= rows) return;
    // A holds row c and dimensions 8*hi..8*hi+7 of each 16-wide step.
    H q[4][8];
    const float *src = query + size_t(min(row + c, rows - 1)) * 512 + 8 * hi;
#pragma unroll
    for (U h = 0; h < 4; ++h)
#pragma unroll
        for (U j = 0; j < 8; ++j)
            q[h][j] = load8(src + h * 128 + j * 16);
    const U end = min(count, (blockIdx.x + 1) * SPAN);
    for (U first = blockIdx.x * SPAN; first < end; first += 16) {
        // B holds key block c. D returns rows 8*hi..8*hi+7 against block c.
        const float *key = blocks + size_t(min(first + c, count - 1)) * 128 + 8 * hi;
        F dot[4] = {};
#pragma unroll
        for (U j = 0; j < 8; ++j) {
            const H k = load8(key + j * 16);
#pragma unroll
            for (U h = 0; h < 4; ++h)
                dot[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q[h][j], k, dot[h]);
        }
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            float sum = 0;
#pragma unroll
            for (U h = 0; h < 4; ++h)
                sum += isfinite(dot[h][e]) ? fmaxf(dot[h][e], 0.f) : NAN;
            const U r = row + 8 * hi + e;
            if (first + c < end && r < rows) scores[size_t(r) * count + first + c] = sum;
        }
    }
}

#include "qwen4_attention.hpp"
#include "basin.hip"
KERNEL void selected_attention(const float *q, const Byte *cache, const U *positions, U tokens, U fp32,
                               float *y) {
    U row = blockIdx.y;
    positions += size_t(row) * qwen4::position_stride;
    q += size_t(row) * qwen4::query_row;
    y += size_t(row) * qwen4::output_row;
    U count = qwen4::selected + (tokens + row) % qwen4::page_size;
    if (fp32)
        attention_head<true>(q, cache, positions, count, 1, y);
    else
        attention_head<false>(q, cache, positions, count, 1, y);
    if (positions[qwen4::error_word]) y[blockIdx.x * 256 + threadIdx.x] = NAN;
}

#include "gqa.hip"
#include "kernels/shared/attention/merge.hpp"
#include "prompt16.hpp"

namespace radiance {
// Qwen4 selects complete four-token blocks and appends the causal tail.
// Dense rows consume no position records. The final word reports errors.
struct QsaRows {
    static constexpr U stride = qwen4::position_stride, error = stride - 1;
    static __device__ __forceinline__ U count(U tokens) { return qwen4::selected + tokens % qwen4::page_size; }
};
using Qwen4Gqa = GatedGqa8H256<qwen4::kv_heads>;
// Rust launch and storage contracts in resident/gqa.rs and plan.rs.
static_assert(Qwen4Gqa::heads == qwen4::heads && Qwen4Gqa::width == qwen4::width);
static_assert(Qwen4Gqa::query_row == qwen4::query_row && Qwen4Gqa::partial_stride == qwen4::partial);
static_assert(Qwen4Gqa::heads * Qwen4Gqa::width == qwen4::output_row);
static_assert(QsaRows::error == qwen4::error_word);
static_assert(KvRow<Qwen4Gqa, false, false>::stride == 1088);
static_assert(KvRow<Qwen4Gqa, true, false>::stride == 832);
static_assert(KvRow<Qwen4Gqa, false, true>::stride == 576);

// One wave per split. Match Radiance's launch bound to the real workgroup
// so the compiler need not budget registers for a 1024-thread block.
KERNEL void __launch_bounds__(32) gqa8(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention<Qwen4Gqa, QsaRows, false>(q, cache, positions, tokens, dense, partials);
}
KERNEL void __launch_bounds__(32) gqa8_packed(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention_fast<Qwen4Gqa, QsaRows, false>(q, cache, positions, tokens, dense, partials);
}
KERNEL void __launch_bounds__(32) gqa8_v4(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention<Qwen4Gqa, QsaRows, false, true>(q, cache, positions, tokens, dense, partials);
}
KERNEL void __launch_bounds__(32) gqa8_v4_packed(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention<Qwen4Gqa, QsaRows, true, true>(q, cache, positions, tokens, dense, partials);
}
KERNEL void __launch_bounds__(32) gqa8_nvfp4(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention<Qwen4Gqa, QsaRows, false, false, true>(q, cache, positions, tokens, dense, partials);
}
KERNEL void __launch_bounds__(32) gqa8_nvfp4_packed(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention<Qwen4Gqa, QsaRows, true, false, true>(q, cache, positions, tokens, dense, partials);
}

// Faster from about eight rows. Decode keeps gqa8_packed.
KERNEL void __launch_bounds__(32) gqa8_tile(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention_tile<Qwen4Gqa, QsaRows>(q, cache, positions, tokens, dense, partials);
}

KERNEL void __launch_bounds__(32) gqa8_tile_half(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention_tile<Qwen4Gqa, QsaRows, true>(q, cache, positions, tokens, dense, partials);
}

KERNEL void __launch_bounds__(32) gqa8_tile_fast(const float *q, const Byte *cache, const U *positions, U tokens, U dense, float *partials) {
    attention_fast<Qwen4Gqa, QsaRows, true>(q, cache, positions, tokens, dense, partials);
}

// Match merge_splits with a single split, including its handling of
// invalid scores and zero mass. The projection consumes 16-column tiles.
KERNEL void gqa8_merge_pack(const float *partials, const float *query, _Float16 *out, U rows) {
    using G = Qwen4Gqa;
    p16::store<16>(out, qwen4::output_row, rows, [&](U row, U col) {
        const U h = row * G::heads + col / G::width;
        const float *p = partials + h * G::partial_stride;
        const float peak = fmaxf(LOWEST, p[G::width]);
        const auto term = split_merge::term(p[G::width], p[G::width + 1], peak);
        const float mass = term.mass();
        const F value = p16::load8(p + col % G::width);
        const F gate = p16::load8(query + h * G::query_stride + G::width + col % G::width);
        F result;
#pragma unroll
        for (U i = 0; i < 8; ++i) {
            const float y = mass > 0.f ? term.value(value[i]) / mass : NAN;
            result[i] = y * sig(gate[i]);
        }
        return result;
    });
}

} // namespace radiance
