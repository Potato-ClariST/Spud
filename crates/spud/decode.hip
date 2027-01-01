// Single-token RDNA4 kernels. Reuse the existing ggml Q8_1 packer and
// MMVQ dots. Keep the same FP32 intermediates and reduction trees.

// Read an existing weight allocation in coalesced 64 KiB tiles. One small
// output per lane makes every load observable without a second bulk copy.
KERNEL void weight_read_probe(const uint4 *src, U *out) {
    const U i = blockIdx.x * 4096 + threadIdx.x;
    U checksum = 0;
#pragma unroll
    for (U j = 0; j < 4096; j += 256) {
        const uint4 v = src[i + j];
        checksum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[blockIdx.x * 256 + threadIdx.x] = checksum;
}

// One 128-thread workgroup per head. Each thread alone reads and replaces
// its three ring entries. Only Q and K participate in unit normalization.
KERNEL void decode_conv_unit(float *qkv, const float *coeff, float *ring, U pos) {
    const U i = blockIdx.x * 128 + threadIdx.x;
    const float sample = qkv[i];
    float v = 0;
#pragma unroll
    for (U j = 0; j < 4; ++j)
        v += coeff[4*i+3-j] * (j ? ring[((pos+3-j)%3)*8192+i] : sample);
    ring[(pos%3)*8192+i] = sample;
    v *= sig(v);
    if (blockIdx.x < 32) v *= 1.f / sqrtf(total(v*v) + 1.e-6f);
    qkv[i] = v;
}

// The output projection only needs packed values after the DeltaNet gate.
KERNEL void decode_gate_pack(const float *y, const float *z, const float *gain, block_q8_1 *q) {
    y += blockIdx.y*4096;
    z += blockIdx.y*12288;
    const U i = blockIdx.x * 128 + threadIdx.x;
    const float v = y[i];
    const float r = 1.f / sqrtf(total(v*v) / 128.f + 1.e-6f);
    const float result = v * (r * gain[threadIdx.x]) * sig(z[i]);
    pack_wave(result, q, 4096, 0, 0, blockIdx.y, i / 32);
}

#include "kernels/shared/selection/greedy.hpp"
using DecodeKey = spud::selection::Key;

KERNEL void __launch_bounds__(1024) decode_argmax(const uint4 *logits, U groups, U *id) {
    const U best = spud::selection::row_argmax(logits, groups);
    if (!threadIdx.x) id[blockIdx.x] = best;
}

// Greedy verification has several independent vocabulary rows. Use the
// retired HC code buffer for 128 ordered keys per row. Keep the same tie,
// signed-zero and nonfinite handling as the single-token path.
KERNEL void window_argmax_parts(const uint4 *logits, U groups, DecodeKey *parts) {
    using namespace spud::selection;
    const Key best = partition<Order::Bitwise, 256>(
        logits + blockIdx.y * groups, groups, blockIdx.x * 256, gridDim.x * 256);
    if (!threadIdx.x) parts[blockIdx.y * gridDim.x + blockIdx.x] = best;
}

KERNEL void window_argmax_merge(const DecodeKey *parts, U *ids, U count) {
    const U best = spud::selection::merge_argmax<32>(parts + blockIdx.x * count, count);
    if (!threadIdx.x) ids[blockIdx.x] = best;
}

// The shortlist is concatenated in vocabulary order. Preserve the nonfinite
// sentinel and expand each compact winner before the next embedding lookup.
KERNEL void __launch_bounds__(1024) shortlist_argmax(const uint4 *logits, U groups, U *id,
                                                      U cut1, U base1, U cut2, U base2,
                                                      U cut3, U base3) {
    const U best = spud::selection::row_argmax(logits, groups);
    if (!threadIdx.x)
        *id = best == ~0u || best < cut1 ? best :
              best < cut2 ? base1 + (best-cut1) :
              best < cut3 ? base2 + (best-cut2) : base3 + (best-cut3);
}

// The adaptive draft concatenates a dense prefix with a sorted table of
// token IDs from this request. Only the latter needs an indirect load.
__device__ __forceinline__ U draft_token(U row, U prefix, const U *extra) {
    return row < prefix ? row : extra[row - prefix];
}

KERNEL void draft_q6_rows(const void *w, const block_q8_1 *x, float *out,
                          U prefix, const U *extra) {
    const U row = blockIdx.x * 4 + threadIdx.x / 32;
    const U token = draft_token(row, prefix, extra);
    const U lane = threadIdx.x % 32;
    if (token >= 248320) {
        if (!lane) out[row] = NAN;
        return;
    }
    float sum[1] = {};
    row_sums<GGML_TYPE_Q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, 1, 32, 2>(
        w, x, 2048, token * 8, lane, [](int) { return 0u; }, sum);
    const float v = wave_sum(sum[0]);
    if (!lane) out[row] = v;
}

KERNEL void __launch_bounds__(1024) draft_q6_best(const uint4 *logits, U groups, U *id,
                                                   U prefix, const U *extra) {
    const U best = spud::selection::row_argmax(logits, groups);
    if (!threadIdx.x) *id = best == ~0u ? best : draft_token(best, prefix, extra);
}

// Adaptive pairs return [id0, id1, margin0, margin1] in one readback.
// Use the original argmax, including its tie break and nonfinite sentinel.
// Repeated padding of the winning row conservatively gives a zero margin.
KERNEL void __launch_bounds__(1024) draft_q6_margin(const uint4 *logits, U groups, U *id,
                                                    U prefix, const U *extra) {
    __shared__ U winning;
    __shared__ float runners[32];
    const U t = threadIdx.x;
    const U best = spud::selection::row_argmax(logits, groups);
    if (!t) winning = best;
    __syncthreads();
    float second = -INFINITY;
    for (U i = t; i < groups; i += 1024) {
        const uint4 v = logits[i];
        const U bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (U j = 0; j < 4; ++j)
            if (4*i + j != winning) second = fmaxf(second, __uint_as_float(bits[j]));
    }
#pragma unroll
    for (U j = 16; j; j /= 2) second = fmaxf(second, __shfl_xor(second, j, 32));
    if (!(t % 32)) runners[t / 32] = second;
    __syncthreads();
    if (t < 32) {
        second = runners[t];
#pragma unroll
        for (U j = 16; j; j /= 2) second = fmaxf(second, __shfl_xor(second, j, 32));
        if (!t) {
            *id = best == ~0u ? best : draft_token(best, prefix, extra);
            id[2] = best == ~0u ? 0u :
                __float_as_uint(reinterpret_cast<const float *>(logits)[best] - second);
        }
    }
}

// The last workgroup computes the shared gate while the others score
// eight experts each. Keep the CPU-overlap path's FMA and reduction order.
KERNEL void routed_gate(const float *x, const float *w, float *scores, const float *shared, float *gate) {
    x += blockIdx.y*2048;
    scores += blockIdx.y*256;
    gate += blockIdx.y;
    U row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float v = 0;
    if (blockIdx.x == 32) {
        for (U i=threadIdx.x; i<2048; i+=256) v+=x[i]*shared[i];
        v = total(v);
        if (!threadIdx.x) *gate=sig(v);
        return;
    }
#pragma unroll 16
    for (U j = lane; j < 2048; j += 32)
        v = fmaf(x[j], w[row * 2048 + j], v);
    v = wave_sum(v);
    if (!lane) scores[row] = v;
}

// Radiance a0958bd6, libr4d/r4d_moe.hip router_topk_row, Apache-2.0.
// Copyright 2026 Deadcode and the radiance contributors. Use Spud's FP32
// total order (including signed zero) and normalize only the eight winners.
// One wave, one rank per winning lane. Apply promotion *after* ranking.
__device__ inline U top8_id(const U *scores) {
    const U lane = threadIdx.x;
    U keys[8];
    bool bad = false;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U id = lane + i * 32;
        const DecodeKey key = spud::selection::key<spud::selection::Order::Bitwise>(scores[id], id);
        bad |= key == ~0ull;
        keys[i] = U(key >> 32);
    }
    if (__any(bad)) return ~0u;
    // Every finite key is positive. Zero retires just the selected ID,
    // leaving equal scores available in increasing original expert order.
    U mine = 255;
#pragma unroll 1
    for (U r = 0; r < 8; ++r) {
        U best = 0;
#pragma unroll
        for (U i = 0; i < 8; ++i) best = max(best, keys[i]);
        const U high = spud::selection::wave_max(best);
        U low = ~0u;
#pragma unroll
        for (U i = 0; i < 8; ++i) low = min(low, keys[i] == best ? lane + 32 * i : ~0u);
        const U id = ~spud::selection::wave_max(best == high ? ~low : 0u);
        if (lane == r) mine = id;
#pragma unroll
        for (U i = 0; i < 8; ++i) if (lane + 32 * i == id) keys[i] = 0;
    }
    return mine;
}

// Return the original FP32 bits so prompt softmax follows the scalar path.
KERNEL void prompt_top8(const U *scores, U *pairs) {
    scores += blockIdx.x*256;
    pairs += blockIdx.x*16;
    const U id = top8_id(scores), lane = threadIdx.x;
    if (lane < 8) {
        pairs[lane] = id;
        pairs[8 + lane] = id < 256 ? scores[id] : 0;
    }
}

KERNEL void decode_top8(const U *scores, const Byte *slots, U first,
                        U *ids, float *weights, U *status, U track) {
    scores += blockIdx.x*256;
    ids += blockIdx.x*16;
    weights += blockIdx.x*16;
    status += blockIdx.x*(track ? 3 : 1);
    const U id = top8_id(scores), lane = threadIdx.x;
    // Keep indices bounded until the host checks status after prediction.
    if (id == ~0u) {
        if (lane < 8) {
            ids[lane] = lane;
            weights[lane] = 0.f;
        }
        if (!lane) *status = ~0u;
        return;
    }
    const float value = __uint_as_float(scores[id]);
    const float p = expf(value - __shfl(value, 0, 32));
    float sum = 0;
#pragma unroll
    for (U r = 0; r < 8; ++r) sum += __shfl(p, r, 32);
    const U slot = slots ? slots[id] : id;
    const U mapped = U(__ballot(lane < 8 && slot >= first));
    if (lane < 8) {
        ids[lane] = slot;
        weights[lane] = p / sum;
        // The prediction fence already covers this coherent status row.
        if (track) reinterpret_cast<Byte *>(status + 1)[lane] = Byte(id);
    }
    // Optional high byte identifies mapped ranks for grouped-window diagnostics.
    if (!lane) *status = __popc(mapped) | (track == 2 ? mapped << 8 : 0);
}

#include "routed.hip"
