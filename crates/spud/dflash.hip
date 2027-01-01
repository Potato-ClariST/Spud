// RadixArk Qwen4-35B-A3B-Dflash2, checkpoint 162f0a55. The five target
// features, two convolution taps and predecessor selector follow the graph
// described by Basalt 2f0ccd71 (MIT, third_party/Basalt/LICENSE). These HIP
// kernels use the checkpoint's BF16 weights and FP32 arithmetic and buffers.
// The 2,048-row auxiliary ring is independent of Spud's 256K Q8/Q8 target.

using DfWeight = unsigned short;

__device__ __forceinline__ float df_float(DfWeight bits) {
    return __uint_as_float(U(bits) << 16);
}

// Target inputs in checkpoint tap order, one continuous row per token.
KERNEL void dflash_capture(const float *src, float *dst, U tap, U count, U width) {
    const U i = blockIdx.x * 256 + threadIdx.x;
    dst[(i / width * count + tap) * width + i % width] = src[i];
}

// Each wave owns one weight row and reuses each 64-bit read for up to
// eight input rows. All DFlash2 reductions are multiples of 128 columns.
template<U N, bool fixed = false>
__device__ __forceinline__ void df_project(const DfWeight *w, const float *x, float *y,
                                          U rows, U cols, U count) {
    const U lane = threadIdx.x % 32;
    if (rows < 4 || rows % 4 || !count || (fixed && count < N)) return;
    const U tile = fixed ? 0 : blockIdx.x / (rows / 4);
    const U row = (fixed ? blockIdx.x : blockIdx.x % (rows / 4)) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const U first = tile * 8;
    const auto *weights = reinterpret_cast<const uint2 *>(w + size_t(row) * cols);
    float sums[N] = {};
    for (U j = lane; j < cols / 4; j += 32) {
        const uint2 b = weights[j];
        const float a0 = __uint_as_float(b.x << 16);
        const float a1 = __uint_as_float(b.x & 0xffff0000u);
        const float a2 = __uint_as_float(b.y << 16);
        const float a3 = __uint_as_float(b.y & 0xffff0000u);
#pragma unroll
        for (U k = 0; k < N; ++k) {
            const U t = fixed ? k : min(first + k, count - 1);
            const float4 v = reinterpret_cast<const float4 *>(x + size_t(t) * cols)[j];
            float s = fmaf(a0, v.x, sums[k]);
            s = fmaf(a1, v.y, s);
            s = fmaf(a2, v.z, s);
            sums[k] = fmaf(a3, v.w, s);
        }
    }
#pragma unroll
    for (U k = 0; k < N; ++k) {
        const float result = wave_sum(sums[k]);
        if (lane == 0 && first + k < count) y[size_t(first + k) * rows + row] = result;
    }
}

KERNEL void dflash_mv(const DfWeight *__restrict__ w, const float *__restrict__ x,
                      float *__restrict__ y, U rows, U cols, U n) {
    if (n == 1) df_project<1>(w, x, y, rows, cols, n);
    else if (n <= 3) df_project<3>(w, x, y, rows, cols, n);
    else df_project<8>(w, x, y, rows, cols, n);
}

// Small, single-tile projections. Grid Y packs independent projections of
// the same input (K/V or gate/up), with no concatenation or weight copy.
KERNEL void dflash_tile(const DfWeight *w, const float *x, float *y, U rows, U cols, U n,
                        const DfWeight *other, float *dst) {
    if (blockIdx.y) { w = other; y = dst; }
    if (n == 8) df_project<8, true>(w, x, y, rows, cols, n);
    else if (n == 4) df_project<4, true>(w, x, y, rows, cols, n);
    else if (n == 3) df_project<3, true>(w, x, y, rows, cols, n);
    else if (n == 2) df_project<2, true>(w, x, y, rows, cols, n);
    else if (n == 1) df_project<1, true>(w, x, y, rows, cols, n);
    else df_project<8>(w, x, y, rows, cols, n);
}

KERNEL void dflash_rms(const float *x, const DfWeight *w, float *y) {
    const U offset = blockIdx.x * 2048;
    float a[8], sq = 0.f;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        a[i] = x[offset + 256 * i + threadIdx.x];
        sq = fmaf(a[i], a[i], sq);
    }
    const float inv = rsqrtf(total(sq) / 2048.f + 1.e-6f);
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U d = 256 * i + threadIdx.x;
        y[offset + d] = (a[i] * inv) * df_float(w[d]);
    }
}

// The same [n,2,2,128] projection drives the pre and post convolutions.
// The anchor starts a new causal block, so there is no t=-1 tap.
KERNEL void dflash_conv(const float *x, const DfWeight *base, const float *dynamic,
                        float *y, U post) {
    const U i = blockIdx.x * 256 + threadIdx.x, t = i / 2048, c = i % 2048;
    const bool add = post == 2;
    post = min(post, 1u);
    const U b = post * 4096 + c, d = t * 512 + post * 256 + c / 16;
    float v = (df_float(base[b]) + dynamic[d]) * x[i];
    if (t) v = fmaf(df_float(base[b + 2048]) + dynamic[d + 128], x[i - 2048], v);
    y[i] = add ? y[i] + v : v;
}

KERNEL void dflash_add(float *residual, const float *x) {
    const U i = blockIdx.x * 256 + threadIdx.x;
    residual[i] += x[i];
}

KERNEL void dflash_swiglu(float *gate, const float *up) {
    const U i = blockIdx.x * 256 + threadIdx.x;
    const float g = gate[i];
    gate[i] = (g * sig(g)) * up[i];
}

// Full 128-dimensional NeoX rotation after an independent RMS per head.
KERNEL void dflash_rope(float *x, const DfWeight *w, U heads, U pos) {
    __shared__ float normed[128];
    const U d = threadIdx.x;
    const U i = blockIdx.x * 128 + d;
    const float v = x[i];
    const float inv = rsqrtf(total(v * v) / 128.f + 1.e-6f);
    normed[d] = (v * inv) * df_float(w[d]);
    __syncthreads();
    const float freq = float(pow(10000000., -double(d % 64) / 64.));
    float sn, cs;
    sincosf(float(pos + blockIdx.x / heads) * freq, &sn, &cs);
    x[i] = normed[d] * cs + (d < 64 ? -sn : sn) * normed[d ^ 64];
}

// The context ring stores only committed K/V pairs, already rotated using
// their absolute positions. Speculative keys and values are separate.
KERNEL void dflash_commit(const float *k, const float *v, float *ring, U pos) {
    const U src = blockIdx.x * 256 + threadIdx.x;
    const U dst = ((pos + blockIdx.x) % 2048) * 512 + threadIdx.x;
    ring[dst] = k[src];
    ring[dst + 256] = v[src];
}

__device__ __forceinline__ float df_wave_max(float x) {
#pragma unroll
    for (U m = 16; m; m >>= 1) x = fmaxf(x, __shfl_xor(x, m, 32));
    return x;
}

// One workgroup per (token, query head); each of eight waves computes
// every eighth key's score and later accumulates the corresponding values.
KERNEL void dflash_attn(const float *q, const float *k, const float *v, const float *ring,
                        float *out, U pos) {
    __shared__ float scores[2048];
    __shared__ float peaks[8];
    __shared__ float4 sums[8][32];
    const U t = threadIdx.x, wave = t / 32, lane = t % 32;
    const U end = pos + blockIdx.x / 16 + 1, size = min(end, 2048u);
    const U d = blockIdx.x % 16 / 8 * 128 + 4 * lane;
    const U elem = blockIdx.x * 32 + lane;
    const float4 query = reinterpret_cast<const float4 *>(q)[elem];
    float peak = -INFINITY;
    for (U j = wave; j < size; j += 8) {
        const U p = end - size + j;
        const float *key = p < pos ? ring + (p % 2048) * 512 : k + (p - pos) * 256;
        const float4 key4 = *reinterpret_cast<const float4 *>(key + d);
        float dot = query.x * key4.x + query.y * key4.y + query.z * key4.z + query.w * key4.w;
        dot = wave_sum(dot) * rsqrtf(128.f);
        if (!lane) scores[j] = dot;
        peak = fmaxf(peak, dot);
    }
    if (!lane) peaks[wave] = peak;
    __syncthreads();
    peak = df_wave_max(lane < 8 ? peaks[lane] : -INFINITY);
    float den = 0.f;
    for (U j = t; j < size; j += 256) {
        const float p = expf(scores[j] - peak);
        scores[j] = p;
        den += p;
    }
    const float inv = 1.f / total(den);
    float4 acc = {};
    for (U j = wave; j < size; j += 8) {
        const U p = end - size + j;
        const float *val = p < pos ? ring + (p % 2048) * 512 + 256 : v + (p - pos) * 256;
        const float4 val4 = *reinterpret_cast<const float4 *>(val + d);
        const float a = scores[j];
        acc.x = fmaf(a, val4.x, acc.x);
        acc.y = fmaf(a, val4.y, acc.y);
        acc.z = fmaf(a, val4.z, acc.z);
        acc.w = fmaf(a, val4.w, acc.w);
    }
    sums[wave][lane] = acc;
    __syncthreads();
    if (!wave) {
#pragma unroll
        for (U i = 1; i < 8; ++i) {
            const float4 add = sums[i][lane];
            acc.x += add.x;
            acc.y += add.y;
            acc.z += add.z;
            acc.w += add.w;
        }
        reinterpret_cast<float4 *>(out)[elem] =
            make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
    }
}

// Long contexts need more than one workgroup per query head. Partition
// only independent dots/components. Keep the original FP32 sums in order.
KERNEL void dflash_scores(const float *q, const float *k, const float *ring, float *scores, U pos) {
    const U head = blockIdx.y, lane = threadIdx.x % 32;
    const U end = pos + head / 16 + 1, size = min(end, 2048u);
    const U d = head % 16 / 8 * 128 + 4 * lane;
    const float4 query = reinterpret_cast<const float4 *>(q)[head * 32 + lane];
    for (U j = blockIdx.x * 8 + threadIdx.x / 32; j < size; j += 128) {
        const U p = end - size + j;
        const float *key = p < pos ? ring + (p % 2048) * 512 : k + (p - pos) * 256;
        const float4 key4 = *reinterpret_cast<const float4 *>(key + d);
        float dot = query.x * key4.x + query.y * key4.y + query.z * key4.z + query.w * key4.w;
        dot = wave_sum(dot) * rsqrtf(128.f);
        if (!lane) scores[head * 2048 + j] = dot;
    }
}

KERNEL void dflash_softmax(float *scores, float *scale, U pos) {
    __shared__ float peaks[8];
    const U t = threadIdx.x, lane = t % 32, size = min(pos + blockIdx.x / 16 + 1, 2048u);
    scores += blockIdx.x * 2048;
    float peak = -INFINITY, vals[8];
#pragma unroll
    for (U j = 0; j < 8; ++j) {
        vals[j] = t + j * 256 < size ? scores[t + j * 256] : -INFINITY;
        peak = fmaxf(peak, vals[j]);
    }
    peak = df_wave_max(peak);
    if (!lane) peaks[t / 32] = peak;
    __syncthreads();
    peak = df_wave_max(lane < 8 ? peaks[lane] : -INFINITY);
    float den = 0.f;
#pragma unroll
    for (U j = 0; j < 8; ++j) {
        const float p = expf(vals[j] - peak);
        scores[t + j * 256] = p;
        den += p;
    }
    const float inv = 1.f / total(den);
    if (!t) scale[blockIdx.x] = inv;
}

KERNEL void dflash_values(const float *scores, const float *scale, const float *v,
                          const float *ring, float *out, U pos) {
    __shared__ float sums[8][32];
    const U head = blockIdx.y, lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const U col = blockIdx.x * 32 + lane, d = head % 16 / 8 * 128 + col;
    const U end = pos + head / 16 + 1, size = min(end, 2048u);
    scores += head * 2048;
    float acc = 0.f;
#pragma unroll 8
    for (U j = wave; j < size; j += 8) {
        const U p = end - size + j;
        const float *val = p < pos ? ring + (p % 2048) * 512 + 256 : v + (p - pos) * 256;
        acc = fmaf(scores[j], val[d], acc);
    }
    sums[wave][lane] = acc;
    __syncthreads();
    if (!wave) {
#pragma unroll
        for (U i = 1; i < 8; ++i) acc += sums[i][lane];
        out[head * 128 + col] = acc * scale[head];
    }
}

#include "dflash_select.hpp"

// Split each unmasked row into 128 equal ranges (up to 1,940 IDs). Every
// nonfinite logit is promoted to +inf so it survives both top-16 merges.
template<U K>
__device__ __forceinline__ void df_top(const float *logits, DfCandidate *partial, U vocab) {
    if (!vocab || vocab > 262144 || blockDim.x != 256) return;
    __shared__ DfCandidate tile[8][K];
    const U t = threadIdx.x, wave = t / 32, lane = t % 32;
    const U width = (vocab+127) / 128;
    const U base = blockIdx.x % 128 * width;
    logits += size_t(blockIdx.x / 128) * vocab;
    float values[8];
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U offset = t + i * 256;
        float score = -INFINITY;
        if (offset < width && base+offset < vocab) {
            const float x = logits[base + offset];
            score = isfinite(x) ? x : INFINITY;
        }
        values[i] = score;
    }
    for (U rank = 0; rank < K; ++rank) {
        DfCandidate best{~0u, -INFINITY};
#pragma unroll
        for (U i = 0; i < 8; ++i) {
            const DfCandidate next{base + t + i * 256, values[i]};
            if (df_better(next, best)) best = next;
        }
        best = df_wave_best(best);
        if (!lane) tile[wave][rank] = best;
#pragma unroll
        for (U i = 0; i < 8; ++i)
            if (base + t + i * 256 == best.id) values[i] = -INFINITY;
    }
    __syncthreads();
    if (wave) return;

    U cursor = 0;
    for (U rank = 0; rank < K; ++rank) {
        const DfCandidate next = lane < 8 ? tile[lane][cursor] : DfCandidate{~0u, -INFINITY};
        const DfCandidate best = df_wave_best(next);
        if (!lane) partial[blockIdx.x * K + rank] = best;
        cursor += next.id == best.id;
    }
}

KERNEL void dflash_top16(const float *logits, DfCandidate *partial, U vocab) {
    df_top<16>(logits, partial, vocab);
}
KERNEL void dflash_top32(const float *logits, DfCandidate *partial, U vocab) {
    df_top<32>(logits, partial, vocab);
}
struct DfTable {
    const DfWeight *w;
    __device__ __forceinline__ float operator()(U row, U col) const { return df_float(w[row * 256 + col]); }
};
KERNEL void dflash_select(const DfCandidate *partial, const float *h, const DfWeight *pred,
                          const DfWeight *succ, U *ids, U anchor, U n, U vocab) {
    df_select(partial, h, DfTable{pred}, DfTable{succ}, ids, anchor, n, vocab);
}

KERNEL void dflash_select32(const DfCandidate *partial, const float *h, const DfWeight *pred,
                            const DfWeight *succ, U *ids, U anchor, U n, U vocab) {
    df_select<32>(partial, h, DfTable{pred}, DfTable{succ}, ids, anchor, n, vocab);
}
