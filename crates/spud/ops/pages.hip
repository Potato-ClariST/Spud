// The pages an attention row reads: its `top` best scores, in position order. A
// tie goes to the lower page. A page has one token, or four with a uint4 record
// for each. The tokens after the last full page follow the pages. Row r sees one
// token more than row r - 1.
//
// Adapted from Radiance a0958bd6, libr4d/r4d_qsa_select_bf16.hip.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
namespace pages {
// With the rules of ggml both zeros tie, and -INFINITY ranks last.
__device__ __forceinline__ U key(float v, U ggml) {
    if (ggml && v == 0.f) v = 0.f;
    const U bits = __float_as_uint(v);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}
__device__ __forceinline__ bool bad(float v, U ggml) { return isnan(v) || v == INFINITY || (!ggml && isinf(v)); }
__device__ __forceinline__ U complete(U tokens, U page) { return page == 4 ? tokens / 4 : tokens; }
__device__ __forceinline__ U tail(U tokens, U page) { return page == 4 ? tokens % 4 : 0; }
__device__ __forceinline__ void put(U *dst, U rank, U id, U page) {
    if (page == 4) {
        const U lo = id * 4;
        reinterpret_cast<uint4 *>(dst)[rank] = make_uint4(lo, lo + 1, lo + 2, lo + 3);
    } else dst[rank] = id;
}
// One word per row, or a single flag for all rows if the stride is zero.
__device__ __forceinline__ void report(U *error, U stride, U row, bool failed) {
    if (stride) error[size_t(row) * stride] = failed;
    else if (failed) atomicOr(error, 1u);
}
}

// One workgroup per row.
KERNEL void select_pages(const float *scores, U *dst, U *error, U tokens, U stride, U page, U top,
                         U dst_stride, U error_stride, U ggml) {
    using namespace pages;
    const U t = threadIdx.x, lane = t % 32, wave = t / 32, row = blockIdx.x;
    tokens += row;
    scores += size_t(stride) * row;
    dst += size_t(dst_stride) * row;
    const U count = complete(tokens, page);
    __shared__ U hist[256], suffix[256], totals[8], threshold, left, invalid;
    if (!t) invalid = threshold = left = 0;
    U fixed = 0, want = top;
    // Four radix digits. A parallel suffix scan finds the last bin that holds
    // the wanted rank.
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const U mask = shift == 24 ? 0u : ~0u << (shift + 8);
        const auto add = [&](float v) {
            if (shift == 24 && bad(v, ggml)) atomicExch(&invalid, 1u);
            const U k = key(v, ggml);
            if ((k & mask) == fixed) atomicAdd(&hist[(k >> shift) & 255], 1u);
        };
        if (count >= 4096) {
            for (U i = t; i < count / 4; i += 256) {
                float4 v;
                __builtin_memcpy(&v, scores + i * 4, 16);
                add(v.x); add(v.y); add(v.z); add(v.w);
            }
            if (t < count % 4) add(scores[(count & ~3u) + t]);
        } else {
            for (U i = t; i < count; i += 256) add(scores[i]);
        }
        __syncthreads();
        if (shift == 24 && (invalid || count <= top)) {
            const bool failed = invalid;
            const U full = count * page, end = top * page;
            for (U i = t; i < end; i += 256) dst[i] = failed ? 0 : i < full ? i : ~0u;
            if (t < tail(tokens, page)) dst[end + t] = failed ? 0 : full + t;
            if (!t) report(error, error_stride, row, failed);
            return;
        }
        U x = hist[t];
        for (int d = 1; d < 32; d *= 2) {
            const U next = __shfl_down(x, d, 32);
            if (lane + d < 32) x += next;
        }
        if (!lane) totals[wave] = x;
        __syncthreads();
        for (U w = wave + 1; w < 8; ++w) x += totals[w];
        suffix[t] = x;
        __syncthreads();
        const U after = t < 255 ? suffix[t + 1] : 0;
        if (x >= want && after < want) {
            threshold = fixed | (t << shift);
            left = want - after;
        }
        __syncthreads();
        fixed = threshold;
        want = left;
    }
    // `want` is now the number of pages needed from the threshold itself. Count
    // the higher and the equal ones together. Each packed half is at most 256.
    const U below = (1u << lane) - 1;
    U written = 0;
    for (U base = 0; base < count && written < top; base += 256) {
        const U i = base + t, k = i < count ? key(scores[i], ggml) : 0;
        const bool over = i < count && k > fixed, equal = i < count && k == fixed;
        const U a = U(__ballot(over)), b = U(__ballot(equal));
        if (!lane) totals[wave] = __popc(a) | __popc(b) << 16;
        __syncthreads();
        U before = 0, all = 0;
#pragma unroll
        for (U w = 0; w < 8; ++w) {
            if (w < wave) before += totals[w];
            all += totals[w];
        }
        const U ties = (before >> 16) + __popc(b & below);
        if (over || (equal && ties < want))
            put(dst, written + (before & 65535) + __popc(a & below) + min(ties, want), i, page);
        const U take = min(want, all >> 16);
        written += (all & 65535) + take;
        want -= take;
        __syncthreads();
    }
    if (t < tail(tokens, page)) dst[top * page + t] = count * page + t;
    if (!t) report(error, error_stride, row, written != top);
}

// One row cannot fill the card with one workgroup. Distribute the same four
// radix digits across up to 256 consecutive ranges. The kernels run on one
// stream. The per-range counts are reused for offsets. blockIdx.y is the row,
// which owns its 4 KiB state.
struct Radix {
    U hist[256], above[256], equal[256];
    U prefix, want, invalid;
};
static_assert(sizeof(Radix) <= 4096);

__device__ inline Radix *radix_row(Radix *s) {
    return reinterpret_cast<Radix *>(reinterpret_cast<char *>(s) + size_t(blockIdx.y) * 4096);
}

// Each wave counts its members. The return values are the exclusive
// rank in the entire block and the total selected by this block.
__device__ inline uint2 ranks(bool take, U *counts) {
    U lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    U mask = U(__ballot(take));
    if (!lane) counts[wave] = __popc(mask);
    __syncthreads();
    U rank = __popc(mask & ((1u << lane) - 1)), total = 0;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        if (i < wave) rank += counts[i];
        total += counts[i];
    }
    __syncthreads();
    return make_uint2(rank, total);
}

KERNEL void radix_init(Radix *s, U top) {
    s = radix_row(s);
    s->hist[threadIdx.x] = 0;
    if (!threadIdx.x) {
        s->prefix = s->invalid = 0;
        s->want = top;
    }
}

KERNEL void radix_count(const float *scores, U tokens, U stride, Radix *s, U shift, U page, U ggml) {
    U t = threadIdx.x, i = blockIdx.x * 256 + t, count = pages::complete(tokens + blockIdx.y, page);
    scores += size_t(blockIdx.y) * stride;
    s = radix_row(s);
    __shared__ U hist[256];
    hist[t] = 0;
    __syncthreads();
    if (i < count) {
        float v = scores[i];
        if (shift == 24 && pages::bad(v, ggml)) atomicExch(&s->invalid, 1u);
        U key = pages::key(v, ggml), mask = shift == 24 ? 0u : ~0u << (shift + 8);
        if ((key & mask) == s->prefix) atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
    __syncthreads();
    if (hist[t]) atomicAdd(&s->hist[t], hist[t]);
}

KERNEL void radix_digit(Radix *s, U shift) {
    s = radix_row(s);
    __shared__ U totals[8];
    U bin = 255 - threadIdx.x, n = s->hist[bin], want = s->want;
    s->hist[bin] = 0;
    U above = prefix256(n, totals);
    if (above < want && above + n >= want) {
        s->prefix |= bin << shift;
        s->want = want - above;
    }
}

KERNEL void radix_ranges(const float *scores, U tokens, U stride, Radix *s, U page, U ggml) {
    U b = blockIdx.x, i = b * 256 + threadIdx.x, count = pages::complete(tokens + blockIdx.y, page);
    scores += size_t(blockIdx.y) * stride;
    s = radix_row(s);
    U key = i < count ? pages::key(scores[i], ggml) : 0;
    __shared__ U totals[8];
    uint2 above = ranks(i < count && key > s->prefix, totals);
    uint2 equal = ranks(i < count && key == s->prefix, totals);
    if (!threadIdx.x) {
        s->above[b] = above.y;
        s->equal[b] = equal.y;
    }
}

KERNEL void radix_offsets(Radix *s, U *dst, U *error, U tokens, U page, U top, U dst_stride, U error_stride) {
    s = radix_row(s);
    dst += size_t(blockIdx.y) * dst_stride;
    tokens += blockIdx.y;
    __shared__ U totals[8];
    U t = threadIdx.x, count = pages::complete(tokens, page);
    bool live = t * 256 < count;
    U a = live ? s->above[t] : 0, e = live ? s->equal[t] : 0;
    U before = prefix256(a, totals), ties = prefix256(e, totals);
    s->above[t] = before + min(ties, s->want);
    s->equal[t] = s->want - min(ties, s->want);
    if (t < pages::tail(tokens, page)) dst[top * page + t] = count * page + t;
    if (t == 255) {
        const bool failed = s->invalid || before + a + min(ties + e, s->want) != top;
        pages::report(error, error_stride, blockIdx.y, failed);
    }
}

KERNEL void radix_emit(const float *scores, U tokens, U stride, Radix *s, U *dst, U page, U dst_stride,
                       U ggml) {
    U b = blockIdx.x, i = b * 256 + threadIdx.x, count = pages::complete(tokens + blockIdx.y, page);
    scores += size_t(blockIdx.y) * stride;
    s = radix_row(s);
    dst += size_t(blockIdx.y) * dst_stride;
    U key = i < count ? pages::key(scores[i], ggml) : 0;
    __shared__ U totals[8];
    uint2 ties = ranks(i < count && key == s->prefix, totals);
    bool take = i < count && (key > s->prefix || (key == s->prefix && ties.x < s->equal[b]));
    uint2 keep = ranks(take, totals);
    if (take) pages::put(dst, s->above[b] + keep.x, i, page);
}
