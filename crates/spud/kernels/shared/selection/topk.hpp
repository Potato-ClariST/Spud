#pragma once
#include "order.hpp"

namespace spud::selection {
// Packed verification rows reject any nonfinite *scaled* logit. Each
// rank is broadcast only once, after the first wave selects the winner.
struct Packed {
    using Entry = Key;
    __device__ static __forceinline__ Key empty() { return 0; }
    __device__ static __forceinline__ Key score(float v, U i, U temp) {
        const float scaled = __fdiv_rn(v, __uint_as_float(temp));
        return key<Order::Numeric>(__float_as_uint(scaled), i);
    }
    __device__ static __forceinline__ Key choose(Key a, Key b) { return b > a ? b : a; }
    __device__ static __forceinline__ Key publish(Key v, Key* out) {
        __shared__ Key chosen;
        v = block_max<256>(v);
        if (!threadIdx.x) *out = chosen = v;
        __syncthreads();
        return chosen;
    }
    __device__ static __forceinline__ bool remove(Key a, Key b) { return a == b; }
};

// Pair rows validate the original value before dividing. Keep their
// float representation, including the sign of the selected zero.
template<bool Masked>
struct Pairs {
    using Entry = Pair;
    __device__ static __forceinline__ Pair empty() { return {-INFINITY, ~0u}; }
    __device__ static __forceinline__ Pair score(float v, U i, U temp) {
        if (isfinite(v)) return {__fdiv_rn(v, __uint_as_float(temp)), i};
        if (Masked && v == -INFINITY) return empty();
        return {INFINITY, ~0u};
    }
    __device__ static __forceinline__ Pair choose(Pair a, Pair b) { return best(a, b); }
    __device__ static __forceinline__ Pair publish(Pair v, Pair* out) {
        v = block_best(v);
        if (!threadIdx.x) *out = v;
        return v;
    }
    __device__ static __forceinline__ bool remove(Pair a, Pair b) { return a.id == b.id; }
};

// One ordered list per partition. Remove only the chosen entry from
// each lane's registers so equal-valued tokens survive in ID order.
template<class Rules, int Items>
__device__ __forceinline__ void winners(typename Rules::Entry (&keys)[Items],
                                       typename Rules::Entry* output, U count) {
    for (U rank = 0; rank < count; ++rank) {
        auto v = keys[0];
#pragma unroll
        for (int j = 1; j < Items; ++j) v = Rules::choose(v, keys[j]);
        const auto selected = Rules::publish(v, output + rank);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (Rules::remove(keys[j], selected)) keys[j] = Rules::empty();
    }
}

template<class Rules, int Items>
__device__ __forceinline__ void top_rows(const float* x, typename Rules::Entry* out,
                                        U n, U k, U temp) {
    typename Rules::Entry keys[Items];
    const float* row = x + size_t(blockIdx.y) * n;
    const U start = blockIdx.x * (256 * Items) + threadIdx.x;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const U i = start + 256 * j;
        keys[j] = i < n ? Rules::score(row[i], i, temp) : Rules::empty();
    }
    winners<Rules>(keys, out + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * k, k);
}

// Low-workspace fallback. Retire winners in the disposable logits only
// for k > 1. Preserve the scan's treatment of overflow after scaling.
__device__ __forceinline__ void top_strided(float* x, Pair* out, U n, U k, U temp) {
    const U t = threadIdx.x;
    for (U j = 0; j < k; ++j) {
        Pair a = Pairs<true>::empty();
        for (U i = blockIdx.x * blockDim.x + t; i < n; i += blockDim.x * gridDim.x) {
            const float v = x[i];
            if (isnan(v) || v == INFINITY) a = {INFINITY, ~0u};
            else if (isfinite(v)) a = best(a, {__fdiv_rn(v, __uint_as_float(temp)), i});
        }
        a = block_best(a);
        if (!t) {
            out[blockIdx.x * k + j] = a;
            if (k > 1 && a.id < n) x[a.id] = -INFINITY;
        }
        __syncthreads();
    }
}

// Each lane advances a single sorted list. Only thread zero consumes the
// merged sequence for top-p, minimum probability and the final draw.
__device__ __forceinline__ void merge_lists(const Pair* in, Pair* list, U blocks, U k) {
    const U t = threadIdx.x;
    U cursor = 0;
    for (U rank = 0; rank < k; ++rank) {
        const Pair a = t < blocks && cursor < k ? in[t * k + cursor] : Pairs<true>::empty();
        const Pair b = block_best(a);
        if (!t) list[rank] = b;
        if (a.id == b.id) ++cursor;
        __syncthreads();
    }
}
} // namespace spud::selection
