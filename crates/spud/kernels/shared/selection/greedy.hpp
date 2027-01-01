#pragma once
#include "order.hpp"

namespace spud::selection {
// Aligned verification and shortlist rows already contain four logits per
// element. The single-token caller guarantees only float alignment.
__device__ __forceinline__ uint4 four(const uint4* row, U group) {
    return row[group];
}
__device__ __forceinline__ uint4 four(const float* row, U group) {
    uint4 v;
    __builtin_memcpy(&v, row + 4 * group, sizeof(v));
    return v;
}

template<Order Policy>
__device__ __forceinline__ Key group_max(Key current, uint4 v, U group) {
    const U bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        const Key score = key<Policy>(bits[j], 4 * group + j);
        current = score > current ? score : current;
    }
    return current;
}

// All three launch geometries use the same four-logit traversal. The
// masked one-row path issues a single load per active lane.
template<Order Policy, U Threads, bool SingleLoad = false, class Element>
__device__ __forceinline__ Key partition(const Element* row, U groups, U start, U stride) {
    Key v = 0;
    const U first = start + threadIdx.x;
    if constexpr (SingleLoad) {
        if (first < groups) v = group_max<Policy>(v, four(row, first), first);
    } else {
        for (U i = first; i < groups; i += stride)
            v = group_max<Policy>(v, four(row, i), i);
    }
    return block_max<Threads, SingleLoad>(v);
}

__device__ __forceinline__ U row_argmax(const uint4* logits, U groups) {
    return id(partition<Order::Bitwise, 1024>(logits + blockIdx.x * groups, groups, 0, 1024));
}

template<U Threads>
__device__ __forceinline__ U merge_argmax(const Key* parts, U count) {
    static_assert(Threads == 32 || Threads == 256);
    Key v = 0;
    if constexpr (Threads == 32) {
        for (U i = threadIdx.x; i < count; i += 32)
            v = parts[i] > v ? parts[i] : v;
        return id(wave_max(v));
    } else {
        // The host caps the one-row workspace at 256 partials.
        if (threadIdx.x < count) v = parts[threadIdx.x];
        return ~U(block_max<256, true>(v));
    }
}
} // namespace spud::selection
