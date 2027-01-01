// Follow-up to balanced_inline. Keep the compact source, output offsets,
// row tiles and per-panel math. Only permute the descriptor of a CTA.
#include "balanced.hip"

namespace weave {
enum Order { Mirror, Four, Rotate, Reverse };

__device__ __forceinline__ void descending(uint3& a, uint3& b) {
    if (a.z < b.z) {
        const uint3 old = a;
        a = b;
        b = old;
    }
}

template<Order Kind>
__device__ __forceinline__ uint3 select(const uint3* __restrict__ table) {
    const U i = blockIdx.y, n = gridDim.y, j = n-1-i;
    if constexpr (Kind == Reverse) return table[j];
    if constexpr (Kind == Rotate) {
        // Every x column has its own cyclic permutation of all y rows.
        // Spread concurrent workgroups over four different expert runs.
        const U y = i+(blockIdx.x%4)*(n/4);
        return table[y < n ? y : y-n];
    }
    const U lo = min(i,j), hi = max(i,j);
    if constexpr (Kind == Four) {
        // Independent quartets from the two ends. A remainder of 1..3
        // descriptors around the centre falls through to pair selection.
        const U p = lo & ~1u;
        if (n >= 2*p+4) {
            uint3 a = table[p], b = table[p+1], c = table[n-2-p], d = table[n-1-p];
            descending(a,b);
            descending(c,d);
            descending(a,c);
            descending(b,d);
            descending(b,c);
            return i == p ? a : i == p+1 ? b : i == n-2-p ? c : d;
        }
    }
    // Both partner blocks make the same stable decision, even on ties.
    uint3 a = table[lo], b = table[hi];
    descending(a,b);
    return i == lo ? a : b;
}

template<U Q, Order Kind>
__device__ __forceinline__ void dispatch(
    const Byte* gate, const Byte* up, const compact::Row* src, _Float16* out,
    U k, U rows, U n, const uint3* desc, const U* pairs) {
    const auto d = select<Kind>(desc);
    if (!d.z || d.z > 64 || k != 2048 || rows != 512) return;
    __shared__ balanced::Cache<Q,4> cache;
    if (d.z <= 16) balanced::run<Q,1,4>(gate,up,src,out,n,d,pairs,cache);
    else if (d.z <= 32) balanced::run<Q,2,4>(gate,up,src,out,n,d,pairs,cache);
    else balanced::run<Q,4,4>(gate,up,src,out,n,d,pairs,cache);
}
}

#define WEAVE_IQ(label,Q,kind) \
KERNEL __launch_bounds__(128) void weave_##label##_##Q( \
    const unsigned char* gate, const unsigned char* up, const compact::Row* src, _Float16* out, \
    U k, U rows, U n, U /*tokens*/, const uint3* desc, const U* pairs) { \
    weave::dispatch<Q,weave::kind>(gate,up,src,out,k,rows,n,desc,pairs); \
}
#define WEAVE_FAMILY(Q) \
WEAVE_IQ(mirror,Q,Mirror) \
WEAVE_IQ(four,Q,Four) \
WEAVE_IQ(rotate,Q,Rotate) \
WEAVE_IQ(reverse,Q,Reverse)
WEAVE_FAMILY(10)
WEAVE_FAMILY(12)
#undef WEAVE_FAMILY
#undef WEAVE_IQ
