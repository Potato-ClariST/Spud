// Listed Q8 attention with the strided split order of ops/attention.hip.
// Include after the guarded shared_gqa::step and Transformer adapters.
// This header supplies addressing only. The partial layout, float reduction,
// Q8 representation and normal/exceptional transpose come from those helpers.
#pragma once

namespace radiance::shared_gqa {

template<int D>
struct SplitList : Transformer<D, true, true> {
    using Base = Transformer<D, true, true>;
    U origin, parts;

    // A split owns groups [16*part,16*part+16), then advances 16*parts.
    // Preserve lane IDs within a group, including the clamped last lookup.
    __device__ __forceinline__ U index(U p) const {
        return origin + (p & ~15u) * parts + (p & 15u);
    }
    __device__ __forceinline__ const Octet* key(U p) const {
        return Base::key(index(p));
    }
    template<bool Tail, int N>
    __device__ __forceinline__ H weights(F score, U base, float& ref, float& mass, F (&acc)[N]) const {
        return Base::template weights<Tail>(score, index(base), ref, mass, acc);
    }
};

template<int D, int K, int V, bool ShareScale>
__device__ __forceinline__ void listed_splits(
    const float* q, const Octet* live, const Octet* pending, const U* ids, float* dst,
    U first, U listed, U splits, U rows, U heads, U kv_heads, U scale) {
    using Layout = SplitList<D>;
    // A device entry for L0 only. Reject unsupported shapes without a store.
    if (kv_heads < 1 || kv_heads > 2 || heads != 16 * kv_heads ||
        !rows || rows > 64 || first > 262144 - rows ||
        !listed || listed > 2048 || !splits || splits > (listed+15)/16 ||
        gridDim.x != kv_heads * splits || gridDim.y != rows || blockDim.x != 32) return;
    const U row = blockIdx.y, kv = blockIdx.x % kv_heads, part = blockIdx.x / kv_heads;
    const U origin = part * 16, step = 16 * splits;
    const U span = ((listed - origin + step - 1) / step) * 16;
    constexpr U bytes = D / Q8::block * Q8::bytes;
    const U bias = kv * bytes, head = kv * 16 + threadIdx.x % 16;
    const size_t item = size_t(row) * heads + head;
    // Only q, ids and dst are slice-local. 'first' is the start of the
    // *outer* pending tile; valid IDs can exceed first+rows on later slices.
    const Layout src{{q + item*D, live + bias, pending + bias, ids + size_t(row)*listed,
                      first, 0, listed, 0, threadIdx.x, span, span, kv_heads*bytes,
                      __uint_as_float(scale), 0.f}, origin, splits};
    attend<K,V,false,ShareScale>(src, dst + (item*splits + part)*(D+2));
}
}

#define SPUD_SPLIT_LIST(label,k,v,share) \
KERNEL void __launch_bounds__(32) gqa_split_##label(const float* q, const unsigned char* live, \
    const unsigned char* pending, const U* ids, float* dst, U first, U listed, U splits, U rows, \
    U heads, U kv_heads, U scale) { \
    radiance::shared_gqa::listed_splits<256,k,v,share>(q,live,pending,ids,dst,first,listed, \
        splits,rows,heads,kv_heads,scale); \
}
SPUD_SPLIT_LIST(k4v4,4,4,false)
SPUD_SPLIT_LIST(k2v4,2,4,false)
SPUD_SPLIT_LIST(k2v2,2,2,false)
SPUD_SPLIT_LIST(scale,4,4,true)
#undef SPUD_SPLIT_LIST
