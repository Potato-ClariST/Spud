// Windows, exchange and refills of routed experts. The grids are in experts.hpp.
#include "experts.hpp"

// Short expert runs, adapted from Radiance a0958bd6 r4d_moe_iqr.hip
// dot_run (Apache-2.0). One lane per routed expert, eight ranks per
// token. The shared expert is implicit and never occupies a ballot lane.
// Four byte indices fit in each src/dst word even in the second tile.
// Private to a single layer and one immutable generation of the pointer
// table. FIFO resets the cursor and tags on refresh. The opt-in recency
// path may carry tags validated against both logical maps at a drain.
struct WindowEntry { Byte *base; U key, next; };
struct WindowWrite { Byte *gate, *up, *down; };
static_assert(sizeof(WindowEntry) == 16 && sizeof(WindowWrite) == 24);

#ifdef SPUD_MATRIX_TRIAL
#include "kernels/shared/decode/recency.hpp"
#include "kernels/shared/decode/pair_cache.hpp"
#endif

// One wave owns the complete working set. Protect every hit before
// assigning the other entries to distinct misses in routing order.
template<bool Recent, bool Wide>
__device__ __forceinline__ void window_cache_plan(
    U lane, U slot, bool active, bool leader, U resident, WindowEntry *entries,
    U capacity, U gate_bytes, U up_bytes, WindowGroup &group, WindowWrite &write,
    U *status) {
    const bool mapped = active && slot >= resident;
    // decode_top8 already wrote zero (or the invalid-router sentinel)
    // for rows with no mapped ranks. Avoid touching coherent host memory
    // again for these rows, and skip tag traffic on fully resident layers.
    const U requested = U(__ballot(mapped));
    if (!requested) return;
    const U tag = lane < capacity ? entries[lane].key : ~0u;
    const U next = __shfl(lane == 0 ? entries[0].next : 0u, 0, 32);
    const U start = next < capacity ? next : 0;
    U hit = ~0u, free = ~0u >> (32 - min(32u, capacity));
    // An optional second entry per lane. Broadcast both masks before
    // assigning any replacement, including duplicate ranks across rows.
    U upper = Wide ? ~0u >> (64 - capacity) : 0;
    const U tag2 = Wide && lane + 32 < capacity ? entries[lane + 32].key : ~0u;
    // One probe per distinct mapped expert. Each lane owns one cache
    // entry. Broadcast the matching way to every rank sharing the expert.
    const U leaders = U(__ballot(leader));
    for (U pending = leaders & requested; pending; pending &= pending - 1) {
        const U key = __shfl(slot, __ffs(pending) - 1, 32);
        const U found = U(__ballot(tag == key));
        free &= ~found;
        if (mapped && slot == key && found) hit = __ffs(found) - 1;
        if constexpr (Wide) {
            const U extra = U(__ballot(tag2 == key));
            upper &= ~extra;
            if (mapped && slot == key && extra) hit = 32 + __ffs(extra) - 1;
        }
    }
    const U misses = U(__ballot(mapped && hit == ~0u));
    const U hits = leaders & requested & ~misses;
    const U candidates = leaders & misses;
    U index = __popc(candidates & ((1u << lane) - 1u));
    const bool insert = leader && mapped && hit == ~0u && index < __popc(free) + __popc(upper);
    const U inserts = U(__ballot(insert));
    if (leader && hit != ~0u) {
        const Byte *base = entries[hit].base;
        group.gate = base;
        group.up = base + gate_bytes;
        group.down = base + gate_bytes + up_bytes;
    }
#ifdef SPUD_MATRIX_TRIAL
    if constexpr (Recent) {
        Byte *base;
        if constexpr (Wide) {
            U way = recent_two(entries, lane, capacity, tag, tag2, free, upper, inserts, slot);
            base = way < capacity ? entries[way].base : nullptr;
        } else {
            base = recent_slot(entries, lane, capacity, tag, free, inserts, slot);
        }
        if (base) write = {base, base + gate_bytes, base + gate_bytes + up_bytes};
    } else
#endif
    if (insert) {
        // Rotate the unprotected ways so sparse misses do not continually
        // evict way zero. Every lane ranks its miss against the same mask.
        free = (free >> start) | (free << ((32 - start) & 31));
        const bool last = index + 1 == __popc(inserts);
        while (index--) free &= free - 1;
        const U way = (start + __ffs(free) - 1) & 31;
        WindowEntry &entry = entries[way];
        write = {entry.base, entry.base + gate_bytes, entry.base + gate_bytes + up_bytes};
        // Both projections complete on the same stream before any later
        // pass can observe this tag. No CPU fence or extra bulk copy.
        entry.key = slot;
        if (last) entries[0].next = way + 1;
    }
    if (active && lane % 8 == 0 && ((requested >> lane) & 255)) {
        U *row = status + (lane / 8) * 3;
        const U mask = (misses >> lane) & 255;
        if (*row != ~0u)
            *row = __popc(mask) | (mask << 8)
                 | (__popc((hits >> lane) & 255) << 16)
                 | (__popc((inserts >> lane) & 255) << 24);
    }
}

template<bool Cache, bool Recent = false, bool Wide = false>
__device__ __forceinline__ void make_window_groups(const U *ids, WindowGroup *groups, U n,
                          const void *const *g, const void *const *u, const void *const *d,
                          const void *sg, const void *su, const void *sd, WindowWrite *writes,
                          WindowEntry *entries, U capacity, U resident, U gb, U ub, U *status) {
    const U first = blockIdx.x * 4;
    const U lane = threadIdx.x, row = first + lane / 8, rank = lane % 8;
    const U slot = row < n ? ids[row * 16 + rank] : 0;
    // Slots are bytes. Intersect the eight bit planes to find matching
    // slots, excluding inactive lanes even when the route is slot zero.
    U mask = U(__ballot(row < n));
#pragma unroll
    for (U bit = 1; bit < 256; bit <<= 1) {
        const U peers = U(__ballot((slot & bit) != 0));
        mask &= (slot & bit) ? peers : ~peers;
    }
    if (row < n && !rank) {
        const U count = min(n - first, 4u);
        const U src = 0x03020100u + first * 0x01010101u;
        groups[row * 9] = {sg, su, sd, src | (row == first ? count << 28 : 0), src * 9};
    }
    WindowGroup group = {};
    const bool leader = U(__ffs(mask)) == lane + 1;
    if (leader) {
        group.gate = g[slot];
        group.up = u[slot];
        group.down = d[slot];
        U count = 0;
        for (; mask; mask &= mask - 1) {
            const U peer = __ffs(mask) - 1;
            const U token = first + peer / 8;
            const U pair = token * 9 + 1 + peer % 8;
            group.src |= token << (8 * count);
            group.dst |= pair << (8 * count);
            ++count;
        }
        group.src |= count << 28;
    }
    if constexpr (Cache) {
        WindowWrite write = {};
        window_cache_plan<Recent, Wide>(lane, slot, row < n, leader, resident, entries, capacity,
                          gb, ub, group, write, status);
        if (row < n) writes[row * 9 + 1 + rank] = write;
    }
    if (row < n) groups[row * 9 + 1 + rank] = group;
}

KERNEL void window_groups(const U *ids, WindowGroup *groups, U n,
                          const void *const *g, const void *const *u, const void *const *d,
                          const void *sg, const void *su, const void *sd) {
    make_window_groups<false>(ids, groups, n, g, u, d, sg, su, sd, nullptr, nullptr, 0, 0, 0, 0, nullptr);
}
KERNEL void window_groups_cache(const U *ids, WindowGroup *groups, U n,
                          const void *const *g, const void *const *u, const void *const *d,
                          const void *sg, const void *su, const void *sd,
                          WindowWrite *writes, WindowEntry *entries, U capacity,
                          U resident, U gb, U ub, U *status) {
    make_window_groups<true>(ids, groups, n, g, u, d, sg, su, sd, writes, entries,
                             capacity, resident, gb, ub, status);
}

#ifdef SPUD_MATRIX_TRIAL
KERNEL void window_groups_recent(const U *ids, WindowGroup *groups, U n,
                          const void *const *g, const void *const *u, const void *const *d,
                          const void *sg, const void *su, const void *sd,
                          WindowWrite *writes, WindowEntry *entries, U capacity,
                          U resident, U gb, U ub, U *status) {
    make_window_groups<true,true>(ids, groups, n, g, u, d, sg, su, sd, writes, entries,
                             capacity, resident, gb, ub, status);
}
KERNEL void window_groups_recent64(const U *ids, WindowGroup *groups, U n,
                          const void *const *g, const void *const *u, const void *const *d,
                          const void *sg, const void *su, const void *sd,
                          WindowWrite *writes, WindowEntry *entries, U capacity,
                          U resident, U gb, U ub, U *status) {
    make_window_groups<true,true,true>(ids, groups, n, g, u, d, sg, su, sd, writes, entries,
                             capacity, resident, gb, ub, status);
}
#endif

// Native-block read-through fill. Each workgroup owns disjoint output
// rows. Read the mapped stripe once, mirror its bytes in VRAM, and run
// the original MMVQ on the same stripe from LDS. All columns share it.
template<class BlockType, ggml_type T, int VDR, auto dot, bool Gate, U k, U rows>
__device__ __forceinline__ void cache_stripe(const void *src, Byte *dst, const block_q8_1 *x,
                                            float *out, U n, U columns, U output) {
    static_assert(k % ggml_cuda_type_traits<T>::qk == 0 && rows % 4 == 0);
    constexpr U bytes = 4 * (k / ggml_cuda_type_traits<T>::qk) * sizeof(BlockType);
    static_assert(bytes % sizeof(uint4) == 0);
    constexpr U words = bytes / sizeof(uint4);
    __shared__ uint4 tile[words];
    const U offset = blockIdx.y * words;
    const auto *input = static_cast<const uint4 *>(src) + offset;
    auto *copy = reinterpret_cast<uint4 *>(dst) + offset;
#pragma unroll
    for (U i = threadIdx.x; i < words; i += 128) {
        const uint4 value = input[i];
        tile[i] = value;
        copy[i] = value;
    }
    __syncthreads();
    out += blockIdx.y * 4;
    if (n == 4) spud_mmvq<T,VDR,dot,4,Gate>(tile,x,out,k,rows,0,0,columns,output);
    else if (n == 3) spud_mmvq<T,VDR,dot,3,Gate>(tile,x,out,k,rows,0,0,columns,output);
    else if (n == 2) spud_mmvq<T,VDR,dot,2,Gate>(tile,x,out,k,rows,0,0,columns,output);
    else spud_mmvq<T,VDR,dot,1,Gate>(tile,x,out,k,rows,0,0,columns,output);
}

template<class BlockType, ggml_type T, int VDR, auto dot, bool Gate>
__device__ __forceinline__ void cached_projection(const WindowGroup *groups,
            const WindowWrite *writes, const block_q8_1 *x, float *out) {
    constexpr U k = Gate ? 2048 : 512, rows = Gate ? 512 : 2048;
    const U group = Gate ? blockIdx.x / 2 : blockIdx.x;
    const bool up = Gate && (blockIdx.x & 1);
    const WindowGroup a = groups[group];
    const U n = a.src >> 28;
    if (!n) return;
    Byte *dst = nullptr;
    if (group % 9 != 0) {
        const WindowWrite target = writes[group];
        dst = Gate ? (up ? target.up : target.gate) : target.down;
    }
    if (!dst) {
        if constexpr (Gate) window_gu_impl<T,VDR,dot>(groups, x, out);
        else window_down_impl<T,VDR,dot>(groups, x, out);
        return;
    }
    const void *src = Gate ? (up ? a.up : a.gate) : a.down;
    const U columns = Gate ? a.src & 0x0fffffffu : a.dst;
    const U output = Gate ? (a.dst * 2 + (up ? 0x01010101u : 0u)) : a.dst;
    cache_stripe<BlockType,T,VDR,dot,Gate,k,rows>(src,dst,x,out,n,columns,output);
}
#define CACHE_PROJECT(name, enc, fn, gate) \
    KERNEL void name(const WindowGroup *groups, const block_q8_1 *x, float *out, const WindowWrite *writes) { \
        cached_projection<block_##fn, GGML_TYPE_##enc, VDR_##enc##_Q8_1_MMVQ, vec_dot_##fn##_q8_1, gate>(groups,writes,x,out); \
    }
CACHE_PROJECT(window_gu_cache_iq4, IQ4_XS, iq4_xs, true)
CACHE_PROJECT(window_gu_cache_q4, Q4_K, q4_K, true)
CACHE_PROJECT(window_gu_cache_q5, Q5_K, q5_K, true)
CACHE_PROJECT(window_down_cache_q4, Q4_K, q4_K, false)
CACHE_PROJECT(window_down_cache_q5, Q5_K, q5_K, false)
CACHE_PROJECT(window_down_cache_q6, Q6_K, q6_K, false)
#ifdef SPUD_MATRIX_TRIAL
// Production names above stay untouched. A paired table permits independent
// Down formats. The shared expert remains in group zero and never takes a way.
#define TRIAL_CACHE(name,enc,fn) \
    CACHE_PROJECT(window_gu_cache_##name, enc, fn, true) \
    CACHE_PROJECT(window_down_cache_##name, enc, fn, false)
CACHE_PROJECT(window_down_cache_iq4, IQ4_XS, iq4_xs, false)
CACHE_PROJECT(window_gu_cache_q6, Q6_K, q6_K, true)
TRIAL_CACHE(q8,Q8_0,q8_0)
TRIAL_CACHE(q8k,Q8_K,q8_K)
TRIAL_CACHE(iq3,IQ3_S,iq3_s)
TRIAL_CACHE(iq3xxs,IQ3_XXS,iq3_xxs)
TRIAL_CACHE(iq2s,IQ2_S,iq2_s)
TRIAL_CACHE(iq2xxs,IQ2_XXS,iq2_xxs)
TRIAL_CACHE(iq2xs,IQ2_XS,iq2_xs)
TRIAL_CACHE(q3,Q3_K,q3_K)
TRIAL_CACHE(q2,Q2_K,q2_K)
TRIAL_CACHE(nl,IQ4_NL,iq4_nl)
TRIAL_CACHE(mxfp4,MXFP4,mxfp4)
TRIAL_CACHE(nvfp4,NVFP4,nvfp4)
#undef TRIAL_CACHE
#include "kernels/shared/quant/verify_k.hpp"
#define VERIFY_K(name,enc,block,dot,gate) \
    KERNEL void name(const WindowGroup *groups, const block_q8_1 *x, float *out, const WindowWrite *writes) { \
        cached_projection<block, GGML_TYPE_##enc, VDR_##enc##_Q8_1_MMVQ, spud_quant::dot, gate>(groups,writes,x,out); \
    }
VERIFY_K(verify_gu_q5,Q5_K,block_q5_K,verify_q5,true)
VERIFY_K(verify_down_q5,Q5_K,block_q5_K,verify_q5,false)
VERIFY_K(verify_gu_q6,Q6_K,block_q6_K,verify_q6,true)
VERIFY_K(verify_down_q6,Q6_K,block_q6_K,verify_q6,false)
#undef VERIFY_K
#endif
#undef CACHE_PROJECT

// Exchange disjoint pairs in place. Both sides keep their original block
// layout. Each lane owns exactly one 16-byte vector on each side.
// Volatile selects ordered, system-scope accesses. With default accesses a
// 64-byte line written to VRAM was sometimes lost beside mapped host traffic,
// and the stale expert bytes stayed until the worker exited.
KERNEL void swap_mapped(uint4 *device, uint4 *host, const Byte *pairs, U stride) {
    typedef U Vector __attribute__((ext_vector_type(4)));
    const U i = blockIdx.x*256 + threadIdx.x;
    if (i >= stride) return;
    const U a = pairs[2*blockIdx.y], b = pairs[2*blockIdx.y+1];
    volatile Vector *x = reinterpret_cast<Vector *>(device) + a*stride+i;
    volatile Vector *y = reinterpret_cast<Vector *>(host) + b*stride+i;
    const Vector hot = *y, cold = *x;
    *x = hot;
    *y = cold;
}

// One 4 KiB page per workgroup. A row names the contiguous VRAM
// destination, the three disjoint pinned sources of one triple and their
// page counts, 20 bits each. Gate and up may use different encodings.
KERNEL void fill_loan(const unsigned long long *copies) {
    const U page = blockIdx.x;
    const unsigned long long *row = copies + 5 * blockIdx.y;
    const U gate = U(row[4]) & 0xfffff, up = U(row[4] >> 20) & 0xfffff, down = U(row[4] >> 40);
    if (page >= gate + up + down) return;
    uint4 *dst = reinterpret_cast<uint4 *>(row[0]);
    const U part = page < gate ? 0 : (page < gate + up ? 1 : 2);
    const U first = part == 0 ? 0 : (part == 1 ? gate : gate + up);
    const uint4 *src = reinterpret_cast<const uint4 *>(row[1 + part]);
    dst[page * 256 + threadIdx.x] = src[(page - first) * 256 + threadIdx.x];
}

#include "sample.hip"
