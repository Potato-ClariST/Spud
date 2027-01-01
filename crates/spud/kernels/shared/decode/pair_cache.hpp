#pragma once
// One private table per layer during a decode loan. Base addresses are contiguous
// pairs of compressed GGUF tensors. The backing pointers may be discontiguous.
// No other stream may consult the published addresses before pair_cache_fill.
struct PairWay { Byte *base; U key, next; const Byte *up, *down; };
struct PairFill { const uint4 *up, *down; uint4 *dst; };
static_assert(sizeof(PairWay) == 32 && sizeof(PairFill) == 24);

// 0 permanent or seeded, 1 mapped, 2 demand hit. The top-k router has
// already recorded distinct logical IDs. Keep invalid routes as sentinels.
template<bool Wide>
__device__ __forceinline__ void plan_pair(PairWay *ways, const Byte **up, const Byte **down,
                            U *record, PairFill *jobs, U capacity, U count, U n, U ub) {
    U lane = threadIdx.x;
    Byte *state = reinterpret_cast<Byte *>(ways + (Wide ? 64 : 32));
    U id = lane < count ? record[lane] : ~0u;
    U kind = id < n ? state[id] : 0;
    if (lane < count) jobs[lane].dst = nullptr;
    // Never replace the same ID twice, even for malformed routes.
    U free = ~0u >> (32 - min(capacity, 32u));
    U second = Wide ? ~0u >> (64 - capacity) : 0u;
    U tag2 = Wide && lane + 32 < capacity ? ways[lane + 32].key : ~0u;
    U tag = lane < capacity ? ways[lane].key : ~0u;
    U live = U(__ballot(kind == 2));
    U wanted = U(__ballot(kind == 1));
    bool unique = true;
    for (U f = live | wanted; f; f &= f - 1) {
        U owner = __ffs(f) - 1;
        U key = __shfl(id, owner, 32);
        free &= ~U(__ballot(tag == key));
        if constexpr (Wide) second &= ~U(__ballot(tag2 == key));
        unique &= id != key || lane <= owner;
    }
    wanted &= U(__ballot(unique));
    bool add = ((wanted >> lane) & 1u) &&
        __popc(wanted & ((1u << lane) - 1)) < __popc(free) + __popc(second);
    U inserts = U(__ballot(add));
    U way;
    if constexpr (Wide) {
        way = recent_two(ways, lane, capacity, tag, tag2, free, second, inserts, id);
    } else {
        way = recent_way(ways, lane, capacity, tag, free, inserts, id);
    }
    U old = __shfl(tag, way & 31, 32);
    if constexpr (Wide) {
        U upper = __shfl(tag2, way & 31, 32);
        old = way >= 32 ? upper : old;
    }
    if (kind == 2) record[lane] = id | 0x10000u;
    if (add) {
        PairWay &dst = ways[way];
        if (old < n) {
            up[old] = dst.up;
            down[old] = dst.down;
            state[old] = 1;
        }
        dst.up = up[id];
        dst.down = down[id];
        jobs[lane] = {reinterpret_cast<const uint4 *>(dst.up),
                      reinterpret_cast<const uint4 *>(dst.down),
                      reinterpret_cast<uint4 *>(dst.base)};
        up[id] = dst.base;
        down[id] = dst.base + ub;
        state[id] = 2;
        record[lane] = id | 0x20000u;
    }
}

KERNEL void pair_cache_plan(PairWay *ways, const Byte **up, const Byte **down,
                            U *record, PairFill *jobs, U capacity, U count, U n, U ub) {
    plan_pair<false>(ways, up, down, record, jobs, capacity, count, n, ub);
}
KERNEL void pair_cache_plan64(PairWay *ways, const Byte **up, const Byte **down,
                              U *record, PairFill *jobs, U capacity, U count, U n, U ub) {
    plan_pair<true>(ways, up, down, record, jobs, capacity, count, n, ub);
}

// Read-only verification, including rejected suffixes. Do not refresh ages.
KERNEL void pair_cache_probe(const Byte *state, U *record, U count, U n) {
    U i = threadIdx.x;
    if (i >= count) return;
    U id = record[i];
    if (id < n && state[id] == 2) record[i] = id | 0x10000u;
}

// A single mapped read on a cold insertion. Source stripes are independent,
// so the two original projection kernels can consume unchanged pointer tables.
KERNEL void pair_cache_fill(const PairFill *jobs, U nu, U nd) {
    const PairFill &job = jobs[blockIdx.y];
    uint4 *dst = job.dst;
    if (!dst) return;
    U start = blockIdx.x * 1024 + threadIdx.x;
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        U i = start + 256 * j;
        if (i < nu) dst[i] = job.up[i];
        else if (i - nu < nd) dst[i] = job.down[i - nu];
    }
}
