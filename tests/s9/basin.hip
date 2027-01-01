// CLOCK helpers from zellige-ai/basinkv f5262a7d, Apache-2.0.
// Copyright 2026 Zellige. Adapt only the ballot for native wave32.
// Keep Q8 bytes and Spud's existing ordered selector and attention.
__device__ inline U oasis_ballot_32(bool flag) { return U(__ballot(flag)); }
// Every thread of the block must call it with blockDim.x a multiple of 32 and <= 1024.
// s_warp needs >= 33 entries. Returns this thread's rank among flagged threads and sets
// `total`; the trailing barrier makes s_warp reusable by the next call.
__device__ __forceinline__ uint32_t qsa_block_rank(bool flag, uint32_t* s_warp, uint32_t& total) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);
    const uint32_t mask = oasis_ballot_32(flag);
    const uint32_t lt   = (lane == 0) ? 0u : (0xFFFFFFFFu >> (32 - lane));
    if (lane == 0) s_warp[warp] = static_cast<uint32_t>(__popc(mask));
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < n_warps; ++w) {
            const uint32_t c = s_warp[w];
            s_warp[w] = acc;
            acc += c;
        }
        s_warp[32] = acc;
    }
    __syncthreads();
    const uint32_t r = s_warp[warp] + static_cast<uint32_t>(__popc(mask & lt));
    total = s_warp[32];
    __syncthreads();
    return r;
}
// Pass 1 of a CLOCK step: hit-check and pin topk[0..n_top_pool), then compact the misses into
// miss_pools in topk-index order (deterministic; the radix Top-K emits ascending pool order).
// Returns the miss count; *n_hit_out gets the hit count. Pinned hits carry slot_epoch == ep.
__device__ uint32_t qsa_clock_pin_hits_compact_misses_block(
    const int32_t* __restrict__ topk,
    int32_t n_top_pool,
    int32_t valid_pool_end,                     // pools p >= valid_pool_end are ignored
    const int32_t* __restrict__ slot_to_pool,
    const int32_t* __restrict__ pool_to_slot,
    uint8_t* __restrict__ slot_ref,
    uint32_t* __restrict__ slot_epoch,
    uint32_t ep,
    int32_t W_pages,
    int32_t* __restrict__ miss_pools,
    uint32_t* s_warp,                           // >= 33 shared entries
    uint32_t* n_hit_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    uint32_t n_miss = 0u, n_hit = 0u;
    for (int32_t base = 0; base < n_top_pool; base += static_cast<int32_t>(blockDim.x)) {
        const int32_t i = base + tid;
        const int32_t p = (i < n_top_pool) ? topk[i] : -1;
        const bool valid = (p >= 0 && p < valid_pool_end);
        bool hit = false;
        if (valid) {
            const int32_t w = pool_to_slot[p];
            if (w >= 0 && w < W_pages && slot_to_pool[w] == p) {
                hit = true;
                slot_ref[w]   = 1u;
                slot_epoch[w] = ep;
            }
        }
        const bool miss = valid && !hit;
        uint32_t tot_miss = 0u, tot_hit = 0u;
        const uint32_t r = qsa_block_rank(miss, s_warp, tot_miss);
        if (miss) miss_pools[n_miss + r] = p;
        (void) qsa_block_rank(hit, s_warp, tot_hit);
        n_miss += tot_miss;
        n_hit  += tot_hit;
    }
    *n_hit_out = n_hit;
    return n_miss;
}

// Pass 2 of a CLOCK step: deterministic parallel victim allocation, equivalent to the serial
// hand scan (skip pinned/claimed, take empty or ref==0, clear ref==1 on the way, second sweep
// takes any unpinned slot), done 1 chunk of blockDim slots at a time with block ranks.
// Then evicts old owners and binds miss_pools[m] -> miss_slots[m] in parallel.
// Victims are guaranteed (no -1) whenever pinned hits + n_miss <= W_pages (n_top_pool <= W_pages).
__device__ void qsa_clock_alloc_victims_block(
    const int32_t* __restrict__ miss_pools,
    int32_t* __restrict__ miss_slots,
    uint32_t n_miss,
    int32_t* __restrict__ slot_to_pool,
    int32_t* __restrict__ pool_to_slot,
    uint8_t* __restrict__ slot_ref,
    uint32_t* __restrict__ slot_epoch,
    int32_t* __restrict__ d_clock_hand,
    uint32_t ep,
    int32_t W_pages,
    int32_t max_pools,
    uint32_t* s_warp,                           // >= 33 shared entries
    int32_t* s_misc                             // >= 2 shared entries
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int32_t nthr = static_cast<int32_t>(blockDim.x);
    if (tid == 0) {
        int32_t h0 = *d_clock_hand;
        if (h0 < 0 || h0 >= W_pages) h0 = 0;
        s_misc[0] = h0;
        s_misc[1] = -1;
    }
    __syncthreads();
    const int32_t hand = s_misc[0];

    uint32_t alloc = 0u;          // block-uniform
    int32_t  last_pos = -1;       // block-uniform: sweep position of the final victim
    for (int sweep = 0; sweep < 2 && alloc < n_miss; ++sweep) {
        for (int32_t base = 0; base < W_pages && alloc < n_miss; base += nthr) {
            const int32_t i = base + tid;
            const bool in_range = (i < W_pages);
            const int32_t w = in_range ? ((hand + i < W_pages) ? (hand + i) : (hand + i - W_pages)) : 0;
            bool cand = false, ref_set = false;
            if (in_range && slot_epoch[w] != ep) {
                if (sweep == 0) {
                    ref_set = (slot_to_pool[w] >= 0) && (slot_ref[w] != 0u);
                    cand    = !ref_set;
                } else {
                    cand = true;  // refs were all cleared by sweep 0; claimed slots carry epoch == ep
                }
            }
            uint32_t tot = 0u;
            const uint32_t r = qsa_block_rank(cand, s_warp, tot);
            const uint32_t need = n_miss - alloc;
            if (cand && r < need) {
                miss_slots[alloc + r] = w;
                slot_epoch[w] = ep;  // claim so sweep 1 cannot reuse w
            }
            if (tot >= need) {
                if (cand && r == need - 1u) s_misc[1] = i;
                __syncthreads();
                last_pos = s_misc[1];
                // The serial hand stops at the final victim: clear refs only before it
                if (ref_set && i < last_pos) slot_ref[w] = 0u;
                alloc = n_miss;
            } else {
                if (ref_set) slot_ref[w] = 0u;
                alloc += tot;
            }
        }
    }
    for (uint32_t m = alloc + static_cast<uint32_t>(tid); m < n_miss; m += static_cast<uint32_t>(nthr)) {
        miss_slots[m] = -1;  // unreachable when n_top_pool <= W_pages (kept defensive)
    }
    __syncthreads();

    // Evict old owners of all assigned victims (disjoint from the miss set: residents in topk are pinned hits)
    for (uint32_t m = static_cast<uint32_t>(tid); m < alloc; m += static_cast<uint32_t>(nthr)) {
        const int32_t w = miss_slots[m];
        const int32_t old_p = slot_to_pool[w];
        if (old_p >= 0 && old_p < max_pools && pool_to_slot[old_p] == w) {
            pool_to_slot[old_p] = -1;
        }
    }
    __syncthreads();

    // Bind new pools
    for (uint32_t m = static_cast<uint32_t>(tid); m < alloc; m += static_cast<uint32_t>(nthr)) {
        const int32_t p = miss_pools[m];
        const int32_t w = miss_slots[m];
        slot_to_pool[w] = p;
        pool_to_slot[p] = w;
        slot_ref[w]     = 1u;
        slot_epoch[w]   = ep;
    }
    if (tid == 0 && last_pos >= 0) {
        const int32_t nh = hand + last_pos + 1;
        *d_clock_hand = nh % W_pages;
    }
}


// Fixed-capacity development comparison, all offsets are in Q8 rows.
constexpr U HOT = 36864, SLOTS = 2048, POOLS = (262144 - HOT) / 4;
struct BasinPages {
    U hits, misses, prefix, tail, count;
    int hand, owner[SLOTS], slot[POOLS], misses_p[512], victims[512];
    U epoch[SLOTS];
    Byte ref[SLOTS];
};
static_assert(sizeof(BasinPages) <= 262144);

KERNEL void basin_reset(BasinPages *b) {
    U t = blockIdx.x * 256 + threadIdx.x;
    if (t < POOLS) b->slot[t] = -1;
    if (t < SLOTS) {
        b->owner[t] = -1;
        b->epoch[t] = b->ref[t] = 0;
    }
    if (!t) b->hand = 0;
}

// Position list is disposable after tracing. Never change the causal order.
KERNEL void basin_plan(BasinPages *b, U *positions, U end) {
    __shared__ int pages[512];
    __shared__ U scratch[33];
    __shared__ int misc[2];
    U i = threadIdx.x, id = positions[i * 4];
    int page = id < HOT ? -1 : int((id - HOT) / 4);
    pages[i] = page;
    __syncthreads();
    U hits;
    U n = qsa_clock_pin_hits_compact_misses_block(
        pages, 512, (end-HOT)/4, b->owner, b->slot, b->ref, b->epoch, end,
        SLOTS, b->misses_p, scratch, &hits);
    qsa_clock_alloc_victims_block(b->misses_p, b->victims, n, b->owner, b->slot,
        b->ref, b->epoch, &b->hand, end, SLOTS, POOLS, scratch, misc);
    __syncthreads();
    if (!i) {
        b->hits += hits;
        b->misses += n;
        b->prefix += 512 - n - hits;
        b->tail += end % 4;
        b->count = n;
    }
    if (page >= 0) {
        int slot = b->slot[page];
        if (slot < 0 || slot >= int(SLOTS) || b->owner[slot] != page) {
            atomicExch(positions+2051, 1u);
            slot = 0;
        }
        U start = HOT + 4 * U(slot);
        reinterpret_cast<uint4 *>(positions)[i] = make_uint4(start, start+1, start+2, start+3);
    }
    if (i < end % 4) positions[2048+i] = HOT + SLOTS*4 + i;
}

// Only missed complete pages and the open tail cross the link.
KERNEL void basin_fill(const BasinPages *b, const uint4 *cold, uint4 *hot, U end) {
    U i = blockIdx.x, t = threadIdx.x;
    if (i > b->count) return;
    bool tail = i == b->count;
    U rows = tail ? end % 4 : 4;
    U from = tail ? (end-HOT)/4 : U(b->misses_p[i]);
    U to = tail ? SLOTS : U(b->victims[i]);
    for (U j=t; j<rows*68; j+=128) hot[(HOT+4*to)*68+j] = cold[from*272+j];
}
