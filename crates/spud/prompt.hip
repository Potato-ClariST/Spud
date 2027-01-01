// Count, scan and place streamed prompt routes. Based on the scheduling
// pattern in Strata 53f58154 engine/src/prefill/moe_fused.cu (MIT,
// Copyright (c) 2026 Niko1221 and the Strata contributors). Spud uses a
// token mask per slot to make scatter order deterministic, and reuses
// Radiance-derived prompt_top8 and prefix256 (see THIRD_PARTY.md).

// One block covers 32 tokens. Each token picks eight distinct logical IDs.
// Therefore the number of lower bits in its physical slot's mask is exactly
// its ordinal in this block, even when the winning ranks are different.
KERNEL void prompt_count(U *pairs, const Byte *slots, U n, U *local,
                         U *histogram, U *scores) {
    __shared__ U masks[256];
    const U t = threadIdx.x, row = 32*blockIdx.x + t/8, rank = t%8;
    masks[t] = 0;
    __syncthreads();
    const U id = row < n ? pairs[16*row + rank] : ~0u;
    const bool valid = id < 256;
    const U slot = valid && slots ? slots[id] : id;
    const U bit = 1u << (t/8);
    if (valid) atomicOr(&masks[slot], bit);

    // Preserve raw bits for the normal host softmax. The evaluation-only
    // path normalizes on device and can change a few rounded weights.
    if (scores) {
        if (row < n) scores[8*row + rank] = pairs[16*row + 8 + rank];
    } else {
        float p = 0.f;
        if (valid) {
            const U offset = 16*row + 8;
            const float delta = __uint_as_float(pairs[offset+rank]) - __uint_as_float(pairs[offset]);
            p = float(exp(double(delta)));
        }
        float sum = 0.f;
#pragma unroll
        for (U r=0; r<8; ++r) sum += __shfl(p, r, 8);
        if (valid) pairs[16*row + rank] = __float_as_uint(p/sum);
    }
    __syncthreads();
    if (valid) {
        local[8*row + rank] = (slot << 8) | __popc(masks[slot] & (bit - 1));
    }
    histogram[t*gridDim.x + blockIdx.x] = __popc(masks[t]);
}

// Convert each physical slot's block counts into exclusive offsets in place.
// The host checks the total before the placement kernel can consume local[].
KERNEL void prompt_offsets(U *histogram, U groups, U *counts) {
    __shared__ U totals[8];
    const U t = threadIdx.x;
    U *row = histogram + blockIdx.x * groups;
    const U count = t < groups ? row[t] : 0;
    const U before = prefix256(count, totals);
    if (t < groups) row[t] = before;
    if (t == 255) counts[blockIdx.x] = before + count;
}

// Expert counts for the host, in mapped memory.
KERNEL void prompt_publish(const U *totals, U *host) { host[threadIdx.x] = totals[threadIdx.x]; }

// One resident slab, then groups of up to eight or sixteen touched host triples.
// Tile start rows and expert IDs must be relative to the current slab.
KERNEL void prompt_batches(const U *counts, U first, U width, U capacity, uint4 *info, U split, U fixed) {
    __shared__ U totals[8], start[32];
    const U slot = threadIdx.x, count = counts[slot];
    const U base = prefix256(count, totals);
    const U tile = prefix256((count + width - 1)/width, totals);
    // Shared uploads keep holes so both tiles address the same physical weights.
    const bool host = slot >= first && (fixed || count);
    const U index = prefix256(host, totals);
    if (host && index%capacity == 0) start[index/capacity] = base;
    __syncthreads();
    U offsets = tile;
    if (split) {
        // One tail per slot at most. Pack two independent prefix sums in
        // the low and high halves, then subtract the start of this slab.
        const U tail = count % 64;
        const U flag = !tail || tail > 32 ? 0 : tail <= 16 ? 1 : 65536;
        const U before = prefix256(flag, totals);
        __shared__ uint2 bounds[34]; // resident, 32 uploads, sentinel
        if (!slot) bounds[0] = make_uint2(0, 0);
        if (host && index%capacity == 0)
            bounds[1+index/capacity] = make_uint2(tile, before);
        if (slot == 255)
            bounds[1+(index+host+capacity-1)/capacity] = make_uint2(0, before+flag);
        __syncthreads();
        const U slab = host ? 1+index/capacity : 0;
        const uint2 begin = bounds[slab];
        const U prior = before-begin.y, total = bounds[slab+1].y-begin.y;
        // Descriptors in each slab are ordered 16, 32, 64. No change to
        // pair/output order. At most 1280 descriptors fit in 16 bits.
        const U wide = tile + ((total-prior)&65535) + ((total-prior)>>16);
        const U narrow = begin.x + (flag == 1 ? prior&65535 : (total&65535)+(prior>>16));
        offsets = wide | ((narrow+1)<<16);
    }
    info[slot] = make_uint4(base, offsets, host ? start[index/capacity] : 0, host ? index%capacity : slot);
}

KERNEL void prompt_place(const U *local, const U *histogram, const U *counts,
                         const uint4 *info, U n, U width, U *routes, U *tiles, float *mix,
                         const float *weights) {
    const U i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 8*n) return;
    const U slot = local[i] >> 8;
    const uint4 run = info[slot];
    const U ordinal = histogram[slot*gridDim.x + blockIdx.x] + (local[i] & 255);
    const U index = run.x + ordinal;
    routes[index] = ((i/8) << 8) | slot;
    if (weights) mix[16*(i/8) + i%8] = weights[i];
    mix[16*(i/8) + 8 + i%8] = float(index);
    if (ordinal%width == 0) {
        const U narrow = run.y >> 16;
        const U pos = narrow && counts[slot]-ordinal <= 32 ? narrow-1 : (run.y&65535)+ordinal/width;
        U *tile = tiles + 3*pos;
        tile[0] = run.w;
        tile[1] = index - run.z;
        tile[2] = min(width, counts[slot] - ordinal);
    }
}
