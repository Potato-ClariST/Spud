#pragma once
// One wave owns the tag set. The tag owner updates age in the cursor
// word of its own entry. Reset ages on every hit before selecting victims.
// Transient per-layer tags serve both single rows and grouped verification.
template<class Entry>
__device__ __forceinline__ U recent_way(
    Entry *entries, U lane, U capacity, U tag, U free, U inserts, U slot) {
    const bool valid = lane < capacity;
    const bool eligible = (free >> lane) & 1u;
    const U age = valid ? entries[lane].next : 0u;
    // Empty slots outrank real ages. Ties break towards the lower way.
    U priority = !eligible ? 0u : tag == ~0u ? ~0u :
        1u + (min(age, 0x03ffffffu) << 5) + (31u - lane);
    U updated = !eligible ? 0u : tag == ~0u ? ~0u : min(age, 0x03ffffffu) + 1;
    U key = tag, destination = ~0u;
    // All lanes take every shuffle, including unoccupied ways. Each
    // insertion owns exactly one previously unselected and unpinned way.
    for (U pending = inserts; pending; pending &= pending - 1) {
        const U source = __ffs(pending) - 1;
        U best = priority;
#pragma unroll
        for (U delta = 16; delta; delta >>= 1)
            best = max(best, __shfl_xor(best, delta, 32));
        const U way = __ffs(U(__ballot(priority == best))) - 1;
        const U incoming = __shfl(slot, source, 32);
        if (lane == source) destination = way;
        if (lane == way) {
            priority = 0;
            key = incoming;
            updated = 0;
        }
    }
    if (valid) {
        entries[lane].next = updated;
        entries[lane].key = key;
    }
    return destination;
}

template<class Entry>
__device__ __forceinline__ Byte *recent_slot(
    Entry *entries, U lane, U capacity, U tag, U free, U inserts, U slot) {
    const U way = recent_way(entries, lane, capacity, tag, free, inserts, slot);
    return way < capacity ? entries[way].base : nullptr;
}

// Two entries per lane. Select the oldest across both banks using one
// reduction per insert. Low six bits encode the winning physical way.
// Capacity is 33..64 and both free masks exclude current routes.
template<class Entry>
__device__ __forceinline__ U recent_two(
    Entry *entries, U lane, U capacity, U lo, U hi, U free_lo, U free_hi,
    U inserts, U slot) {
    U priority[2], age[2], key[2] = {lo, hi};
#pragma unroll
    for (U b = 0; b < 2; ++b) {
        U i = lane + 32 * b;
        bool eligible = ((b ? free_hi : free_lo) >> lane) & 1u;
        U prev = i < capacity ? entries[i].next : 0u;
        U value = key[b] == ~0u ? 0x03ffffffu : 1 + min(prev, 0x03fffffdu);
        priority[b] = eligible ? (value << 6) | (63u - i) : 0u;
        age[b] = eligible ? value : 0u;
    }
    U dest = ~0u;
    for (U pending = inserts; pending; pending &= pending - 1) {
        U src = __ffs(pending) - 1;
        U best = max(priority[0], priority[1]);
#pragma unroll
        for (U delta = 16; delta; delta >>= 1)
            best = max(best, __shfl_xor(best, delta, 32));
        U way = 63u - (best & 63u);
        U incoming = __shfl(slot, src, 32);
        if (lane == src) dest = way;
#pragma unroll
        for (U b = 0; b < 2; ++b) {
            if (way == lane + 32 * b) {
                priority[b] = 0;
                key[b] = incoming;
                age[b] = 0;
            }
        }
    }
#pragma unroll
    for (U b = 0; b < 2; ++b) {
        U i = lane + 32 * b;
        if (i < capacity) {
            entries[i].key = key[b];
            entries[i].next = age[b];
        }
    }
    return dest;
}
