// Include after ops/attention.hip. The host checks all 544-byte descriptors,
// their 16-byte alignment, distinct storage, windows and destination capacity.
#pragma once

namespace dense {
KERNEL void __launch_bounds__(64) dec_commit544(const Cache* layers,U first,U rows) {
    static_assert(sizeof(Cache)==24 && sizeof(uint4)==16);
    const U lane=threadIdx.x;
    if (rows!=1 || lane>=34) return;
    const Cache c=layers[blockIdx.y];
    // Unsigned wrap selects the full position when window is zero.
    // A 2048-row ring selects its low eleven bits instead.
    const size_t slot=first & (c.window-1u);
    const auto* src=static_cast<const uint4*>(__builtin_assume_aligned(c.pending,16));
    auto* dst=static_cast<uint4*>(__builtin_assume_aligned(c.live,16))+slot*34;
    __builtin_memcpy(dst+lane,src+lane,16);
    if (blockDim.x==32 && lane<2)
        __builtin_memcpy(dst+32+lane,src+32+lane,16);
}
}
