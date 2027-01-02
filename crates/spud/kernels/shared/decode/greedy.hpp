#pragma once
#include "../selection/greedy.hpp"

// The host requires temperature one, a multiple of four logits, and at
// most 256 partials. The scratch layout remains a single key per block.
KERNEL void __launch_bounds__(256) dec_greedy_top(
        const float* x, unsigned long long* work, U n) {
    using namespace spud::selection;
    x += size_t(blockIdx.y) * n;
    work += blockIdx.y * gridDim.x;
    const Key best = partition<Order::Masked, 256, true>(x, n / 4, blockIdx.x * 256, 0);
    if (!threadIdx.x) work[blockIdx.x] = best;
}
KERNEL void __launch_bounds__(256) dec_greedy_id(
        const unsigned long long* work, U* out, U parts) {
    const U id = spud::selection::merge_argmax<256>(work + blockIdx.x * parts, parts);
    if (!threadIdx.x) out[blockIdx.x] = id;
}
