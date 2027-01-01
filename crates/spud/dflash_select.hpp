#pragma once
// Candidate selection of the DFlash2 graph, for BF16 and quantized codebooks.
// See dflash.hip for its origin.

#include "kernels/shared/selection/order.hpp"

struct DfCandidate {
    U id;
    float score;
};

__device__ __forceinline__ bool df_better(DfCandidate a, DfCandidate b) {
    return spud::selection::better(a, b);
}

__device__ __forceinline__ DfCandidate df_wave_best(DfCandidate x) {
    return spud::selection::wave_best(x);
}

// Each wave merges one position's 128 sorted lists. The selector then
// walks those positions in order using the immediately preceding choice.
// The log-softmax normalizer is constant across candidates in a row and
// can be omitted for greedy selection.
template<U K=16, class Pred, class Succ>
__device__ __forceinline__ void df_select(const DfCandidate *partial, const float *h, Pred pred,
                                         Succ succ, U *ids, U anchor, U n, U vocab) {
    __shared__ DfCandidate top[8][K];
    __shared__ float scores[K];
    __shared__ U previous;
    const U t = threadIdx.x, wave = t / 32, lane = t % 32;
    if (!t) previous = anchor;
    if (wave < n) {
        const DfCandidate *lists = partial + wave * 128 * K;
        U cursor[4] = {};
        DfCandidate heads[4];
#pragma unroll
        for (U i = 0; i < 4; ++i) heads[i] = lists[(lane + 32 * i) * K];
        for (U rank = 0; rank < K; ++rank) {
            DfCandidate best = heads[0];
#pragma unroll
            for (U i = 1; i < 4; ++i)
                if (df_better(heads[i], best)) best = heads[i];
            best = df_wave_best(best);
            if (!lane) top[wave][rank] = best;
#pragma unroll
            for (U i = 0; i < 4; ++i)
                if (heads[i].id == best.id && rank + 1 < K)
                    heads[i] = lists[(lane + 32 * i) * K + ++cursor[i]];
        }
    }
    __syncthreads();
    for (U p = 0; p < n; ++p) {
        const U prev = previous;
        for (U j = wave; j < K; j += 8) {
            const DfCandidate cand = top[p][j];
            float sum = 0.f;
            if (prev < vocab && cand.id < vocab) {
#pragma unroll
                for (U i = lane; i < 256; i += 32) {
                    const float z = pred(prev, i) * h[p * 256 + i];
                    sum = fmaf(z, succ(cand.id, i), sum);
                }
            } else {
                sum = NAN;
            }
            const float score = cand.score + wave_sum(sum);
            if (!lane) scores[j] = score;
        }
        __syncthreads();
        if (!t) {
            U index = 0;
            bool valid = true;
#pragma unroll
            for (U j = 0; j < K; ++j) {
                valid &= isfinite(scores[j]);
                if (scores[j] > scores[index]) index = j;
            }
            previous = valid ? top[p][index].id : ~0u;
            ids[p] = previous;
            // The 32-candidate direct adapters reserve two result words per
            // mask. Keep the runner-up gap beside the IDs in the same readback.
            if constexpr(K == 32) {
                float runner=-INFINITY;
                #pragma unroll
                for (U j=0;j<K;++j) if(j!=index) runner=fmaxf(runner,scores[j]);
                ids[n+p]=__float_as_uint(scores[index]-runner);
            }
        }
        __syncthreads();
    }
}
