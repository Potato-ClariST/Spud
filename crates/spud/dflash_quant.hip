// DFlash2 weights of any encoding. The embedding always comes from the target.
#include "dflash_select.hpp"

// Gather from the original target embedding, one vector per position. The
// numeric mask ID is internal to this batch and never reaches the tokenizer.
KERNEL void dflash_embed(const Byte *w, float *out, U anchor, U type, U block, U size) {
    const U i = blockIdx.x * 256 + threadIdx.x;
    const size_t j = size_t(i < 2048 ? anchor : 248077u) * 2048 + i % 2048;
    out[i] = dense::load(w + j / block * size, i % block, type);
}

// F32 and F16 projections. Four rows per workgroup, one wave each.
KERNEL void dflash_float(const Byte *w, const float *x, float *y, U rows, U cols, U type) {
    const U row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    x += size_t(blockIdx.y) * cols;
    float sum = 0.f;
    if (type == 0) {
        const float *v = reinterpret_cast<const float *>(w) + size_t(row) * cols;
        for (U i = lane; i < cols; i += 32) sum = fmaf(v[i], x[i], sum);
    } else {
        const __half *v = reinterpret_cast<const __half *>(w) + size_t(row) * cols;
        for (U i = lane; i < cols; i += 32) sum = fmaf(__half2float(v[i]), x[i], sum);
    }
    sum = wave_sum(sum);
    if (!lane) y[size_t(blockIdx.y) * rows + row] = sum;
}

struct DfBlocks {
    const Byte *w;
    U type, block, size;
    __device__ __forceinline__ float operator()(U row, U col) const {
        return dense::load(w + (size_t(row) * 256 + col) / block * size, col % block, type);
    }
};
KERNEL void dflash_select_any(const DfCandidate *partial, const float *h, const Byte *pred, const Byte *succ,
                              U *ids, U anchor, U n, U vocab, U pred_type, U pred_block, U pred_size, U succ_type,
                              U succ_block, U succ_size) {
    df_select(partial, h, DfBlocks{pred, pred_type, pred_block, pred_size},
              DfBlocks{succ, succ_type, succ_block, succ_size}, ids, anchor, n, vocab);
}
KERNEL void dflash_select_any32(const DfCandidate *partial, const float *h, const Byte *pred, const Byte *succ,
                              U *ids, U anchor, U n, U vocab, U pred_type, U pred_block, U pred_size, U succ_type,
                              U succ_block, U succ_size) {
    df_select<32>(partial, h, DfBlocks{pred, pred_type, pred_block, pred_size},
              DfBlocks{succ, succ_type, succ_block, succ_size}, ids, anchor, n, vocab);
}
