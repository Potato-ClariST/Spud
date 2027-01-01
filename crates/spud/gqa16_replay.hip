// Experimental replay-only FP32 GQA16. Inputs are already position-encoded:
// Q/output [probe][32][128], KV [row][2][K,V][128]. No gating or RoPE here.
namespace spud_gqa16 {
constexpr U width = 128, pair_words = 2 * width, row_words = 2 * pair_words;
constexpr U tile = 8;

// One wave per query head. The block shares one KV tile across either all
// sixteen siblings or half of them. Only the number of readers changes.
template<U Heads>
__device__ __forceinline__ void attend(const float *q, const U *positions,
        const float *cache, const float *pending, U first, U end, U window, float *out) {
    static_assert(Heads == 8 || Heads == 16);
    const U p = positions[blockIdx.y];
    if (p < first || p >= end) return;  // uniform across the block
    const U begin = window && p + 1 > window ? p + 1 - window : 0;
    const U lane = threadIdx.x % 32;
    const U head = blockIdx.x * Heads + threadIdx.x / 32;
    const U kv_head = head / 16;
    const U offset = (blockIdx.y * 32 + head) * width + lane;
    float x[4], acc[4] = {};
    #pragma unroll
    for (U i = 0; i < 4; ++i) x[i] = q[offset + i * 32];
    float peak = -INFINITY, mass = 0.f;
    __shared__ float data[tile * pair_words];
    for (U base = begin; base <= p; base += tile) {
        const U rows = min(tile, p + 1 - base);
        // Older rows are immutable until the whole batch has been read.
        // Never apply the ring modulo to staged rows or to a logical position.
        for (U i = threadIdx.x; i < rows * pair_words; i += Heads * 32) {
            const U pos = base + i / pair_words;
            const bool staged = pos >= first;
            const U slot = staged ? pos - first : (window ? pos % window : pos);
            const float *src = staged ? pending : cache;
            data[i] = src[slot * row_words + kv_head * pair_words + i % pair_words];
        }
        __syncthreads();
        for (U row = 0; row < rows; ++row) {
            const float *k = data + row * pair_words + lane;
            float dot = 0.f;
            #pragma unroll
            for (U i = 0; i < 4; ++i) dot = fmaf(x[i], k[i * 32], dot);
            const float score = wave_sum(dot) * 0.08838834764831844f; // 1/sqrt(128)
            const float next = fmaxf(peak, score);
            const float prior = expf(peak - next), weight = expf(score - next);
            mass = fmaf(mass, prior, weight);
            #pragma unroll
            for (U i = 0; i < 4; ++i)
                acc[i] = fmaf(weight, k[width + i * 32], acc[i] * prior);
            peak = next;
        }
        __syncthreads();
    }
    #pragma unroll
    for (U i = 0; i < 4; ++i) out[offset + i * 32] = acc[i] / mass;
}

KERNEL void gqa16_all(const float *q, const U *positions, const float *cache,
        const float *pending, U first, U end, U window, float *out) {
    attend<16>(q, positions, cache, pending, first, end, window, out);
}

KERNEL void gqa16_half(const float *q, const U *positions, const float *cache,
        const float *pending, U first, U end, U window, float *out) {
    attend<8>(q, positions, cache, pending, first, end, window, out);
}

// Launch after all readers on the same stream. For a batch longer than the
// window only its retained tail is committed, giving each slot one writer.
KERNEL void gqa16_commit(float *cache, const float *pending, U first, U skip, U window) {
    const U row = skip + blockIdx.x;
    const U slot = window ? (first + row) % window : first + row;
    for (U i = threadIdx.x; i < row_words; i += blockDim.x)
        cache[slot * row_words + i] = pending[row * row_words + i];
}
} // namespace spud_gqa16
