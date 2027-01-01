#pragma once
// Optional unaligned-token variant, included after q5.hpp. Uses the same
// p16_q5 launch and arguments, with no _full entry.
namespace q5lap {
using namespace p16;
using p16::H;
using q5x::Panel;

template<bool Interior>
__device__ __forceinline__ void publish(float *out, const F8 (&sum)[4][4], U rows,
                                      U row0, U tok0, U begin, U end, U tid) {
    const U c = tid%16, hi = tid%32/16;
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U i = t*16 + hi*8 + e;
            if (!Interior && (i < begin || i >= end)) continue;
            const size_t off = size_t(tok0 + i)*rows + row0 + c;
#pragma unroll
            for (U r = 0; r < 4; ++r)
                if (Interior || row0 + c + r*16 < rows)
                    out[off + 16*r] = settle(sum[r][t][e]*OUT);
        }
}

// An incomplete final wave reads the last 64 input tokens contiguously.
// It discards overlapping products and writes only its own output interval.
template<bool Slide>
__device__ __forceinline__ void dense(const B *__restrict__ data, const H *__restrict__ x,
                                      float *__restrict__ out, U rows, U cols, U count,
                                      U first, Panel (&tile)[2]) {
    const U tid = threadIdx.x, wave = tid/32, c = tid%16, hi = tid%32/16;
    const U row0 = first + blockIdx.x*64, own = (blockIdx.y*8 + wave)*64;
    if (!count || !cols || row0 >= rows) return;
    const U row = min(row0 + tid/4, rows - 1);
    constexpr U bytes = block_bytes(Q5_K);
    const B *p = data + row*row_bytes(Q5_K, cols);
    const U tok0 = Slide ? min(own, count - 64) : 0;
    F8 sum[4][4] = {};
    q5x::Block<false> w;
    w.begin(p, tid%4);
#pragma unroll 1
    for (U j = 0; j < cols; j += 256, p += bytes) {
        w.emit<0>(tile[0], tid);
        w.emit<1>(tile[1], tid);
        __syncthreads();
        if (j + 256 < cols) w.begin(p + bytes, tid%4);
        if (own < count) {
            if constexpr (Slide) {
#pragma unroll
                for (U b = 0; b < 2; ++b)
                    q5x::stream<true, false>(tile[b], x + size_t(j + b*128)*count,
                                             tok0, b, sum, count, tid);
            } else {
                // Fewer than 64 tokens in the entire input. Only wave zero
                // multiplies; keep all eight waves for the weight decoder.
                const H *a[4];
#pragma unroll
                for (U t = 0; t < 4; ++t) a[t] = x + size_t(min(16*t+c, count-1))*16 + 8*hi;
#pragma unroll 1
                for (U b = 0; b < 2; ++b) q5x::product(tile[b], a, sum, count, j + 128*b, tid);
            }
        }
        __syncthreads();
    }
    if (own >= count) return;
    if (Slide && own == tok0 && rows - row0 >= 64)
        publish<true>(out, sum, rows, row0, tok0, 0, 64, tid);
    else
        publish<false>(out, sum, rows, row0, tok0, own - tok0, Slide ? 64 : count, tid);
}
} // namespace q5lap

KERNEL __launch_bounds__(256) void q5x_lap(const unsigned char *data, const _Float16 *x, float *out,
                                          U rows, U cols, U count, U first) {
    __shared__ __align__(16) q5x::Panel tile[2];
    if (count >= 64) q5lap::dense<true>(data, x, out, rows, cols, count, first, tile);
    else q5lap::dense<false>(data, x, out, rows, cols, count, first, tile);
}
