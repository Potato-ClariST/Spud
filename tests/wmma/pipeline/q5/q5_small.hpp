#pragma once
// Include after prompt16.hip. Every entry accepts rows or tokens with a tail.
// Launch grid=(ceil((rows-first)/tileRows), ceil(count/tileTokens)).
//                        tileRows   tileTokens   threads
// q5x_slice                 64          256          256
// q5x_half                  32          256          128
// q5x_quarter               32          128          128
namespace q5small {
using namespace p16;
using p16::H;

// A group still has four decoders per weight row. Reducing R or T splits
// short products into more independent groups without changing K ordering.
template<U R, U T>
__device__ __forceinline__ void dense(const B *__restrict__ data, const H *__restrict__ x,
                                      float *__restrict__ out, U rows, U cols, U count, U first) {
    constexpr U Rows = R*16, Waves = 2*R;
    const U tid = threadIdx.x, wave = tid/32, c = tid%16, hi = tid%32/16;
    const U row0 = first + blockIdx.x*Rows, tok0 = (blockIdx.y*Waves + wave)*16*T;
    if (!count || !cols || row0 >= rows) return;
    using W = Decoder<Q5_K, Rows, 256, 32*Waves>;
    const size_t stride = W::row_bytes(cols);
    __shared__ __align__(16) H tile[16][Rows][16];
    F8 sum[R][T] = {};
    W w;
    w.fetch(data, stride, row0, rows, 0, tid);
#pragma unroll 1
    for (U j = 0; j < cols; j += 256) {
        w.decode(j, tid, tile);
        __syncthreads();
        if (j + 256 < cols) w.fetch(data, stride, row0, rows, j + 256, tid);
        if (tok0 < count) {
            auto load = [&](U k, H8 (&u)[T]) {
                const H *p = x + size_t(j)*count + size_t(k)*count*16;
#pragma unroll
                for (U t = 0; t < T; ++t) {
                    const U tok = min(tok0 + t*16 + c, count - 1);
                    u[t] = *reinterpret_cast<const H8 *>(p + size_t(tok)*16 + 8*hi);
                }
            };
            H8 u[T];
            load(0, u);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (U k = 0; k < 16; ++k) {
                H8 v[R], next[T];
                if (k != 15) load(k + 1, next);
#pragma unroll
                for (U r = 0; r < R; ++r)
                    v[r] = *reinterpret_cast<const H8 *>(&tile[k][r*16+c][8*hi]);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (U r = 0; r < R; ++r)
#pragma unroll
                    for (U t = 0; t < T; ++t) sum[r][t] = mma(u[t], v[r], sum[r][t]);
                __builtin_amdgcn_sched_barrier(0);
                if (k != 15)
#pragma unroll
                    for (U t = 0; t < T; ++t) u[t] = next[t];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U tok = tok0 + t*16 + hi*8 + e;
            if (tok >= count) continue;
            const size_t off = size_t(tok)*rows + row0 + c;
#pragma unroll
            for (U r = 0; r < R; ++r)
                if (row0 + c + r*16 < rows)
                    out[off + r*16] = settle(sum[r][t][e]*OUT);
        }
}
} // namespace q5small

#define Q5X_SMALL(name, r, t) \
    KERNEL __launch_bounds__(64*r) void name(const unsigned char *data, const _Float16 *x, float *out, \
                                              U rows, U cols, U count, U first) { \
        q5small::dense<r, t>(data, x, out, rows, cols, count, first); \
    }
Q5X_SMALL(q5x_slice, 4, 2)
Q5X_SMALL(q5x_half, 2, 4)
Q5X_SMALL(q5x_quarter, 2, 2)
#undef Q5X_SMALL
