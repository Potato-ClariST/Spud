#pragma once
// Optional full-tile variants. Include after q5.hpp. These use the same
// 64 x 512 tile and launch preconditions as p16_q5_full.
namespace q5tight {
using namespace p16;
using p16::H;
using q5x::Panel;

// Split is the number of weight rows completed before issuing the next
// activation fetch. The remaining rows consume each old activation operand
// in turn, immediately freeing its registers for one new operand.
template<U Split>
__device__ __forceinline__ void tight(const Panel &tile, const H *base, F8 (&sum)[4][4],
                                      U count, U tid) {
    const U c = tid%16, hi = tid%32/16;
    auto load = [&](U k, U t) {
        return *reinterpret_cast<const H8 *>(base + size_t(k)*count*16 + 256*t);
    };
    H8 u[4];
#pragma unroll
    for (U t = 0; t < 4; ++t) u[t] = load(0,t);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (U k = 0; k < 8; ++k) {
        H8 v[4];
#pragma unroll
        for (U r = 0; r < 4; ++r) v[r] = *reinterpret_cast<const H8 *>(&tile[k][r*16+c][8*hi]);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (U r = 0; r < Split; ++r)
#pragma unroll
            for (U t = 0; t < 4; ++t) sum[r][t] = mma(u[t],v[r],sum[r][t]);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (U t = 0; t < 4; ++t) {
            H8 next;
            if (k != 7) next = load(k+1,t);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (U r = Split; r < 4; ++r) sum[r][t] = mma(u[t],v[r],sum[r][t]);
            if (k != 7) u[t] = next;
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template<U Split>
__device__ __forceinline__ void dense(const B *__restrict__ data, const H *__restrict__ x,
                                      float *__restrict__ out, U rows, U cols, U count, U first) {
    const U tid = threadIdx.x, wave = tid/32, c = tid%16, hi = tid%32/16;
    const U row0 = first + blockIdx.x*64, tok0 = (blockIdx.y*8 + wave)*64;
    if (!count || !cols || row0 >= rows) return;
    constexpr U bytes = block_bytes(Q5_K);
    const B *p = data + (row0 + tid/4)*row_bytes(Q5_K, cols);
    const H *a = x + size_t(tok0+c)*16 + 8*hi;
    __shared__ __align__(16) Panel tile[2];
    F8 sum[4][4] = {};
    q5x::Block<false> w;
    w.begin(p, tid%4);
#pragma unroll 1
    for (U j = 0; j < cols; j += 256, p += bytes) {
        w.emit<0>(tile[0], tid);
        w.emit<1>(tile[1], tid);
        __syncthreads();
        if (j + 256 < cols) w.begin(p + bytes, tid%4);
#pragma unroll
        for (U b = 0; b < 2; ++b)
            tight<Split>(tile[b], a + size_t(j + b*128)*count, sum, count, tid);
        __syncthreads();
    }
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const size_t off = size_t(tok0 + t*16 + hi*8 + e)*rows + row0 + c;
#pragma unroll
            for (U r = 0; r < 4; ++r) out[off + r*16] = settle(sum[r][t][e]*OUT);
        }
}
} // namespace q5tight
#define Q5X_TIGHT(name, split) \
    KERNEL __launch_bounds__(256) void name(const unsigned char *data, const _Float16 *x, float *out, \
                                             U rows, U cols, U count, U first) { \
        q5tight::dense<split>(data, x, out, rows, cols, count, first); \
    }
Q5X_TIGHT(q5x_tight_full, 0)
Q5X_TIGHT(q5x_late_full, 2)
#undef Q5X_TIGHT
