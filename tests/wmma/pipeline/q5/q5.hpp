#pragma once
// Include after prompt16.hip. Same 16-column packed input and output as p16_q5.
// 256 threads; grid = (ceil((rows-first)/64), ceil(count/512)). The _full
// entries require (rows-first) % 64 == count % 512 == 0. K is a multiple of 256.
namespace q5x {
using namespace p16;
using p16::H;

using Panel = H[8][64][16];

// A 256-column GGUF block has one header and one fifth-bit plane. The pair
// schedule prefetches all 256 codes, the fold schedule only 128 at a time.
// Both reuse the same decoded scale/minimum and fifth-bit plane across panels.
template<bool Fold>
struct Block {
    Unit<Q5_K, Fold ? 128 : 256> w;

    __device__ __forceinline__ void begin(const B *p, U part) {
        w.fetch(p, part, 0);
    }

    __device__ __forceinline__ void second(const B *p, U part) {
        if constexpr (Fold) {
#pragma unroll
            for (U i = 0; i < 2; ++i)
                w.q[i] = *reinterpret_cast<const I2 *>(p + 48 + 64 + 32*i + 8*part);
        }
    }

    template<U Half>
    __device__ __forceinline__ void emit(Panel &tile, U tid) {
        const U part = tid % 4;
        if constexpr (!Half) w.scales();
#pragma unroll
        for (U g = 0; g < 4; ++g) {
            H8 &dst = *reinterpret_cast<H8 *>(&tile[2*g + part/2][tid/4][8*(part%2)]);
            if constexpr (Fold) dst = w.columns(part, 4*Half, g);
            else dst = w.columns(part, 0, 4*Half + g);
        }
    }
};

template<U T>
__device__ __forceinline__ void product(const Panel &tile, const H *(&a)[T],
                                        F8 (&sum)[4][T], U count, U j, U tid) {
    const U c = tid%16, hi = tid%32/16;
#pragma unroll 2
    for (U k = 0; k < 8; ++k) {
        H8 v[4], u[T];
        const size_t part = size_t(j/16 + k)*count*16;
#pragma unroll
        for (U t = 0; t < T; ++t) u[t] = *reinterpret_cast<const H8 *>(a[t] + part);
#pragma unroll
        for (U r = 0; r < 4; ++r) v[r] = *reinterpret_cast<const H8 *>(&tile[k][r*16 + c][8*hi]);
#pragma unroll
        for (U r = 0; r < 4; ++r)
#pragma unroll
            for (U t = 0; t < T; ++t) sum[r][t] = mma(u[t], v[r], sum[r][t]);
    }
}

// Each lane owns 16 columns in four groups, so four lanes still decode
// a whole row. Two lanes share a fifth-bit slice. Each lane loads four
// 16-byte vectors and scales only the four groups that it will emit.
// The LDS row/side XOR spreads adjacent lanes over different banks on
// both store and load. Apply the same XOR to the logical row on each side.
struct Stripe {
    I4 head, top, q[2];

    __device__ __forceinline__ void begin(const B *p, U part) {
        const U half = part/2, side = part%2;
        head = *reinterpret_cast<const I4 *>(p);
        top = *reinterpret_cast<const I4 *>(p + 16 + 16*side);
#pragma unroll
        for (U i = 0; i < 2; ++i)
            q[i] = *reinterpret_cast<const I4 *>(p + 48 + 64*half + 32*i + 16*side);
    }

    __device__ __forceinline__ void emit(Panel (&tile)[2], U tid) const {
        const U half = tid%4/2, side = tid%2;
        const H2 dd = __builtin_bit_cast(H2, int(head[0]));
        const float d = float(dd[0])*WS, dm = float(dd[1])*WS;
        const U u0 = head[1], u1 = head[2], u2 = head[3];
        const U sel = 0x03020100u | (0x04040404u*half);
        const U a = perm((u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u), u0 & 0x3f3f3f3fu, sel);
        const U m = perm(((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u), u1 & 0x3f3f3f3fu, sel);
        const U row = tid/4;
        Unit<Q5_K, 128> w;
#pragma unroll
        for (U g = 0; g < 4; ++g) {
            w.s[g] = both(d * float((a >> (8*g)) & 255u));
            w.c[g] = both(-(dm * float((m >> (8*g)) & 255u)));
        }
        // Only bits 0..3 of each shifted byte are consumed by columns().
        using U4 = U __attribute__((ext_vector_type(4)));
        const I4 bits = __builtin_bit_cast(I4, __builtin_bit_cast(U4, top) >> (4*half));
#pragma unroll
        for (U i = 0; i < 2; ++i) {
            w.top[0] = i ? bits.hi : bits.lo;
#pragma unroll
            for (U b = 0; b < 2; ++b) w.q[b] = i ? q[b].hi : q[b].lo;
#pragma unroll
            for (U g = 0; g < 4; ++g)
                *reinterpret_cast<H8 *>(&tile[half][2*g + side][row ^ (2*half)][8*(i ^ side ^ ((row>>2)&1))]) = w.columns(i, 0, g);
        }
    }
};

// Stream packed activations through two register banks. The only read ahead
// is the next K16 of the same panel. Keep both ends of each group bounded
// in the scheduler to avoid a third live copy of the activation operands.
template<bool Full, bool Swizzle, U T>
__device__ __forceinline__ void stream(const Panel &tile, const H *base, U tok0, U half,
                                       F8 (&sum)[4][T], U count, U tid) {
    const U c = tid%16, hi = tid%32/16;
    auto load = [&](U k, H8 (&u)[T]) {
        const H *p = base + size_t(k)*count*16;
#pragma unroll
        for (U t = 0; t < T; ++t) {
            const U tok = Full ? tok0 + c : min(tok0 + t*16 + c, count - 1);
            const H *at = p + size_t(tok)*16 + 8*hi;
            u[t] = *reinterpret_cast<const H8 *>(at + (Full ? t*256 : 0));
        }
    };
    H8 u[T];
    load(0, u);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (U k = 0; k < 8; ++k) {
        H8 v[4], next[T];
        if (k != 7) load(k+1, next);
#pragma unroll
        for (U r = 0; r < 4; ++r) {
            const U row = Swizzle ? (r*16 + c) ^ (2*half) : r*16 + c;
            const U side = Swizzle ? hi ^ (k%2) ^ ((c>>2)&1) : hi;
            v[r] = *reinterpret_cast<const H8 *>(&tile[k][row][8*side]);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (U r = 0; r < 4; ++r)
#pragma unroll
            for (U t = 0; t < T; ++t) sum[r][t] = mma(u[t], v[r], sum[r][t]);
        __builtin_amdgcn_sched_barrier(0);
        if (k != 7)
#pragma unroll
            for (U t = 0; t < T; ++t) u[t] = next[t];
    }
}

enum class Mode { pair, fold, flow, wide, stripe };

template<Mode M, bool Full, U T = 4>
__device__ __forceinline__ void dense(const B *__restrict__ data, const H *__restrict__ x,
                                      float *__restrict__ out, U rows, U cols, U count, U first) {
    constexpr bool Fold = M == Mode::fold || M == Mode::flow;
    constexpr bool Striped = M == Mode::stripe;
    constexpr bool Wide = M == Mode::wide || Striped;
    constexpr bool Stream = Wide || M == Mode::flow;
    const U tid = threadIdx.x, wave = tid/32, c = tid%16, hi = tid%32/16;
    const U row0 = first + blockIdx.x*64, tok0 = (blockIdx.y*8 + wave)*16*T;
    if (!count || !cols || row0 >= rows) return;
    const U row = Full ? row0 + tid/4 : min(row0 + tid/4, rows - 1);
    constexpr U bytes = block_bytes(Q5_K);
    const B *p = data + row*row_bytes(Q5_K, cols);
    const H *a[T];
#pragma unroll
    for (U t = 0; t < T; ++t) {
        const U tok = tok0 + t*16 + c;
        a[t] = x + size_t(Full ? tok : min(tok, count - 1))*16 + 8*hi;
    }
    __shared__ __align__(16) Panel tile[2];
    F8 sum[4][T] = {};
    auto run = [&](const Panel &bank, U j) {
        if (!Full && tok0 >= count) return;
        if constexpr (Stream) stream<Full, Striped>(bank, x + size_t(j)*count, tok0, (j/128)%2, sum, count, tid);
        else product(bank, a, sum, count, j, tid);
    };
    std::conditional_t<Striped, Stripe, Block<Fold>> w;
    w.begin(p, tid%4);
    if constexpr (!Striped) w.template emit<0>(tile[0], tid);
#pragma unroll 1
    for (U j = 0; j < cols; j += 256, p += bytes) {
        const bool next = j + 256 < cols;
        // A barrier publishes one bank and retires the other. Inactive token
        // waves still produce weights and participate in both barriers.
        if constexpr (Striped) w.emit(tile, tid);
        else if constexpr (Wide) w.template emit<1>(tile[1], tid);
        __syncthreads();
        if constexpr (Fold) w.second(p, tid%4);
        else {
            if constexpr (!Wide) w.template emit<1>(tile[1], tid);
            if (next) w.begin(p + bytes, tid%4);
        }
        run(tile[0], j);
        if constexpr (Fold) w.template emit<1>(tile[1], tid);

        if constexpr (!Wide) __syncthreads();
        if constexpr (Fold) {
            if (next) w.begin(p + bytes, tid%4);
        }
        run(tile[1], j + 128);
        if constexpr (Wide) __syncthreads();
        if constexpr (!Striped) {
            if (next) w.template emit<0>(tile[0], tid);
        }
    }
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U tok = tok0 + t*16 + hi*8 + e;
            if (!Full && tok >= count) continue;
#pragma unroll
            for (U r = 0; r < 4; ++r) {
                const U dst = row0 + r*16 + c;
                const size_t offset = Stream ? size_t(tok)*rows + row0 + c + r*16
                                             : size_t(tok)*rows + dst;
                if (Full || dst < rows) out[offset] = settle(sum[r][t][e]*OUT);
            }
        }
}
} // namespace q5x

#define Q5X_KERNEL(name, mode, full) \
    KERNEL __launch_bounds__(256) void name(const unsigned char *data, const _Float16 *x, float *out, \
                                             U rows, U cols, U count, U first) { \
        q5x::dense<q5x::Mode::mode, full>(data, x, out, rows, cols, count, first); \
    }
#define Q5X_VARIANT(mode) \
    Q5X_KERNEL(q5x_##mode, mode, false) \
    Q5X_KERNEL(q5x_##mode##_full, mode, true)
Q5X_VARIANT(pair)
Q5X_VARIANT(fold)
Q5X_VARIANT(flow)
Q5X_VARIANT(wide)
Q5X_VARIANT(stripe)
#undef Q5X_VARIANT
#undef Q5X_KERNEL
