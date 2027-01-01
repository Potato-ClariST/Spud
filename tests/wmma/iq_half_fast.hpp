// Isolated FP16 IQ3. Include after the production p16 decoders.
#pragma once

namespace iq_half_fast {
using namespace p16;
using p16::H;
using U2 = U __attribute__((ext_vector_type(2)));
using U4 = U __attribute__((ext_vector_type(4)));

// GGUF superblocks advance 98 or 110 bytes. Copy from byte addresses, never
// dereference a vector pointer with an assumed 8- or 16-byte alignment.
template<class V>
__device__ __forceinline__ V read_bytes(const void* p) {
    V v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

struct Head {
    float d;
    U2 high;
    U scales;
};
struct Quarter {
    U4 index;
    U2 bits;
};
template<U Q>
__device__ __forceinline__ Head header(const B* p) {
    Head b = {};
    b.d = float(read_bytes<H>(p));
    if constexpr (Q == 12) {
        b.high = read_bytes<U2>(p + 66);
        b.scales = read_bytes<U>(p + 106);
    }
    return b;
}
template<U Q>
__device__ __forceinline__ Quarter load(const B* p, U q) {
    return {read_bytes<U4>(p + 2 + 16*q), read_bytes<U2>(p + (Q == 10 ? 66 : 74) + 8*q)};
}

// Cache only the exact, scale-independent terms of p16::signs. One entry
// is four positive FP16 magnitudes. Each sign entry is four packed H2 masks.
struct alignas(8) Magnitudes { H2 lo, hi; };
__device__ __forceinline__ Magnitudes magnitudes(U code) {
    H2 v[2];
    p16::byte_pairs(code,v);
    return {v[0] - H2{1024,1024}, v[1] - H2{1024,1024}};
}
__device__ __forceinline__ U4 sign_masks(U sign) {
    const U bits = (sign & 255u) * 0x8001u;
    return U4{(bits << 15) & 0x80008000u, (bits << 13) & 0x80008000u,
              (bits << 11) & 0x80008000u, (bits <<  9) & 0x80008000u};
}
__device__ __forceinline__ H8 apply(Magnitudes a, Magnitudes b, U4 flip, U scale) {
    // Keep the sign on the rounded FP16 scale, exactly as in p16::signs.
    const H2 out[4] = {
        a.lo * __builtin_bit_cast(H2,scale ^ flip[0]),
        a.hi * __builtin_bit_cast(H2,scale ^ flip[1]),
        b.lo * __builtin_bit_cast(H2,scale ^ flip[2]),
        b.hi * __builtin_bit_cast(H2,scale ^ flip[3])
    };
    return __builtin_bit_cast(H8,out);
}

// One K32 group supplies two consecutive K16 WMMA operands. Constant Z
// selects the lower or upper eight bytes of the K64 index vector.
template<U Q, U Z>
__device__ __forceinline__ void expand(const Head& head, const Quarter& part, U q, U hi,
    const Magnitudes* grid, const U4* masks, H8 (&dst)[4]) {
    const U ids = p16::perm(part.index[2*Z+1],part.index[2*Z],0x05040100u + hi*0x02020202u);
    const U bits = part.bits[Z];
    float d;
    U upper = 0;
    if constexpr (Q == 10) {
        d = head.d*(float(bits >> 28) + .5f)*.5f;
    } else {
        d = head.d*float(1u + 2u*((head.scales >> (8*q + 4*Z)) & 15u));
        upper = p16::perm(head.high[1],head.high[0],0x0100u + q*0x0202u) >> (8*Z + 2*hi);
    }
    const U scale = __builtin_bit_cast(U,p16::both(d*WS));
#pragma unroll
    for (U u = 0; u < 2; ++u) {
        U a = (ids >> (16*u)) & 255u, b = (ids >> (16*u+8)) & 255u, s;
        if constexpr (Q == 10) {
            s = (bits >> (7*(hi + 2*u))) & 127u;
        } else {
            const U top = upper >> (4*u);
            a |= (top & 1u) << 8;
            b |= (top & 2u) << 7;
            s = (bits >> (8*(hi + 2*u))) & 255u;
        }
        dst[2*Z+u] = apply(grid[a],grid[b],masks[s],scale);
    }
}

__device__ __forceinline__ void gather(const H* x, H8 (&u)[4]) {
#pragma unroll
    for (U k = 0; k < 4; ++k) u[k] = read_bytes<H8>(x + 16*k);
}
__device__ __forceinline__ void product(const H8 (&u)[4], const H8 (&w)[2][4], F8& gate, F8& up) {
#pragma unroll
    for (U k = 0; k < 4; ++k) {
        gate = p16::mma(u[k],w[0][k],gate);
        up = p16::mma(u[k],w[1][k],up);
    }
}

template<U Q>
__device__ __forceinline__ void run_gate_up(
    const B* __restrict__ gate, const B* __restrict__ up,
    const H* __restrict__ x, H* __restrict__ out, U cols, U rows, U n, U tokens,
    const uint3* __restrict__ tiles, const U* __restrict__ pairs) {
    static_assert((Q == 10 || Q == 12) && PAIR_SPAN == 64);
    using W = Any<Q>;
    const uint3 run = tiles[blockIdx.y];
    if (!run.z) return; // uniform before the single table publication
    const U tid = threadIdx.x, hi = (tid%32)/16, c = tid%16;
    const U row = 64*blockIdx.x + 16*(tid/32) + c;
    const size_t base = (size_t(run.x)*rows + row)*W::row_bytes(cols);
    const H* a[4];
#pragma unroll
    for (U t = 0; t < 4; ++t) {
        const U token = pairs[run.y + min(16*t + c,run.z-1)] >> 8;
        a[t] = x + size_t(token)*PAIR_SPAN + 8*hi;
    }

    constexpr U N = Q == 10 ? 256 : 512;
    __shared__ Magnitudes grid[N];
    __shared__ U4 masks[N/2];
#pragma unroll
    for (U j = 0; j < N; j += 128) {
        const U i = tid + j;
        if constexpr (Q == 10) grid[i] = magnitudes(iq3xxs_grid[i]);
        else grid[i] = magnitudes(iq3s_grid[i]);
    }
#pragma unroll
    for (U j = 0; j < N/2; j += 128) {
        const U i = tid + j;
        if constexpr (Q == 10) masks[i] = sign_masks(ksigns_iq2xs[i]);
        else masks[i] = sign_masks(i);
    }
    __syncthreads();

    F8 sum[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < cols/256; ++b) {
        const size_t at = base + size_t(b)*W::SUPER;
        const Head left = header<Q>(gate + at), right = header<Q>(up + at);
#pragma unroll 1
        for (U q = 0; q < 4; ++q) {
            const size_t step = size_t(4*b + q)*tokens*PAIR_SPAN;
            const Quarter g = load<Q>(gate + at,q), u = load<Q>(up + at,q);
            // Issue the always-active tile alongside the two compressed reads.
            H8 first[4], w[2][4];
            gather(a[0] + step,first);
            __builtin_amdgcn_sched_barrier(0);
            expand<Q,0>(left,g,q,hi,grid,masks,w[0]);
            expand<Q,1>(left,g,q,hi,grid,masks,w[0]);
            __builtin_amdgcn_sched_barrier(0);
            expand<Q,0>(right,u,q,hi,grid,masks,w[1]);
            expand<Q,1>(right,u,q,hi,grid,masks,w[1]);
            product(first,w,sum[0][0],sum[1][0]);
#pragma unroll
            for (U t = 1; t < 4; ++t) {
                __builtin_amdgcn_sched_barrier(0);
                if (16*t >= run.z) continue;
                H8 more[4];
                gather(a[t] + step,more);
                product(more,w,sum[0][t],sum[1][t]);
            }
        }
    }

    out += size_t(row/PAIR_SPAN)*n*PAIR_SPAN + row%PAIR_SPAN;
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U p = t*16 + hi*8 + e;
            const float g = sum[0][t][e]*OUT;
            const float v = g*(sum[1][t][e]*(OUT*XS))/(1.f + expf(-g));
            if (p < run.z) out[size_t(run.y+p)*PAIR_SPAN] = settle(H(v));
        }
}
}

#define IQ_HALF_FAST(q) \
KERNEL __launch_bounds__(128) void fp_fast_##q( \
    const unsigned char* gate, const unsigned char* up, const _Float16* x, _Float16* out, \
    U cols, U rows, U n, U tokens, const uint3* tiles, const U* pairs) { \
    iq_half_fast::run_gate_up<q>(gate,up,x,out,cols,rows,n,tokens,tiles,pairs); \
}
IQ_HALF_FAST(10)
IQ_HALF_FAST(12)
#undef IQ_HALF_FAST
