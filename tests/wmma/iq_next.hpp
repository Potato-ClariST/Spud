// Experimental IQ3 gate/up. Include after schedule.hip, retain order_panels' ABI.
#pragma once

namespace iq_next {
using namespace tiles;

struct Head {
    float d;
    Pair high;
    U scale;
};
struct Slice {
    int indices __attribute__((vector_size(16)));
    Pair bits;
};

template<U Q>
__device__ __forceinline__ Head begin(const Byte* p) {
    static_assert(Q == 10 || Q == 12);
    Head b = {};
    b.d = p16::half_at(p);
    if constexpr (Q == 12) {
        b.high = load8(p + 66);
        b.scale = *reinterpret_cast<const p16::Word*>(p + 106);
    }
    return b;
}

template<U Q>
__device__ __forceinline__ Slice load(const Byte* p, U q) {
    // Contiguous pairs of K32 groups. GGUF IQ3 strides (98/110) are 2-aligned.
    Slice a;
    __builtin_memcpy(&a.indices, p + 2 + 16*q, sizeof(a.indices));
    a.bits = load8(p + (Q == 10 ? 66 : 74) + 8*q);
    return a;
}

__device__ __forceinline__ U parity(U s) {
    return s | (U(__builtin_popcount(s) & 1) << 7);
}

template<U Q>
__device__ __forceinline__ U magnitude(U i) {
    if constexpr (Q == 10) return iq3xxs_grid[i];
    else return iq3s_grid[i];
}

__device__ __forceinline__ U select4(U mask) {
    return 0x03020100u | (((mask & 15u) * 0x00810204u) & 0x04040404u);
}
template<U Q>
__device__ __forceinline__ Pair selectors(U s) {
    if constexpr (Q == 10) s = parity(s);
    return Pair{int(select4(s)), int(select4(s >> 4))};
}

// Static group index keeps both index words and both metadata fields in VGPRs.
template<U Q, U Z, bool Cached>
__device__ __forceinline__ Weight decode(const Head& b, const Slice& a, U q, U h,
                                          const U* lut, const Pair* signs) {
    const U sign = a.bits[Z];
    const U idx = p16::perm(U(a.indices[2*Z+1]), U(a.indices[2*Z]), 0x05040100u + h*0x02020202u);
    U top = 0;
    Weight w = {};
    if constexpr (Q == 10) {
        w.d0 = b.d * (float(sign >> 28) + .5f) * .5f;
    } else {
        w.d0 = b.d * float(1 + 2*((b.scale >> (8*q + 4*Z)) & 15u));
        top = p16::perm(b.high[1], b.high[0], 0x0100u + 0x0202u*q) >> (8*Z + 2*h);
    }
#pragma unroll
    for (U u = 0; u < 2; ++u) {
        U i = (idx >> (16*u)) & 255u, j = (idx >> (16*u+8)) & 255u, s;
        if constexpr (Q == 10) {
            s = (sign >> (7*(h+2*u))) & 127u;
        } else {
            const U hi = top >> (4*u);
            i |= (hi & 1u) << 8;
            j |= (hi & 2u) << 7;
            s = (sign >> (8*(h+2*u))) & 255u;
        }
        U x = Cached ? lut[i] : magnitude<Q>(i);
        U y = Cached ? lut[j] : magnitude<Q>(j);
        const Pair sel = Cached ? signs[s] : selectors<Q>(s);
        // Every grid byte is positive. Each subtraction borrows from the
        // following byte, so 1 in each higher byte cancels those borrows.
        Pair vals = {int(p16::perm(0x01010100u - x, x, sel[0])),
                     int(p16::perm(0x01010100u - y, y, sel[1]))};
        if (u == 0) w.lo = vals;
        else w.hi = vals;
    }
    return w;
}

template<U Q, bool Cached>
__device__ __forceinline__ void expert(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Panel* __restrict__ x, _Float16* __restrict__ out,
    U k, U rows, U n, const uint3* __restrict__ desc) {
    const U ix = blockIdx.y;
    const uint3 run = desc[ix];
    if (!run.z) return;
    const U lane = threadIdx.x%32, h = lane/16;
    const U row = 64*blockIdx.x + 16*(threadIdx.x/32) + lane%16;
    const size_t r = size_t(run.x)*rows + row;
    const auto* panel = x + size_t(schedule::stripe(run,ix)) * (k/32);
    const Byte* weight[2] = {gate,up};
    const U* lut = nullptr;
    const Pair* signs = nullptr;
    // Optional shared tables of magnitudes and byte permutation selectors.
    // One CTA-wide initialization and barrier for all K groups and both inputs.
    if constexpr (Cached) {
        constexpr U N = Q == 10 ? 256 : 512;
        __shared__ U table[N];
        __shared__ Pair perm[N/2];
#pragma unroll
        for (U i = 0; i < N/2; i += 128)
            perm[i + threadIdx.x] = selectors<Q>(i + threadIdx.x);
        signs = perm;
#pragma unroll
        for (U i = 0; i < N; i += 128)
            table[i + threadIdx.x] = magnitude<Q>(i + threadIdx.x);
        __syncthreads();
        lut = table;
    }

    Vec sum[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < k/256; ++b) {
        const size_t pos = (r*(k/256) + b)*schedule::span<Q>;
        const Head head[2] = {begin<Q>(gate+pos),begin<Q>(up+pos)};
#pragma unroll 1
        for (U q = 0; q < 4; ++q) {
            const U j = b*8 + q*2;
            Weight w[2][2];
#pragma unroll
            for (U m = 0; m < 2; ++m) {
                const auto slice = load<Q>(weight[m]+pos,q);
                w[m][0] = decode<Q,0,Cached>(head[m],slice,q,h,lut,signs);
                w[m][1] = decode<Q,1,Cached>(head[m],slice,q,h,lut,signs);
            }
            // Keep the unconditional t=0 tile last. This shortens the live
            // ranges of its dot products across the three optional tiles.
            // Each token still accumulates K32 groups in increasing order.
#pragma unroll
            for (int t = 3; t >= 0; --t) {
                __builtin_amdgcn_sched_barrier(0);
                if (16*t >= run.z) continue;
                const Panel& a = panel[size_t(t)*(k/32)+j];
                const Panel& d = panel[size_t(t)*(k/32)+j+1];
                const auto x0 = a.q[lane], x1 = d.q[lane];
#pragma unroll
                for (U m = 0; m < 2; ++m) {
                    const auto z0 = multiply<Q>(x0,w[m][0]);
                    const auto z1 = multiply<Q>(x1,w[m][1]);
                    Vec v = restore<Q>(sum[m][t],z0,w[m][0],a.scale[h],Vec{});
                    sum[m][t] = restore<Q>(v,z1,w[m][1],d.scale[h],Vec{});
                }
            }
        }
    }
    out += size_t(row/64)*n*64 + row%64;
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U idx = t*16 + 8*h + e;
            if (idx >= run.z) continue;
            const float g = sum[0][t][e];
            const float value = g*(sum[1][t][e]*p16::XS)/(1.f+expf(-g));
            out[size_t(run.y+idx)*64] = p16::settle(_Float16(value));
        }
}
}

#define IQ_NEXT(q,label,cached) \
KERNEL __launch_bounds__(128) void iq_##label##_##q( \
    const unsigned char* gate, const unsigned char* up, const tiles::Panel* x, _Float16* out, \
    U k, U rows, U n, const uint3* desc, U /*prior*/) { \
    iq_next::expert<q,cached>(gate,up,x,out,k,rows,n,desc); \
}
IQ_NEXT(10,wide,false)
IQ_NEXT(12,wide,false)
IQ_NEXT(10,lut,true)
IQ_NEXT(12,lut,true)
#undef IQ_NEXT
