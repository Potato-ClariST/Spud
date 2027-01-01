// Include after challenge.hip. Direct compact K128 gather with Wave32 scales.
#pragma once

namespace iq_input_extra {
using namespace tiles;
using Row = compact::Row;
using Input = iq_finish::Input;
using Weights = iq_finish::Weights;
static_assert(sizeof(Row) == 2176 && sizeof(p16::H2) == sizeof(U));

// Adjacent lanes read one token's four K32 scales as two intact half pairs.
// The two 16-lane subgroups own tokens 0..7 and 8..15 respectively.
__device__ __forceinline__ U read_steps(const Row* r, U j, U which) {
    U word;
    __builtin_memcpy(&word, r->d + j + 2*which, sizeof(word));
    return word;
}

__device__ __forceinline__ Input gather(const Row* r, U j, U h) {
    return {r->q[j][h],r->q[j+1][h]};
}

template<U Q>
__device__ __forceinline__ Weights expand(
    const iq_next::Head& gh, const iq_next::Head& uh,
    const iq_next::Slice& gs, const iq_next::Slice& us,
    U q, U h, const U* grid, const Pair* signs) {
    const auto g = iq_input::expand<Q>(gh,gs,q,h,grid,signs);
    const auto u = iq_input::expand<Q>(uh,us,q,h,grid,signs);
    return {g.first,g.second,u.first,u.second};
}

template<U Q, U Which>
__device__ __forceinline__ void apply_pair(
    const Weights& w, const Input& a, U packed, Vec& g, Vec& u) {
    // One subgroup broadcast moves both scales. Convert only after the
    // shuffle and reuse the exact same FP32 vectors for gate and up.
    Vec d0, d1;
#pragma unroll
    for (U e = 0; e < 8; ++e) {
        const U word = __shfl(packed, int(2*e+Which), 16);
        const auto ds = __builtin_bit_cast(p16::H2,word);
        d0[e] = float(ds[0]);
        d1[e] = float(ds[1]);
    }
    // Keep the two integer dot products and FP32 restores in K order.
    iq_finish::accumulate<Q,false>(w,a,d0,d1,g,u);
}

template<U Q>
__device__ __forceinline__ void expert(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Row* __restrict__ src, _Float16* __restrict__ out,
    U k, U rows, U n, const uint3* __restrict__ desc, const U* __restrict__ pairs) {
    static_assert(Q == 10 || Q == 12);
    const auto run = desc[blockIdx.y];
    if (!run.z || k != 2048 || rows != 512) return;
    const U tid = threadIdx.x, lane = tid%32, c = lane%16, h = lane/16;
    const U row = 64*blockIdx.x + 16*(tid/32) + c;
    const size_t base = (size_t(run.x)*rows + row)*8*schedule::span<Q>;
    const Row* code[4];
    const Row* scale[4];
#pragma unroll
    for (U t = 0; t < 4; ++t) {
        const U id = pairs[run.y + min(16*t+c,run.z-1)] >> 8;
        code[t] = src + id;
        // Lower 16 lanes already have all IDs, including the masked tail.
        scale[t] = src + __shfl(id,int(lane/2),32);
    }

    // Only the IQ dictionaries require LDS and a single publication.
    constexpr U N = Q == 10 ? 256 : 512;
    __shared__ U grid[N];
    __shared__ Pair signs[N/2];
#pragma unroll
    for (U i = 0; i < N/2; i += 128)
        signs[tid+i] = iq_next::selectors<Q>(tid+i);
#pragma unroll
    for (U i = 0; i < N; i += 128)
        grid[tid+i] = iq_next::magnitude<Q>(tid+i);
    __syncthreads();

    Vec sum[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < 8; ++b) {
        const size_t pos = base + size_t(b)*schedule::span<Q>;
        const auto gh = iq_next::begin<Q>(gate+pos);
        const auto uh = iq_next::begin<Q>(up+pos);
#pragma unroll 1
        for (U q = 0; q < 4; q += 2) {
            const U j = 8*b + 2*q;
            const auto gs0 = iq_next::load<Q>(gate+pos,q);
            const auto us0 = iq_next::load<Q>(up+pos,q);
            const auto gs1 = iq_next::load<Q>(gate+pos,q+1);
            const auto us1 = iq_next::load<Q>(up+pos,q+1);
            // The two lane halves cover a contiguous 128-byte code span
            // per token. Start the guaranteed first stripe and issue the
            // independent scale reads before decoding the four groups.
            Input lo = gather(code[0],j,h);
            Input hi = gather(code[0],j+2,h);
            U words[4] = {};
#pragma unroll
            for (U t = 0; t < 4; ++t)
                if (16*t < run.z) words[t] = read_steps(scale[t],j,lane&1u);
            __builtin_amdgcn_sched_barrier(0);
            const auto first = expand<Q>(gh,uh,gs0,us0,q,h,grid,signs);
            __builtin_amdgcn_sched_barrier(0);
            const auto second = expand<Q>(gh,uh,gs1,us1,q+1,h,grid,signs);
#pragma unroll
            for (U t = 0; t < 4; ++t) {
                if (16*t >= run.z) continue;
                // Predicate is wave-uniform. Every shuffle has 16 live
                // lanes even when only one token survives the output mask.
                const bool ahead = t < 3 && 16*(t+1) < run.z;
                const Input a = lo;
                if (ahead) lo = gather(code[t+1],j,h);
                __builtin_amdgcn_sched_barrier(0);
                apply_pair<Q,0>(first,a,words[t],sum[0][t],sum[1][t]);
                const Input d = hi;
                if (ahead) hi = gather(code[t+1],j+2,h);
                __builtin_amdgcn_sched_barrier(0);
                apply_pair<Q,1>(second,d,words[t],sum[0][t],sum[1][t]);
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
            const float v = g*(sum[1][t][e]*p16::XS)/(1.f + expf(-g));
            out[size_t(run.y+idx)*64] = p16::settle(_Float16(v));
        }
}
}

#define EXTRA_IQ_INPUT(q) \
KERNEL __launch_bounds__(128) void input_extra_##q( \
    const unsigned char* gate, const unsigned char* up, const compact::Row* src, _Float16* out, \
    U k, U rows, U n, U /*tokens*/, const uint3* desc, const U* pairs) { \
    iq_input_extra::expert<q>(gate,up,src,out,k,rows,n,desc,pairs); \
}
EXTRA_IQ_INPUT(10)
EXTRA_IQ_INPUT(12)
#undef EXTRA_IQ_INPUT
