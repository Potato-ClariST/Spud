// L0 only. Requires schedule.hip, iq_next.hpp and compact::Row.
// Route directly from pack_rows. No ordered scratch or inter-block dependency.
#pragma once

namespace iq_input {
using namespace tiles;
using Row = compact::Row;
static_assert(sizeof(Row) == 2176 && sizeof(tiles::Fragment) == 16);

// A scale group is 64 tokens, in eight aligned vectors of eight floats.
// Store adjacent lane halves in opposite 16-bank halves. The producer
// that writes g selects the same stripe permutation as the consumer.
template<bool Rolling>
struct Steps {
    Vec scale[Rolling ? 16 : 64][8];
};

template<bool Rolling>
__device__ __forceinline__ void stage(
    Steps<Rolling>& dst, const Row* src, U wave, U h, U c, U b) {
    // One wave owns a 16-token stripe. Both lane halves read the same
    // token, each taking a different contiguous half of its scale chunk.
    constexpr U Count = Rolling ? 4 : 8;
    using Four = _Float16 __attribute__((ext_vector_type(4)));
    using Chunk = std::conditional_t<Rolling,Four,p16::H8>;
    constexpr U Chunks = Rolling ? 1 : 4;
#pragma unroll
    for (U i = 0; i < Chunks; ++i) {
        const U group = Rolling ? 8*b + 4*h : 16*i + 8*h;
        const U slot = Rolling ? (group & 15u) : group;
        Chunk d;
        __builtin_memcpy(&d, src->d + group, sizeof(d));
#pragma unroll
        for (U j = 0; j < Count; ++j)
            reinterpret_cast<float*>(dst.scale[slot+j])[16*(wave^h)+c] = float(d[j]);
    }
}

struct Input {
    tiles::Fragment first, second;
};
__device__ __forceinline__ Input gather(const Row* row, U group, U h) {
    return {row->q[group][h], row->q[group+1][h]};
}

struct Projection {
    Weight first, second;
};
template<U Q>
__device__ __forceinline__ Projection expand(
    const iq_next::Head& head, const iq_next::Slice& slice,
    U q, U h, const U* lut, const Pair* signs) {
    return {
        iq_next::decode<Q,0,true>(head,slice,q,h,lut,signs),
        iq_next::decode<Q,1,true>(head,slice,q,h,lut,signs)
    };
}

template<U Q>
__device__ __forceinline__ Vec apply(
    const Input& x, const Projection& w, Vec d0, Vec d1, Vec prior) {
    // Same integer dots and two successive FP32 restores as iq_lut.
    // Do not contract across groups or multiply the two scales first.
    const auto z0 = multiply<Q>(x.first,w.first);
    const auto z1 = multiply<Q>(x.second,w.second);
    const Vec v = restore<Q>(prior,z0,w.first,d0,Vec{});
    return restore<Q>(v,z1,w.second,d1,Vec{});
}

template<U Q, bool Rolling>
__device__ __forceinline__ void run(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Row* __restrict__ src, _Float16* __restrict__ out,
    U k, U rows, U n, const uint3* __restrict__ desc, const U* __restrict__ pairs) {
    static_assert(Q == 10 || Q == 12);
    const uint3 run = desc[blockIdx.y];
    if (!run.z || k != 2048 || rows != 512) return;
    const U tid = threadIdx.x, wave = tid/32, h = (tid/16)&1u, c = tid%16;
    const U row = 64*blockIdx.x + 16*wave + c;
    const size_t base = (size_t(run.x)*rows + row)*8*schedule::span<Q>;
    const Row* input[4];
    const Row* producer = nullptr;
#pragma unroll
    for (U t = 0; t < 4; ++t) {
        const U id = pairs[run.y + min(16*t+c,run.z-1)] >> 8;
        input[t] = src + id;
        if (wave == t) producer = input[t];
    }

    constexpr U N = Q == 10 ? 256 : 512;
    __shared__ Steps<Rolling> steps;
    __shared__ U lut[N];
    __shared__ Pair signs[N/2];
    // Even an inactive producer wave consumes every live stripe for its
    // own 16 output rows. No wave leaves before a block-wide barrier.
    if (16*wave < run.z) stage<Rolling>(steps,producer,wave,h,c,0);
#pragma unroll
    for (U j = 0; j < N/2; j += 128)
        signs[tid+j] = iq_next::selectors<Q>(tid+j);
#pragma unroll
    for (U j = 0; j < N; j += 128)
        lut[tid+j] = iq_next::magnitude<Q>(tid+j);
    __syncthreads();

    Vec sum[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < 8; ++b) {
        const size_t pos = base + size_t(b)*schedule::span<Q>;
        const auto ghead = iq_next::begin<Q>(gate + pos);
        const auto uhead = iq_next::begin<Q>(up + pos);
        if constexpr (Rolling) {
            // b+1 writes the other bank. All b-1 reads completed before
            // the barrier at the end of b-1, including on short stripes.
            if (b < 7 && 16*wave < run.z)
                stage<true>(steps,producer,wave,h,c,b+1);
        }
#pragma unroll 1
        for (U q = 0; q < 4; ++q) {
            const U j = 8*b + 2*q;
            const U slot = Rolling ? (j & 15u) : j;
            const U flip = Rolling ? (q >> 1) : (b & 1u);
            const auto gs = iq_next::load<Q>(gate + pos,q);
            const auto us = iq_next::load<Q>(up + pos,q);
            // The first stripe is always present. Start its scattered
            // reads alongside the two compressed weight reads.
            Input current = gather(input[0],j,h);
            __builtin_amdgcn_sched_barrier(0);
            const auto left = expand<Q>(ghead,gs,q,h,lut,signs);
            __builtin_amdgcn_sched_barrier(0);
            const auto right = expand<Q>(uhead,us,q,h,lut,signs);
#pragma unroll
            for (U t = 0; t < 4; ++t) {
                if (16*t >= run.z) continue;
                const U stripe = 2*(t^flip)+h;
                const Vec d0 = steps.scale[slot][stripe];
                const Vec d1 = steps.scale[slot+1][stripe];
                // Issue the next stripe before doing either projection.
                // Each live stripe contains two K32 fragments per lane.
                Input next = {};
                if (t < 3 && 16*(t+1) < run.z)
                    next = gather(input[t+1],j,h);
                __builtin_amdgcn_sched_barrier(0);
                sum[0][t] = apply<Q>(current,left,d0,d1,sum[0][t]);
                sum[1][t] = apply<Q>(current,right,d0,d1,sum[1][t]);
                current = next;
            }
        }
        if constexpr (Rolling) {
            if (b < 7) __syncthreads();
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

#define INPUT_IQ(label,q,rolling) \
KERNEL __launch_bounds__(128) void input_##label##_##q( \
    const unsigned char* gate, const unsigned char* up, const compact::Row* src, _Float16* out, \
    U k, U rows, U n, U /*tokens*/, const uint3* desc, const U* pairs) { \
    iq_input::run<q,rolling>(gate,up,src,out,k,rows,n,desc,pairs); \
}
INPUT_IQ(fast,10,false)
INPUT_IQ(fast,12,false)
INPUT_IQ(alt,10,true)
INPUT_IQ(alt,12,true)
#undef INPUT_IQ
