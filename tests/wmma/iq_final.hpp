// Include after schedule.hip and iq_next.hpp. Ordered FP32 scales and Q8
// fragments are valid with both order_panels and order_rows. No sum reads.
#pragma once
namespace iq_finish {
using namespace tiles;

struct Input { tiles::Fragment x0, x1; };
struct Ready { Input x; Vec d0, d1; };
struct Bank { Vec d[4][8][2]; };
static_assert(sizeof(Bank) == 2048);

__device__ __forceinline__ Input fragments(const Panel* p, U lane) {
    return {p[0].q[lane],p[1].q[lane]};
}

__device__ __forceinline__ Ready load_tile(const Panel* p, U lane, U h) {
    return {fragments(p,lane),p[0].scale[h],p[1].scale[h]};
}

// One active wave per token tile, one lane per scale in a pair of groups.
// Each of the four waves later consumes the same FP32 values. Fetch before
// retiring the old bank, but publish only after all old readers have left.
__device__ __forceinline__ void stage_scales(
    Bank& bank, const Panel* block, U stride, U wave, U lane, U count, U b) {
    const bool active = 16*wave < count;
    float d[4];
    if (active) {
#pragma unroll
        for (U q = 0; q < 4; ++q) {
            const auto& src = block[size_t(wave)*stride + 2*q + lane/16];
            d[q] = reinterpret_cast<const float*>(src.scale)[lane%16];
        }
    }
    if (b) __syncthreads();
    if (active) {
#pragma unroll
        for (U q = 0; q < 4; ++q)
            reinterpret_cast<float*>(bank.d[wave][2*q + lane/16])[lane%16] = d[q];
    }
    __syncthreads();
}

struct Weights { Weight g0, g1, u0, u1; };

// Keep two independent projections in flight. The direct-scale arm bounds
// live integer vectors to three before freeing the first one for up K32+1.
// Each projection restores the lower group before the upper one.
template<U Q, bool Shared>
__device__ __forceinline__ void accumulate(
    const Weights& w, const Input& x, Vec d0, Vec d1, Vec& g, Vec& u) {
    const auto g0 = multiply<Q>(x.x0,w.g0);
    const auto u0 = multiply<Q>(x.x0,w.u0);
    const auto g1 = multiply<Q>(x.x1,w.g1);
    const Vec a = restore<Q>(g,g0,w.g0,d0,Vec{});
    if constexpr (!Shared) __builtin_amdgcn_sched_barrier(0);
    const auto u1 = multiply<Q>(x.x1,w.u1);
    const Vec b = restore<Q>(u,u0,w.u0,d0,Vec{});
    g = restore<Q>(a,g1,w.g1,d1,Vec{});
    u = restore<Q>(b,u1,w.u1,d1,Vec{});
}

template<U Q, bool Shared>
__device__ __forceinline__ void expert(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Panel* __restrict__ x, _Float16* __restrict__ out, U k, U rows, U n,
    const uint3* __restrict__ desc) {
    static_assert(Q == 10 || Q == 12);
    const U ix = blockIdx.y;
    const uint3 run = desc[ix];
    if (!run.z) return; // Uniform across the CTA.
    const U tid = threadIdx.x, wave = tid/32, lane = tid%32, h = lane/16;
    const U row = 64*blockIdx.x + 16*wave + lane%16;
    const size_t base = (size_t(run.x)*rows + row)*(k/256)*schedule::span<Q>;
    const U stride = k/32;
    const Panel* panel = x + size_t(schedule::stripe(run,ix))*stride;
    const U last = min(3u,(run.z-1)/16);

    constexpr U N = Q == 10 ? 256 : 512;
    __shared__ U grid[N];
    __shared__ Pair signs[N/2];
#pragma unroll
    for (U i = 0; i < N/2; i += 128)
        signs[i+tid] = iq_next::selectors<Q>(i+tid);
#pragma unroll
    for (U i = 0; i < N; i += 128)
        grid[i+tid] = iq_next::magnitude<Q>(i+tid);
    Bank* scales = nullptr;
    if constexpr (Shared) {
        __shared__ Bank bank;
        scales = &bank;
    } else {
        __syncthreads();
    }
    // The shared arm publishes the dictionaries with its first scale bank.
    Vec sum[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < k/256; ++b) {
        const size_t pos = base + size_t(b)*schedule::span<Q>;
        const auto hg = iq_next::begin<Q>(gate+pos), hu = iq_next::begin<Q>(up+pos);
        const Panel* block = panel + 8*b;
        if constexpr (Shared) stage_scales(*scales,block,stride,wave,lane,run.z,b);
#pragma unroll 1
        for (U q = 0; q < 4; ++q) {
            const Panel* first = block + 2*q;
            const auto sg = iq_next::load<Q>(gate+pos,q), su = iq_next::load<Q>(up+pos,q);
            Input pending[4];
            Ready ready;
            if constexpr (Shared) {
                // The four active K64 inputs cost at most 32 VGPRs per lane.
                // Issue their loads with the packed indices and signs, before
                // the dependent dictionary accesses and WMMA instructions.
#pragma unroll
                for (U t = 0; t < 4; ++t)
                    if (16*t < run.z) pending[t] = fragments(first+size_t(t)*stride,lane);
            } else {
                // Start at the last nonempty tile. Subsequent prefetches are
                // always valid, including a descriptor with just one token.
                ready = load_tile(first+size_t(last)*stride,lane,h);
            }
            __builtin_amdgcn_sched_barrier(0);
            Weights w;
            w.g0 = iq_next::decode<Q,0,true>(hg,sg,q,h,grid,signs);
            w.g1 = iq_next::decode<Q,1,true>(hg,sg,q,h,grid,signs);
            if constexpr (Shared) __builtin_amdgcn_sched_barrier(0);
            w.u0 = iq_next::decode<Q,0,true>(hu,su,q,h,grid,signs);
            w.u1 = iq_next::decode<Q,1,true>(hu,su,q,h,grid,signs);
#pragma unroll
            for (int t = 3; t >= 0; --t) {
                if (16*t >= run.z) continue;
                if constexpr (Shared) {
                    __builtin_amdgcn_sched_barrier(0);
                    const Vec d0 = scales->d[t][2*q][h];
                    const Vec d1 = scales->d[t][2*q+1][h];
                    accumulate<Q,true>(w,pending[t],d0,d1,sum[0][t],sum[1][t]);
                } else {
                    const Ready use = ready;
                    if (t) ready = load_tile(first+size_t(t-1)*stride,lane,h);
                    __builtin_amdgcn_sched_barrier(0);
                    accumulate<Q,false>(w,use.x,use.d0,use.d1,sum[0][t],sum[1][t]);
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
            const float v = g*(sum[1][t][e]*p16::XS)/(1.f + expf(-g));
            out[size_t(run.y+idx)*64] = p16::settle(_Float16(v));
        }
}
}

#define IQ_FINISH(q,label,shared) \
KERNEL __launch_bounds__(128) void iq_##label##_##q( \
    const unsigned char* gate, const unsigned char* up, const tiles::Panel* x, _Float16* out, \
    U k, U rows, U n, const uint3* desc, U /*prior*/) { \
    iq_finish::expert<q,shared>(gate,up,x,out,k,rows,n,desc); \
}
IQ_FINISH(10,final,true)
IQ_FINISH(12,final,true)
IQ_FINISH(10,alt,false)
IQ_FINISH(12,alt,false)
#undef IQ_FINISH
