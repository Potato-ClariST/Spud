// L0 only. Reuse V5's compact K32 input, IQ tables, GGUF decode, WMMA and
// restoration order. The driver always loads its controls from linked/.
#include "quants.hip"
#pragma clang fp contract(on)

namespace balanced {
using namespace tiles;
using iq_direct_v5::Row;
using iq_direct_v5::Input;

template<U Q, U Panels>
struct Cache {
    // Two Vec per active panel. 4/8/16 KiB for 16/32/64 pairs.
    Vec steps[64][2*Panels];
    static constexpr U N = Q == 10 ? 256 : 512;
    U grid[N];
    Pair signs[N/2];
};

template<U Q, U Panels, U Waves, U Max>
__device__ __forceinline__ void run(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Row* __restrict__ src, _Float16* __restrict__ out, U n,
    uint3 desc, const U* __restrict__ pairs, Cache<Q,Max>& cache) {
    static_assert(Panels == 1 || Panels == 2 || Panels == 4);
    static_assert(Panels <= Max && Waves % Panels == 0);
    const U tid = threadIdx.x, wave = tid/32, h = (tid/16)&1u, c = tid%16;
    const U row = 16*(Waves*blockIdx.x + wave) + c;
    const size_t base = (size_t(desc.x)*512 + row)*8*schedule::span<Q>;
    const Row* input[Panels];
#pragma unroll
    for (U t = 0; t < Panels; ++t) {
        // Tail lanes duplicate the last real pair. Only live rows are stored.
        const U id = pairs[desc.y + min(16*t+c,desc.z-1)] >> 8;
        input[t] = src + id;
    }

    // Share scale loads across all waves even for one live panel. Each
    // producer converts its disjoint groups once, before the single barrier.
    const Row* producer = input[wave % Panels];
#pragma unroll
    for (U i = 0; i < 4; i += Waves/Panels) {
        const U group = 16*(i+wave/Panels)+8*h;
        p16::H8 d;
        __builtin_memcpy(&d, producer->d + group, sizeof(d));
        const U panel = (wave % Panels) ^ (Panels > 1 ? h : 0);
#pragma unroll
        for (U j = 0; j < 8; ++j)
            reinterpret_cast<float*>(cache.steps[group+j])[16*panel+c] = float(d[j]);
    }
#pragma unroll
    for (U i = 0; i < cache.N/2; i += 32*Waves)
        cache.signs[tid+i] = iq_next::selectors<Q>(tid+i);
#pragma unroll
    for (U i = 0; i < cache.N; i += 32*Waves)
        cache.grid[tid+i] = iq_next::magnitude<Q>(tid+i);
    __syncthreads();

    // Prefetch both K64 slices on short runs. Long runs retain K64 to
    // limit the live set while four gate/up sums are in flight.
    constexpr U Width = Panels <= 2 ? 2 : 1;
    Vec sum[2][Panels] = {};
#pragma unroll 1
    for (U b = 0; b < 8; ++b) {
        const size_t pos = base + size_t(b)*schedule::span<Q>;
        const auto gh = iq_next::begin<Q>(gate + pos);
        const auto uh = iq_next::begin<Q>(up + pos);
#pragma unroll 1
        for (U q = 0; q < 4; q += Width) {
            iq_next::Slice gs[Width], us[Width];
            Input first[Width];
#pragma unroll
            for (U i = 0; i < Width; ++i) {
                gs[i] = iq_next::load<Q>(gate + pos, q+i);
                us[i] = iq_next::load<Q>(up + pos, q+i);
                first[i] = iq_direct_v5::gather(input[0], 8*b+2*(q+i), h);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (U i = 0; i < Width; ++i) {
                const U group = 8*b+2*(q+i);
                const auto left = iq_direct_v5::expand<Q>(gh,gs[i],q+i,h,cache.grid,cache.signs);
                __builtin_amdgcn_sched_barrier(0);
                const auto right = iq_direct_v5::expand<Q>(uh,us[i],q+i,h,cache.grid,cache.signs);
                Input current = first[i];
#pragma unroll
                for (U t = 0; t < Panels; ++t) {
                    const U stripe = 2*(t ^ (Panels > 1 ? b&1u : 0))+h;
                    const Vec d0 = cache.steps[group][stripe];
                    const Vec d1 = cache.steps[group+1][stripe];
                    Input next = {};
                    if (t+1 < Panels) next = iq_direct_v5::gather(input[t+1],group,h);
                    __builtin_amdgcn_sched_barrier(0);
                    sum[0][t] = iq_direct_v5::apply<Q>(current,left,d0,d1,sum[0][t]);
                    sum[1][t] = iq_direct_v5::apply<Q>(current,right,d0,d1,sum[1][t]);
                    current = next;
                }
            }
        }
    }
    out += size_t(row/64)*n*64 + row%64;
#pragma unroll
    for (U t = 0; t < Panels; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U idx = 16*t + 8*h + e;
            if (idx >= desc.z) continue;
            const float g = sum[0][t][e];
            const float value = g*(sum[1][t][e]*p16::XS)/(1.f+expf(-g));
            out[size_t(desc.y+idx)*64] = p16::settle(_Float16(value));
        }
}

template<U Q, U Panels, U Waves>
__device__ __forceinline__ void dispatch(
    const Byte* gate, const Byte* up, const Row* src, _Float16* out,
    U k, U rows, U n, const uint3* desc, const U* pairs) {
    const auto d = desc[blockIdx.y];
    constexpr U Max = Panels == 0 ? 4 : Panels;
    if (!d.z || d.z > 16*Max || k != 2048 || rows != 512) return;
    __shared__ Cache<Q,Max> cache;
    if constexpr (Panels == 0) {
        // Uniform branch per CTA. Original descriptor order and one launch.
        if (d.z <= 16) run<Q,1,Waves>(gate,up,src,out,n,d,pairs,cache);
        else if (d.z <= 32) run<Q,2,Waves>(gate,up,src,out,n,d,pairs,cache);
        else run<Q,4,Waves>(gate,up,src,out,n,d,pairs,cache);
    } else {
        run<Q,Panels,Waves>(gate,up,src,out,n,d,pairs,cache);
    }
}
}

#define BALANCED_IQ(label,Q,P,W) \
KERNEL __launch_bounds__(32*W) void balanced_##label##_##Q( \
    const unsigned char* gate, const unsigned char* up, const compact::Row* src, _Float16* out, \
    U k, U rows, U n, U /*tokens*/, const uint3* desc, const U* pairs) { \
    balanced::dispatch<Q,P,W>(gate,up,src,out,k,rows,n,desc,pairs); \
}
#define BALANCED_FAMILY(Q) \
BALANCED_IQ(inline,Q,0,4) \
BALANCED_IQ(short,Q,1,4) \
BALANCED_IQ(narrow,Q,1,2) \
BALANCED_IQ(middle,Q,2,4) \
BALANCED_IQ(wide,Q,4,4)
BALANCED_FAMILY(10)
BALANCED_FAMILY(12)
#undef BALANCED_FAMILY
#undef BALANCED_IQ
