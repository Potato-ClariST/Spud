// L0 follow-up. Quantization, K32 restore order and V5 ABI stay fixed.
// Compare one extra 48-pair specialization and packed pairs of FP16 steps.
#include "balanced.hip"

namespace compact_steps {
using namespace tiles;
using iq_direct_v5::Row;
using iq_direct_v5::Input;
using Words = U __attribute__((ext_vector_type(8)));
using Four = U __attribute__((ext_vector_type(4)));

template<U Q, bool Packed>
struct Cache {
    using Element = std::conditional_t<Packed, Words, Vec>;
    Element d[Packed ? 32 : 64][8];
    static constexpr U N = Q == 10 ? 256 : 512;
    U grid[N];
    Pair signs[N/2];

    __device__ __forceinline__ void publish(const Row* src, U g, U token) {
        if constexpr (Packed) {
            Four steps;
            __builtin_memcpy(&steps,src->d+g,sizeof(steps));
#pragma unroll
            for (U i = 0; i < 4; ++i) reinterpret_cast<U*>(d[g/2+i])[token] = steps[i];
        } else {
            p16::H8 steps;
            __builtin_memcpy(&steps,src->d+g,sizeof(steps));
#pragma unroll
            for (U i = 0; i < 8; ++i) reinterpret_cast<float*>(d[g+i])[token] = float(steps[i]);
        }
    }

    __device__ __forceinline__ void read(U g, U stripe, Vec& lo, Vec& hi) const {
        if constexpr (Packed) {
            const Words pair = d[g/2][stripe];
#pragma unroll
            for (U i = 0; i < 8; ++i) {
                const auto v = __builtin_bit_cast(p16::H2,pair[i]);
                lo[i] = float(v[0]);
                hi[i] = float(v[1]);
            }
        } else {
            lo = d[g][stripe];
            hi = d[g+1][stripe];
        }
    }
};

template<U Q, U Panels, bool Lean, bool Packed>
__device__ __forceinline__ void run(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Row* __restrict__ src, _Float16* __restrict__ out, U n,
    uint3 desc, const U* __restrict__ pairs, Cache<Q,Packed>& cache) {
    const U tid = threadIdx.x, wave = tid/32, h = (tid/16)&1u, c = tid%16;
    const U row = 64*blockIdx.x + 16*wave + c;
    const size_t base = (size_t(desc.x)*512 + row)*8*schedule::span<Q>;
    const Row* input[Panels];
    const Row* producer = nullptr;
#pragma unroll
    for (U t = 0; t < Panels; ++t) {
        const U id = pairs[desc.y + min(16*t+c,desc.z-1)] >> 8;
        input[t] = src + id;
        if (wave%Panels == t) producer = input[t];
    }
    // Only the three-panel path leaves a producer idle. Its fourth wave
    // must still participate in the barrier and compute its 16 output rows.
    if (Panels != 3 || wave < 3) {
#pragma unroll
        for (U i = 0; i < 4; i += 4/Panels) {
            const U group = 16*(i+wave/Panels) + 8*h;
            const U panel = (wave%Panels) ^ (Panels > 1 ? h : 0);
            cache.publish(producer,group,16*panel+c);
        }
    }
#pragma unroll
    for (U i = 0; i < cache.N/2; i += 128)
        cache.signs[tid+i] = iq_next::selectors<Q>(tid+i);
#pragma unroll
    for (U i = 0; i < cache.N; i += 128)
        cache.grid[tid+i] = iq_next::magnitude<Q>(tid+i);
    __syncthreads();

    constexpr U Width = Panels == 1 || (Panels == 2 && !Lean) ? 2 : 1;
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
                    Vec d0, d1;
                    cache.read(group,stripe,d0,d1);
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

template<U Q, bool Packed, bool Lean>
__device__ __forceinline__ void dispatch(
    const Byte* gate, const Byte* up, const Row* src, _Float16* out,
    U k, U rows, U n, const uint3* desc, const U* pairs) {
    const auto d = desc[blockIdx.y];
    if (!d.z || d.z > 64 || k != 2048 || rows != 512) return;
    __shared__ Cache<Q,Packed> cache;
    if (d.z <= 16) run<Q,1,Lean>(gate,up,src,out,n,d,pairs,cache);
    else if (d.z <= 32) run<Q,2,Lean>(gate,up,src,out,n,d,pairs,cache);
    else if (d.z <= 48) run<Q,3,Lean>(gate,up,src,out,n,d,pairs,cache);
    else run<Q,4,Lean>(gate,up,src,out,n,d,pairs,cache);
}
}

#define COMPACT_STEPS(label,Q,Packed,Lean) \
KERNEL __launch_bounds__(128) void weave_##label##_##Q( \
    const unsigned char* gate, const unsigned char* up, const compact::Row* src, _Float16* out, \
    U k, U rows, U n, U /*tokens*/, const uint3* desc, const U* pairs) { \
    compact_steps::dispatch<Q,Packed,Lean>(gate,up,src,out,k,rows,n,desc,pairs); \
}
#define COMPACT_FAMILY(Q) \
COMPACT_STEPS(exact,Q,false,false) \
COMPACT_STEPS(lean,Q,false,true) \
COMPACT_STEPS(packed,Q,true,false) \
COMPACT_STEPS(packed_lean,Q,true,true)
COMPACT_FAMILY(10)
COMPACT_FAMILY(12)
#undef COMPACT_FAMILY
#undef COMPACT_STEPS
