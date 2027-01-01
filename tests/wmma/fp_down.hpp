// Isolated FP16 down projections. Include after compact.hip. The eighth
// argument is null: x already contains one SwiGLU row per routed pair.
#pragma once
namespace fp_extra_down {
using p16::B;
using p16::H;
using p16::H8;
using p16::F8;
namespace iq = iq_half_fast;

template<class W, bool Fast>
__device__ __forceinline__ void project(
    const B* __restrict__ data, const H* __restrict__ x, H* __restrict__ out,
    U cols, U rows, U n, const uint3* __restrict__ tiles) {
    static_assert(p16::PAIR_SPAN == 64);
    constexpr bool Lookup = Fast && std::is_same_v<W,p16::Any<12>>;
    constexpr bool OriginalUnroll = p16::shared_header<W> || std::is_same_v<W,p16::Tuned<p16::Q6_K>>;
    constexpr int Unroll = Lookup ? 1 : (Fast || OriginalUnroll ? 4 : 1);
    const uint3 run = tiles[blockIdx.y];
    if (!run.z) return; // All waves agree before reading x or building the LUT.

    const U tid = threadIdx.x, c = tid%16, hi = (tid%32)/16;
    const U row = blockIdx.x*128 + (tid/32)*32 + c;
    const size_t stride = W::row_bytes(cols);
    data += (size_t(run.x)*rows + row)*stride;
    const H* a[4] = {};
#pragma unroll
    for (U t = 0; t < 4; ++t) {
        if (16*t >= run.z) continue;
        const U pair = run.y + min(16*t+c,run.z-1);
        a[t] = x + size_t(pair)*p16::PAIR_SPAN + 8*hi;
    }

    const iq::Magnitudes* grid = nullptr;
    const iq::U4* signs = nullptr;
    if constexpr (Lookup) {
        __shared__ iq::Magnitudes table[512];
        __shared__ iq::U4 masks[256];
#pragma unroll
        for (U i = 0; i < 512; i += 128)
            table[i+tid] = iq::magnitudes(iq3s_grid[i+tid]);
#pragma unroll
        for (U i = 0; i < 256; i += 128)
            masks[i+tid] = iq::sign_masks(i+tid);
        __syncthreads();
        grid = table;
        signs = masks;
    }

    F8 sum[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < cols/256; ++b) {
        const B* left = data + size_t(b)*W::SUPER;
        const B* right = left + 16*stride;
        iq::Head heads[2];
        if constexpr (Lookup) {
            heads[0] = iq::header<12>(left);
            heads[1] = iq::header<12>(right);
        }
#pragma unroll Unroll
        for (U q = 0; q < 4; ++q) {
            if constexpr (Fast || p16::shared_header<W>) __builtin_amdgcn_sched_barrier(0);
            const size_t step = size_t(4*b+q)*n*p16::PAIR_SPAN;
            H8 u[4][4], v[2][4];
            iq::gather(a[0]+step,u[0]);
            if constexpr (!Fast) {
#pragma unroll
                for (U t = 1; t < 4; ++t)
                    if (16*t < run.z) iq::gather(a[t]+step,u[t]);
            }
            if constexpr (Lookup) {
                const iq::Quarter lo = iq::load<12>(left,q), high = iq::load<12>(right,q);
                __builtin_amdgcn_sched_barrier(0);
                iq::expand<12,0>(heads[0],lo,q,hi,grid,signs,v[0]);
                iq::expand<12,1>(heads[0],lo,q,hi,grid,signs,v[0]);
                __builtin_amdgcn_sched_barrier(0);
                iq::expand<12,0>(heads[1],high,q,hi,grid,signs,v[1]);
                iq::expand<12,1>(heads[1],high,q,hi,grid,signs,v[1]);
            } else {
                W::quarter(left,q,hi,v[0]);
                W::quarter(right,q,hi,v[1]);
            }
            if constexpr (Fast) {
                // Keep only the current and following input tile live. Here
                // product's two destinations are rows 16 apart of ONE matrix.
#pragma unroll
                for (U t = 0; t < 4; ++t) {
                    if (16*t >= run.z) continue;
                    if (t < 3 && 16*(t+1) < run.z)
                        iq::gather(a[t+1]+step,u[t+1]);
                    __builtin_amdgcn_sched_barrier(0);
                    iq::product(u[t],v,sum[0][t],sum[1][t]);
                }
            } else {
                // Native K16, tile, row order for every active tile.
#pragma unroll
                for (U k = 0; k < 4; ++k)
#pragma unroll
                    for (U t = 0; t < 4; ++t) {
                        if (16*t >= run.z) continue;
#pragma unroll
                        for (U r = 0; r < 2; ++r)
                            sum[r][t] = p16::mma(u[t][k],v[r][k],sum[r][t]);
                    }
            }
        }
    }
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            const U p = 16*t + 8*hi + e;
            if (p >= run.z) continue;
#pragma unroll
            for (U r = 0; r < 2; ++r)
                out[size_t(run.y+p)*rows + row + 16*r] =
                    p16::settle(H(sum[r][t][e]*(p16::OUT*p16::XS)));
        }
}
}

#define EXTRA_DOWN_KERNEL(label, code, decoder, fast_path) \
KERNEL __launch_bounds__(128) void extra_down_##label##_##code( \
    const unsigned char* data, const _Float16* x, _Float16* out, \
    U cols, U rows, U n, const uint3* tiles, const U* /*pairs*/) { \
    fp_extra_down::project<decoder,fast_path>(data,x,out,cols,rows,n,tiles); \
}
#define EXTRA_DOWN_FORMAT(code, decoder) \
    EXTRA_DOWN_KERNEL(skip,code,decoder,false) \
    EXTRA_DOWN_KERNEL(fast,code,decoder,true)
EXTRA_DOWN_FORMAT(4,p16::Tuned<p16::Q4_K>)
EXTRA_DOWN_FORMAT(5,p16::Tuned<p16::Q5_K>)
EXTRA_DOWN_FORMAT(6,p16::Tuned<p16::Q6_K>)
EXTRA_DOWN_FORMAT(7,p16::Tuned<p16::IQ4_XS>)
EXTRA_DOWN_FORMAT(12,p16::Any<12>)
#undef EXTRA_DOWN_FORMAT
#undef EXTRA_DOWN_KERNEL
