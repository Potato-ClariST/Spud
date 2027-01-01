#pragma once
#include "hcdown.hpp"
#if defined(__HIP_DEVICE_COMPILE__)
namespace hcdown {
// One wave per 16 tokens. Pull all four D4 groups before LDS synchronization.
// A register pipeline can keep the next set of activations live across dots.
struct Activations {
    V4 d;
    I2 b0[4], b1[4];
    template<bool Swap>
    __device__ __forceinline__ void read(const V4 *src, U hi) {
        d = src[0];
#pragma unroll
        for (U i=0; i<4; ++i) {
            if constexpr (Swap) {
                const V4 load = src[1+2*i+hi];
#pragma unroll
                for (U l=0; l<2; ++l) {
                    const U mine = hi ? load[l] : load[l+2];
                    const U peer = __builtin_amdgcn_permlanex16(mine, mine, 0x76543210,
                                                                 0xfedcba98, true, false);
                    b0[i][l] = int(hi ? peer : load[l]);
                    b1[i][l] = int(hi ? load[l+2] : peer);
                }
            } else {
                const auto *p = reinterpret_cast<const I2 *>(src+1+2*i);
                b0[i]=p[hi];
                b1[i]=p[2+hi];
            }
        }
    }
};

template<int R, int T, bool Next, bool Swap, bool Pipeline=false, bool Fence=false>
__device__ __forceinline__ void advance(const B *w, const V4 *x, float *y, U n, U pitch) {
    static_assert(R%16==0 && T%16==0 && T<=128);
    constexpr U NT=T*2;
    __shared__ Weights<R> ws[2];
    const U tid=threadIdx.x, lane=tid%16, hi=tid%32/16;
    const U row0=blockIdx.x*R, t=blockIdx.y*T+tid/32*16+lane;
    const V4 *src=x+min(t,n-1)*9;
    F8 sum[R/16] = {};
    Activations queued;
    Packet packet;
    if constexpr (Next) queued.read<Swap>(src, hi);
    if constexpr (Pipeline) {
        static_assert(Next && R*4==NT);
        packet.read(w,row0,0,tid);
    }
#pragma unroll 1
    for (U k=0; k<64; ++k) {
        auto &a = ws[k%2];
        Activations b;
        if constexpr (Pipeline) {
            publish(packet, tid, a);
            __syncthreads();
            b = queued;
            const U future=(k+1)%64;
            packet.read(w,row0,future,tid);
            queued.read<Swap>(src+future*pitch*9,hi);
            if constexpr (Fence) __builtin_amdgcn_sched_barrier(0);
        } else {
            if constexpr (Next) {
                b = queued;
                queued.read<Swap>(src+min(k+1,63u)*pitch*9,hi);
            } else {
                b.read<Swap>(src+k*pitch*9,hi);
            }
#pragma unroll
            for (U p=0; p<R*4; p+=NT) {
                if constexpr ((R*4)%NT == 0) fetch(w,row0,k,p+tid,a);
                else if (p+tid<R*4) fetch(w,row0,k,p+tid,a);
            }
            __syncthreads();
        }
#pragma unroll
        for (U g=0; g<4; ++g) {
            const float scale=__uint_as_float(b.d[g]);
            I8 dot[R/16] = {};
#pragma unroll
            for (U i=0; i<R/16; ++i) {
                dot[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a.codes[g][hi][i*16+lane], true, b.b0[g], dot[i], true);
                dot[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a.codes[g][2+hi][i*16+lane], true, b.b1[g], dot[i], true);
            }
#pragma unroll
            for (U i=0; i<R/16; ++i) {
                F8 d;
                __builtin_memcpy(&d, &a.scale[g][i*16+hi*8], sizeof(d));
                sum[i] += __builtin_convertvector(dot[i],F8)*d*scale;
            }
        }
    }
    if (t>=n) return;
#pragma unroll
    for (U i=0; i<R/16; ++i) {
        const U r=row0+i*16+hi*8;
#pragma unroll
        for (U e=0; e<8; ++e)
            if (r+e<260) y[t*260+r+e]=sum[i][e];
    }
}
} // namespace hcdown

#define HC_ADVANCE(name,R,T,...) \
extern "C" __global__ __launch_bounds__(T*2) void hcxd_##name( \
        const unsigned char *w, const hcdown::V4 *x, float *y, unsigned k, \
        unsigned rows, unsigned n, unsigned pitch, const uint3 *tiles) { \
    if (k==8192 && rows==260 && !tiles && n>0 && n<=pitch && pitch-n>=64) \
        hcdown::advance<R,T,__VA_ARGS__>(w,x,y,n,pitch); \
}
HC_ADVANCE(early,  32, 64, false, false)
HC_ADVANCE(pre,    32, 64, true,  false)
HC_ADVANCE(swap,   32, 64, true,  true)
HC_ADVANCE(slim,   16, 64, true,  false)
HC_ADVANCE(short,  32, 32, true,  false)
HC_ADVANCE(horiz,  32,128, true,  false)
HC_ADVANCE(tall,   64, 64, true,  false)
HC_ADVANCE(broad,  64,128, true,  false)
HC_ADVANCE(flow,   32, 64, true, false, true, false)
HC_ADVANCE(lock,   32, 64, true, false, true, true)
HC_ADVANCE(micro,  16, 32, true, false, true, true)
HC_ADVANCE(bank,   32, 64, true, true,  true, true)
HC_ADVANCE(large,  64,128, true, false, true, false)
HC_ADVANCE(large2, 64,128, true, false, true, true)
HC_ADVANCE(unit,   16, 16, false, false)
HC_ADVANCE(tiny,   16, 32, false, false)
HC_ADVANCE(half,   16, 64, false, false)
HC_ADVANCE(quarter,16,128, false, false)
HC_ADVANCE(narrow, 32, 32, false, false)
HC_ADVANCE(middle, 32, 96, false, false)
HC_ADVANCE(next,   32,128, false, false)
HC_ADVANCE(extra,  48, 96, false, false)
HC_ADVANCE(extra2, 48, 96, true, false, true, true)
HC_ADVANCE(lane,   16, 32, true, true, true, true)
HC_ADVANCE(even,   16, 32, true, false)
#undef HC_ADVANCE
#endif
