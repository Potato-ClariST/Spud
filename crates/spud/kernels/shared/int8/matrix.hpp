#pragma once
#include "q8.hpp"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
namespace spud::int8 {

// Every workgroup owns R weight rows (R/2 from each matrix for Pair).
// One wave registers sixteen tokens' packed D4. Load the complete panel
// before the barrier. Reuse it across all rows without repacking or sums.
template<int R, int T, int G, bool Split, bool Interleave, bool Pair>
__device__ __forceinline__ void matrix(const Byte *w0, const Byte *w1, const Panel *x,
        float *out0, float *out1, U k, U rows, U n, U pitch) {
    static_assert(T%16==0 && R%(Pair?32:16)==0 && G%4==0);
    if (k==0 || k%(G*32) || rows==0 || n==0 || n>pitch) return;
    constexpr U part=Pair?R/2:R;
    const U tid=threadIdx.x, lane=tid%16, half=tid%32/16;
    const U t=blockIdx.y*T+tid/32*16+lane;
    const U base=blockIdx.x*part;
    const Dense<Pair> w{w0,w1,k,rows,base};
    __shared__ Tile<R,G,Interleave> data[2];
    const Panel *src=x+min(t,n-1);
    F8 sum[R/16] = {};
#pragma unroll 1
    for (U step=0; step<k/(G*32); ++step) {
        auto &a=data[step%2];
        Activation act[G];
#pragma unroll
        for (U g=0; g<G; ++g) act[g].read(src[(step*(G/4)+g/4)*pitch],g%4,half);
        stage<R,G,T*2,Split>(a,w,step*G,tid);
        __syncthreads();
#pragma unroll
        for (U g=0; g<G; ++g) accumulate(sum,a,act[g],g,lane,half);
    }
    if (t>=n) return;
#pragma unroll
    for (U i=0; i<R/16; ++i) {
        const U r=base+(i*16)%part+half*8;
        float *dst=Pair && i*16>=part ? out1 : out0;
#pragma unroll
        for (U e=0;e<8;++e)
            if (r+e<rows) dst[size_t(t)*rows+r+e]=sum[i][e];
    }
}
} // namespace spud::int8

// Dense ABI matches mmq_q8, excluding indexed expert lists.
#define SPUD_INT8_DENSE(name,R,T,G,S,I) \
extern "C" __global__ __launch_bounds__(T*2) void si8d_##name( \
        const unsigned char *w, const spud::int8::Panel *x, float *out, \
        unsigned k, unsigned rows, unsigned n, unsigned pitch, const uint3 *tiles) { \
    if (!tiles) spud::int8::matrix<R,T,G,S,I,false>(w,nullptr,x,out,nullptr,k,rows,n,pitch); \
}
SPUD_INT8_DENSE(panel,  32,128,4,false,false)
#ifndef SPUD_PROMPT_COMPACT
SPUD_INT8_DENSE(short,  32, 64,4,false,false)
SPUD_INT8_DENSE(narrow, 16, 32,4,false,false)
SPUD_INT8_DENSE(fold,   32,128,4,false,true)
SPUD_INT8_DENSE(split,  32,128,4,true, true)
SPUD_INT8_DENSE(stripe, 32,128,4,true, false)
SPUD_INT8_DENSE(wide,   32,128,8,false,true)
SPUD_INT8_DENSE(flat,   32,128,8,false,false)
SPUD_INT8_DENSE(dual,   64,128,4,false,true)
#endif
#undef SPUD_INT8_DENSE

#ifndef SPUD_PROMPT_COMPACT
// Paired outputs have distinct buffers and use one pre-existing D4 panel.
#define SPUD_INT8_PAIR(name,R,T,G,S,I) \
extern "C" __global__ __launch_bounds__(T*2) void si8p_##name( \
        const unsigned char *w0, const unsigned char *w1, const spud::int8::Panel *x, \
        float *out0, float *out1, unsigned k, unsigned rows, unsigned n, unsigned pitch) { \
    spud::int8::matrix<R,T,G,S,I,true>(w0,w1,x,out0,out1,k,rows,n,pitch); \
}
SPUD_INT8_PAIR(panel,32,128,4,false,false)
SPUD_INT8_PAIR(short,32, 64,4,false,false)
SPUD_INT8_PAIR(tiny, 32, 32,4,false,false)
SPUD_INT8_PAIR(fold, 32,128,4,false,true)
SPUD_INT8_PAIR(dual, 64,128,4,false,true)
#undef SPUD_INT8_PAIR
#endif
#endif
