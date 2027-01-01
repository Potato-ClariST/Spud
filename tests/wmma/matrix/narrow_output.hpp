#pragma once
#include "kernels/shared/decode/iqs/iqs.hpp"

// Four full Wave32 passes of short aligned K. Test the trade-off between
// LDS lookup, direct sign expansion and keeping the active waves resident.
// GGUF IQ3_S dot derived from Spud iqs.hpp and llama.cpp 65c9b158 (MIT).
namespace spud::decode::iqs::short_k {
template<int Strategy>
__device__ __forceinline__ float dot(const U* lut, const Byte* base, U group,
                                     const Input& x, float prior) {
    const Byte* p = base + (group / 8) * 110;
    const U g = group % 8;
    const uint2 index = read<uint2>(p + 2 + 8*g);
    const U high = p[66+g];
    const U signs = read<U>(p + 74 + 4*g);
    const U ls = (p[106+g/2] >> (4*(g%2))) & 15;
    const float d = float(read<_Float16>(p))*x.scale;
    int accum[2]={};
#pragma unroll
    for (int j=0;j<8;++j) {
        U i = ((j<4 ? index.x:index.y) >> (8*(j%4))) & 255u;
        i |= ((high>>j)&1u)<<8;
        const U positive = Strategy==1 ? lut[i] : iq3s_grid[i];
        const U sign = signs >> (j*4);
        int v;
        if constexpr (Strategy==2) {
            U mask = ((sign & 15u)*0x00204081u) & 0x01010101u;
            // Four independent bytewise negations. Magnitudes are nonzero,
            // hence adding one after XOR cannot carry between bytes.
            v=int((positive ^ (mask*255u)) + mask);
        } else {
            v=signed_bytes(positive,selectors(sign));
        }
        int& a = accum[j%2];
        a=ggml_cuda_dp4a(v,int(x.codes[j]),a);
    }
    return __fmaf_rn(d,float((accum[0]+accum[1])*int(2*ls+1)),prior);
}

template<int Threads, int Unroll, int Strategy>
__device__ __forceinline__ void kernel(const Byte* w, const block_q8_1 *x, float* out, U k, U rows) {
    if (k!=4096 || blockDim.x!=Threads) return;
    __shared__ U table[Strategy==1 ? 512:1];
    if constexpr (Strategy==1) {
#pragma unroll
        for(U i=threadIdx.x;i<512;i+=Threads)table[i]=iq3s_grid[i];
        __syncthreads();
    }
    const U row=(blockIdx.x*Threads+threadIdx.x)/32;
    if(row>=rows)return;
    const Byte* base=w+size_t(row)*(16*110);
    float v=0;
#pragma unroll Unroll
    for(U g=threadIdx.x%32;g<128;g+=32)
        v=dot<Strategy>(table,base,g,read_input(x,g),v);
    v=wave_sum(v);
    if(threadIdx.x%32==0)out[row]=v;
}
}
#define SPUD_OUTPUT(name, threads, step, style) \
KERNEL void __launch_bounds__(threads) sp_iq3s_out_##name( \
 const unsigned char *w, const block_q8_1* x, float* out, U k, U n) { \
 spud::decode::iqs::short_k::kernel<threads,step,style>(w,x,out,k,n); \
}
SPUD_OUTPUT(perm,128,1,0)
SPUD_OUTPUT(perm2,128,2,0)
SPUD_OUTPUT(perm4,128,4,0)
SPUD_OUTPUT(lut,128,2,1)
SPUD_OUTPUT(wide,256,1,1)
SPUD_OUTPUT(xor,128,1,2)
SPUD_OUTPUT(xor2,128,2,2)
#undef SPUD_OUTPUT
