// Upper bound for a reversible, size-neutral IQ3_S permutation. No
// quantization change. Retain the table and dot order of iqs.hpp.
// Adapted from Spud and llama.cpp 65c9b158 (GGML, MIT). See THIRD_PARTY.md.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#include "dense_math.hpp"
#include "kernels/shared/decode/iqs/iqs.hpp"

namespace spud::decode::iqs {
template<bool Local>
__device__ __forceinline__ float plane_dot(
    const Tables<false,Local>& table, const Byte *row, U group, const Input& x, float prior) {
    const uint2 ids = read<uint2>(row + 8*group);
    const U signs = read<U>(row + 1024 + 4*group);
    const U high = row[1536 + group];
    const U ls = (row[1664 + group/2] >> (4*(group%2))) & 15;
    const float scale = float(read<_Float16>(row + 1728 + 2*(group/8))) * x.scale;
    int sums[2]={};
#pragma unroll
    for (U j=0; j<4; ++j) {
        const U indices = (j<2 ? ids.x : ids.y) >> (16*(j%2));
        const uint2 m = table.decode(indices,high >> (2*j));
        const uint2 mask = table.select[(signs >> (8*j)) & 255u];
        int &s = sums[j/2];
        s = ggml_cuda_dp4a(signed_bytes(m.x,mask.x),int(x.codes[2*j]),s);
        s = ggml_cuda_dp4a(signed_bytes(m.y,mask.y),int(x.codes[2*j+1]),s);
    }
    return __fmaf_rn(scale, float((sums[0]+sums[1])*int(2*ls+1)),prior);
}

template<bool Plane, bool Local, int Threads, int Unroll>
__device__ __forceinline__ void fixed_output(const Byte* w, const block_q8_1* x, float* y, U k, U n) {
    if (k!=4096 || blockDim.x!=Threads) return;
    __shared__ Tables<false,Local> table;
    table.template init<Threads>();
    __syncthreads();
    const U lane=threadIdx.x%32, row=(blockIdx.x*Threads+threadIdx.x)/32;
    if (row>=n) return;
    const auto *b=w+size_t(row)*1760;
    float v=0;
#pragma unroll Unroll
    for (U i=0; i<4; ++i) {
        const U group=lane+32*i;
        auto input=read_input(x,group);
        if constexpr (Plane) v=plane_dot(table,b,group,input,v);
        else v=accumulate(table,b,group,input,v);
    }
    v=wave_sum(v);
    if (!lane) y[row]=v;
}
}
#define TEST_OUT(Name,Plane,Local,Threads,Unroll) \
KERNEL __launch_bounds__(Threads) void sp_iq3s_out_##Name( \
    const unsigned char *w,const block_q8_1 *x,float *y,U k,U n){ \
    spud::decode::iqs::fixed_output<Plane,Local,Threads,Unroll>(w,x,y,k,n); \
}
TEST_OUT(native1,false,false,128,1)
TEST_OUT(native4,false,false,128,4)
TEST_OUT(native_wide,false,false,256,2)
TEST_OUT(plane1,true,false,128,1)
TEST_OUT(plane2,true,false,128,2)
TEST_OUT(plane4,true,false,128,4)
TEST_OUT(plane_lut,true,true,128,2)
TEST_OUT(plane_wide,true,false,256,2)
