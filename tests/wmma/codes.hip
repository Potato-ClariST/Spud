// Test only. Include the very same Q8_1 packer and MMVQ control kernels.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include "probe.hip"
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#include "dense_math.hpp"
#include "trial_formats.hpp"
#include "code_products.hpp"

KERNEL void pack_dot(const float *x, block_q8_1* y, U k) {
    U i = blockIdx.x * 256 + threadIdx.x;
    pack_wave(x[i], y, k, 0, 0, i/k, (i%k)/32);
}
WINDOW_MV(3,Q8_0,q8_0)
WINDOW_MV(4,Q4_K,q4_K)
WINDOW_MV(7,IQ4_XS,iq4_xs)
WINDOW_MV(10,IQ3_XXS,iq3_xxs)
WINDOW_MV(11,IQ2_S,iq2_s)
WINDOW_MV(12,IQ3_S,iq3_s)
WINDOW_MV(20,IQ2_XXS,iq2_xxs)

#define UNPACK(qid) \
KERNEL void observe_##qid(const unsigned char* w, signed char* q, float* scale, float* offset, U k) { \
    U pos=blockIdx.x*256+threadIdx.x; \
    U row=pos/(k/8), b=pos%(k/8); \
    auto f=codes::unpack<qid>(w,row,k,b/4,b%4); \
    *reinterpret_cast<codes::Pair*>(q+size_t(pos)*8)=f.q; \
    scale[pos]=f.d; offset[pos]=f.m; \
}
UNPACK(3)
UNPACK(4)
UNPACK(7)
UNPACK(10)
UNPACK(11)
UNPACK(12)
UNPACK(20)
#ifdef SPUD_L0_PANELS
#include "fixed_ggml.hpp"
WINDOW_MV(5,Q5_K,q5_K)
WINDOW_MV(6,Q6_K,q6_K)
WINDOW_MV(21,IQ2_XS,iq2_xs)
WINDOW_MV(23,IQ1_M,iq1_m)
UNPACK(5)
UNPACK(6)
UNPACK(21)
UNPACK(23)

#define PANEL(q,tag,m,kstep) \
KERNEL __launch_bounds__(128) void panel_##tag##_##q##_##kstep(const unsigned char* w,const block_q8_1* x, \
    float* y,U k,U r,U n) { codes::run<q,codes::m,kstep/32>(w,x,y,k,r,n); }
#define WIDTHS(q,tag,m) PANEL(q,tag,m,32) PANEL(q,tag,m,64) PANEL(q,tag,m,128) PANEL(q,tag,m,256)
#define BOTH(q) WIDTHS(q,i8,Integer) WIDTHS(q,e4,Split)
BOTH(3)
BOTH(4)
BOTH(5)
BOTH(6)
BOTH(7)
BOTH(10)
BOTH(11)
BOTH(12)
BOTH(20)
BOTH(21)
BOTH(23)
#undef BOTH
#undef WIDTHS
#undef PANEL
#endif
#undef UNPACK
