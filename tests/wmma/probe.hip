// Standalone gfx1201 Wave32 diagnostic. No model dispatch links this module.
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>

#if defined(__HIP_DEVICE_COMPILE__)
static_assert(HIP_FP8_TYPE_OCP && !HIP_FP8_TYPE_FNUZ);
#endif
using F = float __attribute__((ext_vector_type(8)));
using I = int __attribute__((ext_vector_type(8)));
using H = _Float16 __attribute__((ext_vector_type(8)));
using S = short __attribute__((ext_vector_type(8)));
using P = int __attribute__((ext_vector_type(2)));

enum Kind { Half, Bfloat, E4, E5, Int8 };
template<int D> using Operand = std::conditional_t<D == Half, H, std::conditional_t<D == Bfloat, S, P>>;
template<int D> using Sum = std::conditional_t<D == Int8, I, F>;

template<int A, int B>
__device__ __forceinline__ Sum<A> product(Operand<A> x, Operand<B> w, Sum<A> c) {
    if constexpr (A == Half) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, w, c);
    if constexpr (A == Bfloat) return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x, w, c);
    if constexpr (A == Int8) return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, w, c, false);
    if constexpr (A == E4 && B == E4) return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(x, w, c);
    if constexpr (A == E5 && B == E5) return __builtin_amdgcn_wmma_f32_16x16x16_bf8_bf8_w32_gfx12(x, w, c);
    if constexpr (A == E4 && B == E5) return __builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12(x, w, c);
    if constexpr (A == E5 && B == E4) return __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(x, w, c);
}

// Fragments have K contiguous within each row, then 16 rows, then the next K tile.
// One wave per 16x16 output. Partial rows are never read or written.
template<int A, int B>
__device__ __forceinline__ void mm(const Operand<A>* x, const Operand<B>* w, float* y,
                                   unsigned t, unsigned r, unsigned k, float restore) {
    unsigned l = threadIdx.x % 32, i = l % 16, h = l / 16;
    unsigned tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned cols = (r + 15) / 16;
    unsigned tok = (tile / cols) * 16, row = (tile % cols) * 16;
    if (tok >= t) return;
    Sum<A> z = {};
    for (unsigned j = 0; j < k/16; ++j) {
        Operand<A> a = tok + i < t ? x[2 * (j*t + tok + i) + h] : Operand<A>{};
        Operand<B> b = row + i < r ? w[2 * (j*r + row + i) + h] : Operand<B>{};
        z = product<A, B>(a, b, z);
    }
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) {
        unsigned p = tok + h*8 + e;
        if (p < t && row + i < r) y[size_t(p)*r + row + i] = float(z[e]) * restore;
    }
}

#define TRIAL(name, a, b) \
    extern "C" __global__ void name(const Operand<a>* x, const Operand<b>* w, float* y, \
                                     unsigned t, unsigned r, unsigned k, float restore) { \
        mm<a, b>(x, w, y, t, r, k, restore); \
    }
TRIAL(mm_f16, Half, Half)
TRIAL(mm_bf16, Bfloat, Bfloat)
TRIAL(mm_fp8, E4, E4)
TRIAL(mm_bf8, E5, E5)
TRIAL(mm_fp8_bf8, E4, E5)
TRIAL(mm_bf8_fp8, E5, E4)
TRIAL(mm_i8, Int8, Int8)

extern "C" __global__ void convert(const float *src, unsigned char *dst, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __hip_cvt_float_to_fp8(src[i], __HIP_SATFINITE, __HIP_E4M3);
    dst[n+i] = __hip_cvt_float_to_fp8(src[i], __HIP_SATFINITE, __HIP_E5M2);
}
