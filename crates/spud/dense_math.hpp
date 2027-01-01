#pragma once
#include "kernels/shared/norm/rms.hpp"
namespace dense {
using B = unsigned char;
__device__ __forceinline__ float fp16(const B *p) {
    return __half2float(__ushort_as_half(U(p[0]) | (U(p[1]) << 8)));
}
__device__ __forceinline__ float sigmoid(float x){return __fdiv_rn(1.f,1.f+float(exp(-double(x))));}

using spud::rms::rms_scale;
}
