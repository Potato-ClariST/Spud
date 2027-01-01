// Universal quantized operators, loaded by every worker. The tuned kernels of
// the Core unit stay in their own code object. This unit covers the encodings
// without one, and the expert grids of every encoding.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#ifdef __HIP_DEVICE_COMPILE__
using Byte = unsigned char;
#include "experts.hpp"

// Floating-point weights against Q8_1 activations. 32 values stand for one
// block, so the expert grids and their reduction need no special case.
constexpr ggml_type GGML_TYPE_XF32 = ggml_type(61), GGML_TYPE_XF16 = ggml_type(62),
                    GGML_TYPE_XBF16 = ggml_type(63);
static_assert(GGML_TYPE_COUNT <= 61);
#define VDR_XF32_Q8_1_MMVQ 1
#define VDR_XF16_Q8_1_MMVQ 1
#define VDR_XBF16_Q8_1_MMVQ 1
struct WideBlock { static constexpr int qk = 32, qi = 32; };
template<> struct ggml_cuda_type_traits<GGML_TYPE_XF32> : WideBlock {};
template<> struct ggml_cuda_type_traits<GGML_TYPE_XF16> : WideBlock {};
template<> struct ggml_cuda_type_traits<GGML_TYPE_XBF16> : WideBlock {};
__device__ __forceinline__ float wide_dot(float w, const block_q8_1 *x, U lane) {
    return w * (__low2float(x->ds) * float(x->qs[lane]));
}
__device__ __forceinline__ float vec_dot_xf32_q8_1(const void *w, const block_q8_1 *x, U index, U lane) {
    return wide_dot(static_cast<const float *>(w)[size_t(index) * 32 + lane], x, lane);
}
__device__ __forceinline__ float vec_dot_xf16_q8_1(const void *w, const block_q8_1 *x, U index, U lane) {
    return wide_dot(__half2float(static_cast<const __half *>(w)[size_t(index) * 32 + lane]), x, lane);
}
__device__ __forceinline__ float vec_dot_xbf16_q8_1(const void *w, const block_q8_1 *x, U index, U lane) {
    const U bits = static_cast<const unsigned short *>(w)[size_t(index) * 32 + lane];
    return wide_dot(__uint_as_float(bits << 16), x, lane);
}

// name, ggml type, ggml dot. TUNED formats export some kernels in ggml.hip.
// The registry is shared with the paired dense and slot kernels.
SPUD_FLOATS(MMVQ) SPUD_OTHER(MMVQ)
SPUD_FLOATS(WINDOW_MV) SPUD_PACKED(WINDOW_MV) SPUD_OTHER(WINDOW_MV)
SPUD_FLOATS(PROMPT_MV) PROMPT_MV(iq1m, IQ1_M, iq1_m) SPUD_LOW(PROMPT_MV)

// The routed and window grids of every encoding. Gate and up share a grid.
// "only" selects one of them (1 gate, 2 up) when their formats differ.
#define DOT(type, dot) GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1
#define SKIP(only) if (only && blockIdx.x % 2 + 1 != only) return;
#define EXPERTS(name, type, dot) \
    KERNEL void routed_gu_##name(const void *sg, const void *su, const void *rg, const void *ru, const void *hg, \
            const void *hu, U first, const U *ids, const block_q8_1 *x, float *gu, U only) { \
        SKIP(only) routed_gu_impl<DOT(type, dot)>(sg, su, rg, ru, hg, hu, first, ids, x, gu); \
    } \
    KERNEL void window_gu_##name(const WindowGroup *groups, const block_q8_1 *x, float *gu, U only) { \
        SKIP(only) window_gu_impl<DOT(type, dot)>(groups, x, gu); \
    } \
    KERNEL void routed_down_##name(const void *sd, const void *rd, const void *hd, U first, const U *ids, \
            const block_q8_1 *x, float *out) { \
        routed_down_impl<DOT(type, dot)>(sd, rd, hd, first, ids, x, out); \
    } \
    KERNEL void window_down_##name(const WindowGroup *groups, const block_q8_1 *x, float *out) { \
        window_down_impl<DOT(type, dot)>(groups, x, out); \
    }
SPUD_MATRICES(EXPERTS)

#pragma clang fp contract(off)
#include "dense_math.hpp"
#include "ops/embed.hip"
#include "ops/experts.hip"
#pragma clang fp contract(on)
#include "prompt16_formats.hip"
#ifdef SPUD_MATRIX_TRIAL
#define SPUD_PROJECTION_TEMPLATE_ONLY
#define SPUD_IQ_STREAM_ONLY
#include "kernels/shared/projection/projection.hpp"
#include "kernels/shared/iq/dense.hpp"
#include "kernels/shared/iq/stream.hpp"
#include "kernels/shared/iq/compact.hpp"
#include "kernels/shared/iq/ffn.hpp"
#include "kernels/shared/projection/dual.hpp"
#undef SPUD_IQ_STREAM_ONLY
#undef SPUD_PROJECTION_TEMPLATE_ONLY
#endif
#pragma clang fp contract(off)

#ifdef SPUD_DFLASH
#include "dflash_quant.hip"
#endif
#endif
