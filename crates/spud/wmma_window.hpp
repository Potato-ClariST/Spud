// Experiment only. Keep the caller's row-major Q8_1 operand and storage.
// One wave owns 16 output rows and at most 8 active token columns.
#pragma once
#if defined(__gfx1201__)
namespace spud_window {
using Pair = int __attribute__((ext_vector_type(2)));
using F = p16::F8;
using H = p16::H8;

__device__ __forceinline__ Pair e4(F v) {
    Pair result;
#pragma unroll
    for (U i = 0; i < 8; ++i) v[i] = fmaxf(-448.f, fminf(448.f, v[i]));
#pragma unroll
    for (U i = 0; i < 2; ++i) {
        int lo = __builtin_amdgcn_cvt_pk_fp8_f32(v[4*i], v[4*i+1], 0, false);
        result[i] = __builtin_amdgcn_cvt_pk_fp8_f32(v[4*i+2], v[4*i+3], lo, true);
    }
    return result;
}

template<class W>
__device__ void run(const unsigned char* w, const block_q8_1* x, float* out, U k, U r, U n) {
    const U l = threadIdx.x % 16, half = (threadIdx.x % 32) / 16;
    const U row = blockIdx.x * 64 + threadIdx.x / 32 * 16 + l;
    // All waves are full. Mask the unused tokens at store, with no out-of-bounds reads.
    const auto* input = x + size_t(min(l, n-1)) * (k/32);
    F sum = {};
    for (U j = 0; j < k/64; ++j) {
        H h[4];
        const auto* block = w + (size_t(row)*(k/256)+j/4)*W::SUPER;
        W::quarter(block, j%4, half, h);
#pragma unroll
        for (U b = 0; b < 2; ++b) {
            const auto& a = input[2*j+b];
            F local = {};
#pragma unroll
            for (U u = 0; u < 2; ++u) {
                F v;
#pragma unroll
                for (U e = 0; e < 8; ++e) v[e] = float(a.qs[u*16+half*8+e]);
                // The decoder includes WS=256. Use scale 64 for the weights.
                Pair weight = e4(__builtin_convertvector(h[2*b+u], F)*0.25f);
                local = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(e4(v), weight, local);
            }
            // The low half-wave owns tokens 0..7. Q8_1 stores a different
            // multiplier for each token and each consecutive group of 32.
            float scale = __low2float(a.ds) * (4.f / p16::WS);
#pragma unroll
            for (U e = 0; e < 8; ++e) sum[e] += local[e]*__shfl(scale, e, 32);
        }
    }
    if (!half) {
#pragma unroll
        for (U e = 0; e < 8; ++e) if (e < n) out[size_t(e)*r+row] = sum[e];
    }
}
}

#define SPUD_E4_WINDOW(id, decoder) \
    KERNEL __launch_bounds__(128) void window_e4_##id(const unsigned char* w, const block_q8_1* x, \
                                                       float* out, U k, U r, U n) { \
        spud_window::run<decoder>(w,x,out,k,r,n); \
    }
SPUD_E4_WINDOW(3, p16::Any<3>)
SPUD_E4_WINDOW(4, p16::Tuned<p16::Q4_K>)
SPUD_E4_WINDOW(7, p16::Any<7>)
SPUD_E4_WINDOW(10, p16::Any<10>)
SPUD_E4_WINDOW(11, p16::Any<11>)
SPUD_E4_WINDOW(12, p16::Any<12>)
SPUD_E4_WINDOW(20, p16::Any<20>)
#undef SPUD_E4_WINDOW
#endif
