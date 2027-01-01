#pragma once
#include "../quant/packed_trit.hpp"
// One wave per output, one Q8_1 operand for both projections. Preserve the
// single-wave increasing-block reduction including the exact SwiGLU order.
namespace spud::decode {
__device__ __forceinline__ float packed_q8k(const void *w, const block_q8_1 *x, U index, U lane) {
    const auto &b = static_cast<const block_q8_K *>(w)[index];
    const auto &a = x[lane / 4];
    int dot = 0;
#pragma unroll
    for (int j=0; j<2; ++j) {
        int p, q;
        __builtin_memcpy(&p, b.qs+8*lane+4*j, 4);
        __builtin_memcpy(&q, a.qs+8*(lane%4)+4*j, 4);
        dot = ggml_cuda_dp4a(p, q, dot);
    }
    return b.d * __low2float(a.ds) * dot;
}

template<ggml_type T, int Vdr, auto Dot, int Unroll, bool Gate, int Columns>
__device__ __forceinline__ void wave_pair(const void* gate, const void* up,
    const block_q8_1 *x, float *y, U k, U rows) {
    constexpr U qk = ggml_cuda_type_traits<T>::qk;
    constexpr U lanes = ggml_cuda_type_traits<T>::qi/Vdr;
    static_assert(32%lanes==0 && (Columns==1 || !Gate));
    const U lane = threadIdx.x%32, row = (blockDim.x*blockIdx.x+threadIdx.x)/32;
    if (row >= rows) return;
    const U first = row*(k/qk);
    if constexpr (T == GGML_TYPE_TQ1_0 || T == GGML_TYPE_TQ2_0) {
        constexpr U kind = T == GGML_TYPE_TQ1_0 ? 27 : 28;
        using Block = spud_quant::TritGroup<kind, spud_quant::PackedTrit<kind>>;
        static_assert(lanes == 8);
        x += blockIdx.y * Columns * (k/32);
        float acc[Gate ? 2 : Columns] = {};
#pragma unroll Unroll
        for (U i=lane/lanes; i<k/qk; i+=32/lanes) {
            const U rank = lane % lanes;
            const auto* a = x + i*lanes + rank;
            const Block w(gate, first+i, rank);
#pragma unroll
            for (U j=0; j<Columns; ++j) acc[j] += w.dot(a[j*(k/32)]);
            if constexpr (Gate) acc[1] += Block(up, first+i, rank).dot(*a);
        }
        if constexpr (Gate) {
            const float a = wave_sum(acc[0]), b = wave_sum(acc[1]);
            if (!lane) y[row] = (a*dense::sigmoid(a))*b;
        } else {
#pragma unroll
            for (U j=0; j<Columns; ++j) {
                const float v=wave_sum(acc[j]);
                if (!lane) y[(blockIdx.y*Columns+j)*rows+row] = v;
            }
        }
    } else if constexpr (Gate) {
        float a = 0, b = 0;
#pragma unroll Unroll
        for (U i=lane/lanes; i<k/qk; i+=32/lanes) {
            auto group = x + i*(qk/32);
            a += Dot(gate,group,first+i,Vdr*(lane%lanes));
            b += Dot(up,group,first+i,Vdr*(lane%lanes));
        }
        a = wave_sum(a);
        b = wave_sum(b);
        if (!lane) y[row] = (a*dense::sigmoid(a))*b;
    } else {
        x += blockIdx.y*Columns*(k/32);
        float acc[Columns] = {};
        row_sums<T,Vdr,Dot,Columns,32,Unroll>(gate,x,k,first,lane,
            [=](int j){return j*(k/32);},acc);
#pragma unroll
        for (U j=0; j<Columns; ++j) {
            float v = wave_sum(acc[j]);
            if (!lane) y[(blockIdx.y*Columns+j)*rows+row] = v;
        }
    }
}
}

#define SPUD_WAVE(Name,Type,Dot,P,Ux,G,C) \
KERNEL __launch_bounds__(128) void P##_##Name(const void *gate,const void *up, \
   const block_q8_1 *x,float *y,U k,U n){ \
   spud::decode::wave_pair<GGML_TYPE_##Type,VDR_##Type##_Q8_1_MMVQ,Dot,Ux,G,C>(gate,up,x,y,k,n); \
}
#ifndef SPUD_WAVE_TEMPLATE_ONLY
SPUD_WAVE(iq1m,IQ1_M,vec_dot_iq1_m_q8_1,mv4,4,false,1)
SPUD_WAVE(q4_0,Q4_0,vec_dot_q4_0_q8_1,mv4,4,false,1)
SPUD_WAVE(q4_1,Q4_1,vec_dot_q4_1_q8_1,vr2,2,false,4)
SPUD_WAVE(tq1_0,TQ1_0,vec_dot_tq1_0_q8_1,mv4,4,false,1)
SPUD_WAVE(tq1_0,TQ1_0,vec_dot_tq1_0_q8_1,gl2,2,true,1)
SPUD_WAVE(tq1_0,TQ1_0,vec_dot_tq1_0_q8_1,vr2,2,false,4)
SPUD_WAVE(tq2_0,TQ2_0,vec_dot_tq2_0_q8_1,mv4,4,false,1)
SPUD_WAVE(tq2_0,TQ2_0,vec_dot_tq2_0_q8_1,gl2,2,true,1)
SPUD_WAVE(iq4,IQ4_XS,vec_dot_iq4_xs_q8_1,mv4,4,false,1)
SPUD_WAVE(iq4,IQ4_XS,vec_dot_iq4_xs_q8_1,vr2,2,false,4)
SPUD_WAVE(q6,Q6_K,vec_dot_q6_K_q8_1,vr2,2,false,4)
SPUD_WAVE(q6,Q6_K,vec_dot_q6_K_q8_1,mv4,4,false,1)
SPUD_WAVE(q8k,Q8_K,spud::decode::packed_q8k,gl2,2,true,1)
SPUD_WAVE(q8k,Q8_K,spud::decode::packed_q8k,vr2,2,false,4)
#undef SPUD_WAVE
#endif
