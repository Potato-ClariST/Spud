#pragma once
// Native Q8_0 x transposed Q8_1 (D4) primitives for gfx1201, Wave32.
// No auxiliary scale, sum, permanent weight copy or altered GGUF layout.
#include <hip/hip_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
namespace spud::int8 {
using U = unsigned;
using Byte = unsigned char;
using I2 = int __attribute__((ext_vector_type(2)));
using I8 = int __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
using U4 = unsigned __attribute__((ext_vector_type(4)));

template<class V>
__device__ __forceinline__ V load(const void *p) {
    V v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// One panel of 128 codes with four *independent* FP32 scales. Keep the
// producer's exact bits: norm_pack_prompt widens FP16, pack_rows uses FP32.
struct alignas(16) Panel {
    float d[4];
    I2 v[4][4];
};
static_assert(sizeof(Panel) == 144 && alignof(Panel)==16);

struct Activation {
    I2 lo, hi;
    float scale;
    __device__ __forceinline__ void read(const Panel &p, U g, U half) {
        lo=p.v[g][half];
        hi=p.v[g][2+half];
        scale=p.d[g];
    }
};

// Codes and scale retain their exact signs, including negative GGUF scales.
// Panel is the unit of reuse, not the scale group. Each dot spans 32 codes.
__device__ __forceinline__ I8 dot(I2 lo, I2 hi, Activation x) {
    const I8 a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true,lo,true,x.lo,I8{},true);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true,hi,true,x.hi,a,true);
}

__device__ __forceinline__ F8 restore(F8 sum, I8 partial, F8 dw, float dx) {
    // Match the two operations in mmq_q8. Never pre-multiply the scales.
    const F8 scaled = __builtin_convertvector(partial,F8) * dw;
    return __builtin_elementwise_fma(scaled, F8{}+dx, sum);
}

// Row-major and interleaved LDS layouts share one logical fragment map.
// The interleaved map stores the two lane halves consecutively in LDS.
template<int Rows, int Groups, bool Interleave>
struct Tile {
    static_assert(Rows%16==0 && Groups%4==0);
    I2 bits[Groups][Rows*4+(Interleave?4:16)];
    float scales[Groups][Rows+(Interleave?4:0)];

    __device__ static constexpr U index(U r, U h) {
        if constexpr (Interleave)
            return h/2*(Rows*2)+r/16*32+h%2*16+r%16;
        return h*(Rows+4)+r;
    }
    __device__ __forceinline__ I8 product(Activation x, U group, U row, U lane, U half) const {
        return dot(bits[group][index(row+lane,half)], bits[group][index(row+lane,half+2)], x);
    }
    __device__ __forceinline__ F8 scale(U group, U row, U half) const {
        return load<F8>(&scales[group][row+half*8]);
    }
};

// A pair of Q8_0 blocks occupies 17 aligned words. The low scale is the
// low half of word 0 and the high scale the high half of word 8. In both
// variants only words 0..16 of this pair are touched, including the last.
template<bool Split>
struct Packet {
    U4 lo, hi;
    U extra;
    __device__ __forceinline__ void read(const Byte *row, U group, U part) {
        const U *pair = reinterpret_cast<const U *>(row+group/2*68);
        const U *p = pair+group%2*9;
        if constexpr (!Split) {
            lo=load<U4>(p);
            hi=load<U4>(p+4);
            extra=pair[8];
        } else {
            lo=load<U4>(p+4*part);
            extra=pair[group%2 ? 8 : 4+4*part];
        }
    }

    template<class A>
    __device__ __forceinline__ void deposit(A &a, U row, U g, U part) const {
        // An even block starts two bytes into word 0. The other starts
        // exactly on word 9 so the shift becomes zero.
        const U shift = (1u-g%2)*2u;
        if (!Split || !part) {
            const unsigned short d = (g&1) ? extra>>16 : lo[0];
            a.scales[g][row]=float(__builtin_bit_cast(_Float16,d));
        }
        const U first[5]={lo[0],lo[1],lo[2],lo[3],Split ? extra : hi[0]};
#pragma unroll
        for (U i=0; i<2; ++i) {
            const int low=__builtin_amdgcn_alignbyte(first[i*2+1],first[i*2],shift);
            const int high=__builtin_amdgcn_alignbyte(first[i*2+2],first[i*2+1],shift);
            a.bits[g][A::index(row,part*2+i)]=I2{low,high};
        }
        if constexpr (!Split) {
            const U last[5]={hi[0],hi[1],hi[2],hi[3],extra};
#pragma unroll
            for (U i=0; i<2; ++i) {
                const int low=__builtin_amdgcn_alignbyte(last[i*2+1],last[i*2],shift);
                const int high=__builtin_amdgcn_alignbyte(last[i*2+2],last[i*2+1],shift);
                a.bits[g][A::index(row,2+i)]=I2{low,high};
            }
        }
    }
};

// Both ordinary and paired projections consume a single activation panel.
// A pair is valid only when both weights are Q8_0 with identical K and N.
template<bool Pair>
struct Dense {
    const Byte *w0, *w1;
    U k, rows, base;
    template<int R>
    __device__ __forceinline__ const Byte *row(U r) const {
        constexpr U part = Pair ? R/2 : R;
        const Byte *w = Pair && r>=part ? w1 : w0;
        return w+size_t(min(base+r%part,rows-1))*(k/32)*34;
    }
};

template<int R, int G, int Threads, bool Split, bool Interleave, class Matrix>
__device__ __forceinline__ void stage(Tile<R,G,Interleave> &a, Matrix w, U start, U tid) {
    constexpr U pieces=Split ? 2 : 1;
#pragma unroll
    for (U off=0; off<R*G*pieces; off+=Threads) {
        const U step=tid+off;
        if (step<R*G*pieces) {
            const U row=step/(G*pieces), g=step/pieces%G, part=step%pieces;
            Packet<Split> data;
            data.read(w.template row<R>(row),start+g,part);
            data.deposit(a,row,g,part);
        }
    }
}

template<int R, int G, bool Interleave>
__device__ __forceinline__ void accumulate(F8 (&sum)[R/16], const Tile<R,G,Interleave> &a,
                                          Activation x, U group, U lane, U half) {
    I8 dots[R/16];
#pragma unroll
    for (U i=0; i<R/16; ++i) dots[i]=a.product(x,group,i*16,lane,half);
#pragma unroll
    for (U i=0; i<R/16; ++i) sum[i]=restore(sum[i],dots[i],a.scale(group,i*16,half),x.scale);
}
} // namespace spud::int8
#endif
