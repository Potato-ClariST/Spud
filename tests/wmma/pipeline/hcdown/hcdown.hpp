#pragma once
// gfx1201 Wave32 development probe for the 8192 -> 260 HC prompt projection.
// Inputs are unchanged GGUF Q8_0 and the D4 blocks from norm_pack_prompt.
// No expert lists, no persistent repack, no change to the decode path.
#if defined(__HIP_DEVICE_COMPILE__)
namespace hcdown {
using U = unsigned;
using B = unsigned char;
using V4 = U __attribute__((ext_vector_type(4)));
using I2 = int __attribute__((ext_vector_type(2)));
using I8 = int __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));

template<int R> struct Weights {
    I2 codes[4][4][R+4];
    float scale[4][R];
};

// A pair of 34-byte GGUF blocks occupies 17 aligned dwords.
// Even block: units 0..7 plus the low half of unit 8.
// Odd block: units 9..16 and the high half of unit 8.
// The odd block does not touch unit 17, including at the end of the matrix.
struct Packet {
    V4 lo, hi;
    U mid;
    __device__ __forceinline__ void read(const B *w, U row0, U k, U slot) {
        const U r = slot/4, g = slot%4;
        const U row = min(row0+r, 259u);
        const auto *pair = reinterpret_cast<const U *>(w + row*8704 + k*136 + (g/2)*68);
        const U *p = pair + (g&1)*9;
        __builtin_memcpy(&lo, p, 16);
        __builtin_memcpy(&hi, p+4, 16);
        mid = pair[8];
    }
};

template<int R>
__device__ __forceinline__ void publish(Packet packet, U slot, Weights<R> &a) {
    const U r = slot/4, g = slot%4;
    const V4 lo=packet.lo, hi=packet.hi;
    const U mid=packet.mid, shift=(1u-(g&1))*2;
    const unsigned short ds = (g&1) ? (mid>>16) : lo[0];
    a.scale[g][r] = float(__builtin_bit_cast(_Float16, ds));
    const U v[9] = {lo[0],lo[1],lo[2],lo[3],hi[0],hi[1],hi[2],hi[3],mid};
#pragma unroll
    for (U i=0; i<4; ++i) {
        const U u = __builtin_amdgcn_alignbyte(v[2*i+1], v[2*i], shift);
        const U z = __builtin_amdgcn_alignbyte(v[2*i+2], v[2*i+1], shift);
        a.codes[g][i][r] = I2{int(u), int(z)};
    }
}

template<int R>
__device__ __forceinline__ void fetch(const B *w, U row0, U k, U slot, Weights<R> &a) {
    Packet packet;
    packet.read(w, row0, k, slot);
    publish(packet, slot, a);
}

// Four waves share a tile. Each accumulator receives 256 ordered groups.
// Keep the source expression (int dot * weight scale) * activation scale.
template<int R, int T, int WR, int WT, bool Reg, bool Two>
__device__ __forceinline__ void tile(const B *w, const V4 *x, float *y, U n, U pitch) {
    static_assert(R%WR==0 && T%WT==0 && R/WR*T/WT==4);
    static_assert(T<=64 && R%16==0 && T%16==0);
    constexpr int buffers = Two ? 2 : 1;
    __shared__ Weights<R> ws[buffers];
    __shared__ V4 xs[buffers][Reg ? 1 : T*9];
    const U tid = threadIdx.x, wave=tid/32, lane=tid%16, hi=tid%32/16;
    const U row0=blockIdx.x*R, base=blockIdx.y*T;
    const U row=wave/(T/WT)*WR, col=wave%(T/WT)*WT;
    F8 sum[WT/16][WR/16] = {};
#pragma unroll 1
    for (U k=0; k<64; ++k) {
        const U buf = Two ? k%2 : 0;
        auto &a = ws[buf];
        const V4 *src = x + (k*pitch + base)*9;
#pragma unroll
        for (U p=0; p<R*4; p+=128)
            if (p+tid < R*4) fetch(w, row0, k, p+tid, a);
        if constexpr (!Reg) {
            // The original D4 row stride includes 64 guard tokens.
#pragma unroll
            for (U p=0; p<T*9; p+=128)
                if (p+tid < T*9) xs[buf][p+tid] = src[p+tid];
        }
        __syncthreads();
#pragma unroll
        for (U g=0; g<4; ++g) {
#pragma unroll
            for (U j=0; j<WT/16; ++j) {
                const V4 *b = (Reg ? src : xs[buf]) + (col+j*16+lane)*9;
                const float scale = __uint_as_float(b[0][g]);
                const I2 *v = reinterpret_cast<const I2 *>(b+1+2*g);
                I2 x0 = v[hi], x1 = v[2+hi];
#pragma unroll
                for (U i=0; i<WR/16; ++i) {
                    const U r = row+i*16;
                    I8 dot = {};
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a.codes[g][hi][r+lane], true, x0, dot, true);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a.codes[g][2+hi][r+lane], true, x1, dot, true);
                    F8 d;
                    __builtin_memcpy(&d, &a.scale[g][r+hi*8], sizeof(d));
                    sum[j][i] += __builtin_convertvector(dot,F8)*d*scale;
                }
            }
        }
        if constexpr (!Two) __syncthreads();
    }
#pragma unroll
    for (U j=0; j<WT/16; ++j) {
        const U t = base+col+j*16+lane;
        if (t>=n) continue;
#pragma unroll
        for (U i=0; i<WR/16; ++i) {
            const U r = row0+row+i*16+hi*8;
#pragma unroll
            for (U e=0; e<8; ++e)
                if (r+e<260) y[t*260+r+e] = sum[j][i][e];
        }
    }
}
} // namespace hcdown

// Exactly the mmq_q8 arguments, with static LDS and a 128x1 block.
#define HCDOWN_PROBE(name, R,T,WR,WT,Reg,Two) \
extern "C" __global__ __launch_bounds__(128) void hcxd_##name( \
        const unsigned char *w, const hcdown::V4 *x, float *y, unsigned k, \
        unsigned rows, unsigned n, unsigned pitch, const uint3 *tiles) { \
    if (k==8192 && rows==260 && !tiles && n<=pitch && pitch-n>=64) \
        hcdown::tile<R,T,WR,WT,Reg,Two>(w,x,y,n,pitch); \
}
HCDOWN_PROBE(small,  16,64,16,16, false,true)
HCDOWN_PROBE(square, 32,32,16,16, false,true)
HCDOWN_PROBE(rows,   64,32,32,16, false,true)
HCDOWN_PROBE(tokens, 32,64,32,16, false,true)
HCDOWN_PROBE(reg,    32,64,32,16, true, true)
HCDOWN_PROBE(single, 32,64,32,16, false,false)
HCDOWN_PROBE(wide,   64,64,32,32, false,true)
#undef HCDOWN_PROBE
#endif
