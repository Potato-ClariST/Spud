#pragma once
// Include after the p16 format helpers. Dense IQ3 only, on the same
// 16-column activation panels and FP32 output ABI as p16_any_10/12.
namespace spud_iq3_dense {
using namespace p16;
using p16::H;
using U2 = U __attribute__((ext_vector_type(2)));
using U4 = U __attribute__((ext_vector_type(4)));

template<class V>
__device__ __forceinline__ V read(const void* p) {
    // Superblock strides are 98 and 110 bytes. No vector alignment assumed.
    V value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

struct alignas(8) Four {
    H2 lo, hi;
};

template<U Q>
struct Tables {
    static constexpr U N = Q == 10 ? 256 : 512;
    Four magnitude[N];
    U4 sign[N/2];

    template<U Threads>
    __device__ __forceinline__ void fill(U tid) {
#pragma unroll
        for (U i = tid; i < N; i += Threads) {
            H2 v[2];
            if constexpr (Q == 10) byte_pairs(iq3xxs_grid[i], v);
            else byte_pairs(iq3s_grid[i], v);
            magnitude[i] = {v[0]-H2{1024,1024}, v[1]-H2{1024,1024}};
        }
#pragma unroll
        for (U i = tid; i < N/2; i += Threads) {
            const U bits = (Q == 10 ? U(ksigns_iq2xs[i]) : i)*0x8001u;
            sign[i] = U4{(bits << 15) & 0x80008000u, (bits << 13) & 0x80008000u,
                         (bits << 11) & 0x80008000u, (bits << 9) & 0x80008000u};
        }
    }

    __device__ __forceinline__ H8 eight(U i, U j, U mask, U scale) const {
        const Four a = magnitude[i], b = magnitude[j];
        const U4 flip = sign[mask];
        // The rounded scale gets the sign, as in p16::signs. In particular,
        // no bit_cast directly takes the subscript of an ext_vector_type.
        const H2 out[4] = {
            a.lo * __builtin_bit_cast(H2, scale ^ flip[0]),
            a.hi * __builtin_bit_cast(H2, scale ^ flip[1]),
            b.lo * __builtin_bit_cast(H2, scale ^ flip[2]),
            b.hi * __builtin_bit_cast(H2, scale ^ flip[3])
        };
        return __builtin_bit_cast(H8, out);
    }
};

// Each thread fetches one or two contiguous K32 groups from a single
// output row. Keep the next superblock compressed while WMMA consumes LDS.
template<U Q, U Rows, U Seg, U Threads, bool Cached>
struct Decoder {
    static_assert(Q == 10 || Q == 12);
    static constexpr U Groups = Rows*Seg/(Threads*32);
    static constexpr U PerRow = Threads/Rows;
    static_assert((Groups == 1 || Groups == 2) && PerRow*Groups*32 == Seg);
    static constexpr U Bytes = Q == 10 ? 98 : 110;
    using Indices = std::conditional_t<Groups == 2, U4, U2>;
    using Bits = std::conditional_t<Groups == 2, U2, U>;
    Indices ids;
    Bits bits;
    float base;
    U high, scale;

    __device__ static constexpr size_t row_bytes(U k) { return size_t(k/256)*Bytes; }
    __device__ __forceinline__ void fetch(
        const B* data, size_t stride, U row0, U rows, U col, U tid) {
        const U row = min(row0+tid/PerRow, rows-1);
        const U group = (col%256)/32 + (tid%PerRow)*Groups;
        const B* p = data + size_t(row)*stride + size_t(col/256)*Bytes;
        ids = read<Indices>(p + 2 + 8*group);
        bits = read<Bits>(p + (Q == 10 ? 66 : 74) + 4*group);
        base = half_at(p);
        if constexpr (Q == 12) {
            if constexpr (Groups == 2) high = read<unsigned short>(p + 66 + group);
            else high = p[66+group];
            scale = U(p[106+group/2]) >> (4*(group%2));
        }
    }

    __device__ __forceinline__ void decode(U col, U tid, H (&tile)[Seg/16][Rows][16]) {
        __shared__ Tables<Q> lut;
        if constexpr (Cached) {
            if (!col) {
                lut.template fill<Threads>(tid);
                __syncthreads();
            }
        }
        const U row = tid/PerRow, first = (tid%PerRow)*Groups;
#pragma unroll
        for (U g = 0; g < Groups; ++g) {
            U signs;
            if constexpr (Groups == 2) signs = bits[g];
            else signs = bits;
            float d;
            if constexpr (Q == 10) d = base*(float(signs >> 28) + .5f)*.5f;
            else d = base*float(1u+2u*((scale >> (4*g)) & 15u));
            const U rounded = __builtin_bit_cast(U, both(d*WS));
#pragma unroll
            for (U part = 0; part < 4; ++part) {
                const U pair = ids[2*g+part/2] >> (16*(part%2));
                U i = pair & 255u, j = (pair >> 8) & 255u, mask;
                if constexpr (Q == 10) {
                    mask = (signs >> (7*part)) & 127u;
                } else {
                    const U top = high >> (8*g + 2*part);
                    i |= (top & 1u) << 8;
                    j |= (top & 2u) << 7;
                    mask = (signs >> (8*part)) & 255u;
                }
                H8* dst = reinterpret_cast<H8*>(&tile[2*(first+g)+part/2][row][8*(part%2)]);
                if constexpr (Cached) *dst = lut.eight(i,j,mask,rounded);
                else if constexpr (Q == 10)
                    *dst = p16::signs(iq3xxs_grid[i],iq3xxs_grid[j],ksigns_iq2xs[mask],d);
                else *dst = p16::signs(iq3s_grid[i],iq3s_grid[j],mask,d);
            }
        }
    }
};
}

#ifndef SPUD_IQ_STREAM_ONLY
#define SPUD_IQD(name,Q,R,T,W,S,cache,full) \
KERNEL __launch_bounds__(32*W) void name( \
    const unsigned char* data, const _Float16* x, float* out, U rows, U cols, U count, U first) { \
    using D = spud_iq3_dense::Decoder<Q,16*R,S,32*W,cache>; \
    p16::dense<D,R,T,W,S,full>(data,x,out,rows,cols,count,first); \
}
#define SPUD_IQD_SET(Q) \
SPUD_IQD(iqd_raw_##Q,  Q,4,4, 8,256,false,false) \
SPUD_IQD(iqd_lut_##Q,  Q,4,4, 8,256,true, false) \
SPUD_IQD(iqd_half_##Q, Q,4,4, 8,128,true, false) \
SPUD_IQD(iqd_wide_##Q, Q,4,4,16,256,true, false) \
SPUD_IQD(iqd_slim_##Q, Q,2,8, 8,256,true, false) \
SPUD_IQD(iqd_small_##Q,Q,2,4, 8,256,true, false) \
SPUD_IQD(iqd_half_##Q##_full,Q,4,4,8,128,true,true)
SPUD_IQD_SET(10)
SPUD_IQD_SET(12)
#undef SPUD_IQD_SET
#undef SPUD_IQD
#endif
