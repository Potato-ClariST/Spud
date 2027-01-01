#pragma once
// IQ2_S native superblocks. One thread reads 32 codes and applies the
// two K16 scales in exactly the same order and precision as p16::signs.
namespace spud::projection {
using spud_iq3_dense::U4;
using spud_iq3_dense::read;
using p16::H2;
using p16::half_at;
using p16::both;
using p16::byte_pairs;
using p16::signs;
using p16::WS;
template<bool Lut>
struct Two {
    U ids, signs8, high, scales;
    float d;
    __device__ static constexpr size_t row_bytes(U k){return size_t(k/256)*82;}
    __device__ __forceinline__ void fetch(
        const B* data,size_t stride,U row0,U rows,U col,U tid){
        const U group=(col%256)/32+tid%4;
        const B* p=data+size_t(min(row0+tid/4,rows-1))*stride+size_t(col/256)*82;
        ids=read<U>(p+2+4*group);
        signs8=read<U>(p+34+4*group);
        high=p[66+group];
        scales=p[74+group];
        d=half_at(p);
    }
    __device__ __forceinline__ void decode(U col,U tid,H (&tile)[8][64][16]){
        __shared__ H8 table[1024];
        __shared__ U4 flips[256];
        if constexpr(Lut){
            if (!col){
#pragma unroll
                for(U i=tid;i<1024;i+=256){
                    uint64_t w=iq2s_grid[i];
                    H2 v[4];
                    byte_pairs(U(w),v);
                    byte_pairs(U(w>>32),v+2);
#pragma unroll
                    for(U j=0;j<4;++j)v[j]-=H2{1024,1024};
                    table[i]=__builtin_bit_cast(H8,v);
                }
                const U b=tid*0x8001u;
                flips[tid]=U4{(b<<15)&0x80008000u,(b<<13)&0x80008000u,
                              (b<<11)&0x80008000u,(b<<9)&0x80008000u};
                __syncthreads();
            }
        }
#pragma unroll
        for(U j=0;j<4;++j){
            const U id=((ids>>(8*j))&255u)|(((high>>(2*j))&3u)<<8);
            const U mask=(signs8>>(8*j))&255u;
            const float scale=d*(float((scales>>(4*(j/2)))&15u)+.5f)*.25f;
            H8* dst=reinterpret_cast<H8*>(&tile[2*(tid%4)+j/2][tid/4][8*(j%2)]);
            if constexpr(Lut){
                const U s=__builtin_bit_cast(U,both(scale*WS));
                const U4 lanes=U4{s,s,s,s}^flips[mask];
                *dst=table[id]*__builtin_bit_cast(H8,lanes);
            } else {
                const uint64_t w=iq2s_grid[id];
                *dst=signs(U(w),U(w>>32),mask,scale);
            }
        }
    }
};

} // namespace spud::projection
