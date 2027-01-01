#pragma once
// Rebuild just four Q4_K scale pairs for this K128 panel from the 16 byte
// superblock header. No live array of eight scale/min pairs across WMMA.
namespace spud::projection {
struct ShortQ4 {
    using H = p16::H;
    p16::Unit<p16::Q4_K,128> stripe;
    __device__ static constexpr size_t row_bytes(U cols) {return size_t(cols/256)*144;}
    __device__ __forceinline__ void fetch(const p16::B *data,size_t stride,U row0,U rows,U col,U tid) {
        const auto *p=data+size_t(min(row0+tid/4,rows-1))*stride+size_t(col/256)*144;
        stripe.fetch(p,tid%4,(col%256)/32);
    }
    __device__ __forceinline__ void decode(U col,U tid,H (&tile)[8][64][16]) {
        const U part=tid%4;
        const U h0=stripe.head[1],h1=stripe.head[2],h2=stripe.head[3];
        const bool second=col%256!=0;
        const U s=second ? (h2&0x0f0f0f0fu)|((h0>>2)&0x30303030u) : h0&0x3f3f3f3fu;
        const U m=second ? ((h2>>4)&0x0f0f0f0fu)|((h1>>2)&0x30303030u) : h1&0x3f3f3f3fu;
        const auto scales=__builtin_bit_cast(p16::H2,int(stripe.head[0]));
#pragma unroll
        for(U i=0;i<4;++i){
            stripe.s[i]=p16::both(float(scales[0])*p16::WS*float((s>>(8*i))&255u));
            stripe.c[i]=p16::both(-float(scales[1])*p16::WS*float((m>>(8*i))&255u));
            *reinterpret_cast<p16::H8*>(&tile[2*i+part/2][tid/4][8*(part%2)])=stripe.columns(part,0,i);
        }
    }
};
}
