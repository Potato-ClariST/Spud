#pragma once
// Original-order dequantization. IQ codebooks from the vendored ggml
// ggml-common.h, Copyright (c) 2023-2026 the ggml authors, MIT.
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

#include "../dense_math.hpp"

namespace dense {
template<int Type> constexpr U bytes =
    Type == 10 ? 98 : Type == 11 ? 82 : Type == 12 ? 110 : Type == 4 ? 144 : 176;

// Eight contiguous columns in a native 256-element superblock.
template<int Type>
__device__ __forceinline__ void unpack(const B *p, U i, float (&y)[8]) {
    const U g=i/4, lane=i%4;
    const float d=fp16(p);
    if constexpr(Type==4 || Type==5) {
        const B *s=p+4;
        U a=g<4 ? (s[g]&63) : ((s[g+4]&15)|((s[g-4]>>6)<<4));
        U b=g<4 ? (s[g+4]&63) : ((s[g+4]>>4)|((s[g]>>6)<<4));
        float m=fp16(p+2)*float(b);
        #pragma unroll
        for(U j=0;j<8;j++) {
            U l=lane*8+j;
            U v=(p[bytes<Type>-128+(g/2)*32+l]>>(4*(g%2)))&15;
            if constexpr(Type==5) v|=((p[16+l]>>g)&1)<<4;
            y[j]=(d*float(a))*float(v)-m;
        }
    } else {
        U lo,hi,sign;
        float scale;
        if constexpr(Type==20 || Type==21) {
            const B *s=p+6+g*8;
            U v=U(s[0])|(U(s[1])<<8)|(U(s[2])<<16)|(U(s[3])<<24);
            U w=p[2+2*i]+256*p[3+2*i];
            uint64_t word=Type==20?iq2xxs_grid[p[2+8*g+lane]]:iq2xs_grid[w&511];
            lo=U(word);hi=U(word>>32);
            sign=ksigns_iq2xs[Type==20?((v>>(7*lane))&127):w>>9];
            if constexpr(Type==20)scale=d*((v>>28)+0.5f)*0.25f;
            else scale=d*(((p[66+g]>>(4*(lane/2)))&15)+0.5f)*0.25f;
        } else if constexpr(Type==10) {
            const B *s=p+66+4*g;
            U v=U(s[0])|(U(s[1])<<8)|(U(s[2])<<16)|(U(s[3])<<24);
            sign=ksigns_iq2xs[(v>>(7*lane))&127];
            scale=d*((v>>28)+0.5f)*0.5f;
            lo=iq3xxs_grid[p[2+i*2]];
            hi=iq3xxs_grid[p[3+i*2]];
        } else if constexpr(Type==11) {
            U index=p[2+i]+256*((p[66+g]>>(2*lane))&3);
            uint64_t word=iq2s_grid[index];
            lo=U(word);hi=U(word>>32);
            sign=p[34+i];
            scale=d*(((p[74+i/4]>>(4*((i/2)%2)))&15)+0.5f)*0.25f;
        } else {
            U upper=p[66+g]>>(2*lane);
            lo=iq3s_grid[p[2+2*i]+256*(upper&1)];
            hi=iq3s_grid[p[3+2*i]+128*(upper&2)];
            sign=p[74+i];
            scale=d*float(1+2*((p[106+g/2]>>(4*(g%2)))&15));
        }
        #pragma unroll
        for(U k=0;k<8;k++){
            int mag=((k<4?lo:hi)>>(8*(k%4)))&255;
            y[k]=scale*float((sign&(1u<<k))?-mag:mag);
        }
    }
}


__device__ int bits(const B*p,U i,U n,U width){
    U per=8/width;
    return (p[i/(n*per)*n+i%n]>>(i/n%per*width))&((1<<width)-1);
}
// IQ1 packs eight ternary values per grid row, stored as 0, 1 and 2. All
// factors are small multiples of 1/8, so only the scale product can round.
__device__ __forceinline__ float ternary(U grid,U i,bool negative){
    return int((grid>>(8*(i%4)+4*(i/4)))&15)-1+(negative?-0.125f:0.125f);
}
__device__ float iq1(const B*p,U i,bool wide){
    U g=i/32,lane=i/8%4,half=i/16%2;
    if(!wide){
        U h=p[34+2*g]|(U(p[35+2*g])<<8);
        float d=fp16(p)*float(2*((h>>12)&7)+1);
        return d*ternary(iq1s_grid_gpu[p[2+i/8]|(((h>>(3*lane))&7)<<8)],i%8,h>>15);
    }
    U high=(p[32+i/16]>>(4*(i/8%2)))&15,h=p[48+2*(g/2)]|(U(p[49+2*(g/2)])<<8);
    U scale=(p[49]>>4)|(U(p[51]>>4)<<4)|(U(p[53]>>4)<<8)|(U(p[55]>>4)<<12);
    float d=__half2float(__ushort_as_half(scale))*float(2*((h>>(3*(half+2*(g%2))))&7)+1);
    return d*ternary(iq1s_grid_gpu[p[i/8]|((high&7)<<8)],i%8,high>>3);
}
// Unsigned E4M3 group scale. The FP4 table holds doubled magnitudes.
__device__ float nvfp4(const B*p,U i){
    U c=p[i/16],e=c>>3,m=c&7;
    float d=c>126?NAN:e?__uint_as_float(((e+119)<<23)|(m<<20)):float(m)*0x1p-10f;
    return d*kvalues_fp4[bits(p+4+8*(i/16),i%16,8,4)];
}
__device__ float load(const B*p,U i,U type){
    switch(type){
    case 0:return reinterpret_cast<const float*>(p)[i];
    case 1:return fp16(p+i*2);
    case 2:return __uint_as_float(U(reinterpret_cast<const unsigned short*>(p)[i])<<16);
    case 3:return fp16(p)*int((signed char)p[2+i]);
    case 9:return *reinterpret_cast<const float*>(p)*int((signed char)p[4+i]);
    case 6:return fp16(p+208)*int((signed char)p[192+i/16])*(bits(p,i,64,4)+16*bits(p+128,i,32,2)-32);
    case 7:return fp16(p)*(bits(p+4,i/32,1,4)+16*bits(p+2,i/32,1,2)-32)*kvalues_iq4nl[bits(p+8,i,16,4)];
    case 8:return fp16(p)*kvalues_iq4nl[bits(p+2,i,16,4)];
    case 13:return fp16(p)*(bits(p+2,i,16,4)-8);
    case 14:return fp16(p)*bits(p+4,i,16,4)+fp16(p+2);
    case 15:return fp16(p)*(bits(p+6,i,16,4)+16*bits(p+2,i,1,1)-16);
    case 16:return fp16(p)*(bits(p+8,i,16,4)+16*bits(p+4,i,1,1))+fp16(p+2);
    case 17:return fp16(p+80)*(p[i/16]&15)*bits(p+16,i,32,2)-fp16(p+82)*(p[i/16]>>4);
    case 18:return fp16(p+108)*(bits(p+96,i/16,8,4)+16*bits(p+104,i/16,4,2)-32)
                                    *(bits(p+32,i,32,2)+4*bits(p,i,32,1)-4);
    case 19:return __uint_as_float(*p<2?0x200000u<<*p:U(*p-1)<<23)*kvalues_fp4[bits(p+1,i,16,4)];
    case 22:return iq1(p,i,false);
    case 23:return iq1(p,i,true);
    case 24:return nvfp4(p,i);
    case 25:return spud_quant::Low<25>::load(p,i);
    case 26:return spud_quant::Low<26>::load(p,i);
    case 27:return spud_quant::Low<27>::load(p,i);
    case 28:return spud_quant::Low<28>::load(p,i);
    default:{
        float y[8];
        switch(type){
#define IQ(t) case t:unpack<t>(p,i/8,y);break;
        IQ(4) IQ(5) IQ(10) IQ(11) IQ(12) IQ(20) IQ(21)
#undef IQ
        default:return NAN;
        }
        return y[i%8];
    }}
}

// Rows of a token table in any encoding, each `copies` times for the residual
// streams of Qwen4. Without `ids` up to four tokens arrive inline. The first stands in for
// an ID of ~0, a draft whose logits the host has yet to reject. NaN marks any
// other ID outside the table.
KERNEL void embed_rows(const B*w,const U*ids,U token,float*out,U type,U k,U n,U block,U size,U copies,
                       U second,U third,U fourth){
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=k)return;
    const U row=blockIdx.y;
    U id=ids?ids[row]:(row==0?token:row==1?second:row==2?third:fourth);
    if(ids && id==~0u)id=token;
    const float v=id>=n?NAN:load(w+((size_t(id)*k+i)/block)*size,(size_t(id)*k+i)%block,type);
    out+=size_t(blockIdx.y)*copies*k+i;
    for(U s=0;s<copies;++s)out[size_t(s)*k]=v;
}

// Read independent columns ahead while retaining the original per-lane
// FMA sequence. Small output matrices have too few waves to hide serial loads.
template<U Type>
__device__ __forceinline__ float float_dot(const B *w, const float *x, U k, U lane) {
    float sum = 0.f;
    U i = lane;
    for (; i + 15 * 32 < k; i += 16 * 32) {
#pragma unroll
        for (U j = 0; j < 16; ++j) {
            const U p = i + j * 32;
            const float v = Type == 0 ? reinterpret_cast<const float *>(w)[p]
                          : Type == 1 ? fp16(w + p*2)
                          : __uint_as_float(U(reinterpret_cast<const unsigned short *>(w)[p]) << 16);
            sum = fmaf(v, x[p], sum);
        }
    }
    for (; i < k; i += 32) sum = fmaf(load(w, i, Type), x[i], sum);
    return sum;
}

KERNEL void op_float(const B*w,const float*x,float*y,U type,U k,U n){
    U row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=n)return;
    w+=size_t(row)*k*(type?2:4);
    x+=size_t(blockIdx.y)*k;
    float a = type == 0 ? float_dot<0>(w,x,k,lane)
            : type == 1 ? float_dot<1>(w,x,k,lane) : float_dot<2>(w,x,k,lane);
    a=wave_sum(a);
    if(!lane)y[size_t(blockIdx.y)*n+row]=a;
}
}

// Q8_K has no upstream MMQ specialization. Reuse eight activation rows
// per 256-code block and accumulate integer partials with their own scales.
KERNEL void op_q8k_tile(const unsigned char*w,const unsigned char*x,float*y,U k,U n,U rows){
    U lane=threadIdx.x;
    float acc[8]={};
    for(U b=0;b<k/256;b++){
        const unsigned char*block=w+(size_t(blockIdx.x)*(k/256)+b)*292;
        float scale=*reinterpret_cast<const float*>(block);
        const signed char*codes=reinterpret_cast<const signed char*>(block+4+lane*8);
        #pragma unroll
        for(U j=0;j<8;j++){
            U row=blockIdx.y*8+j;
            if(row>=rows)break;
            const unsigned char*a=x+(row*(k/32)+b*8+lane/4)*36;
            auto v=reinterpret_cast<const signed char*>(a+4+lane%4*8);
            int sum=0;
            #pragma unroll
            for(U i=0;i<8;i++)sum+=int(codes[i])*v[i];
            acc[j]+=sum*scale*dense::fp16(a);
        }
    }
    for(U j=0;j<8;j++){
        U row=blockIdx.y*8+j;
        if(row>=rows)break;
        float v=wave_sum(acc[j]);
        if(!lane)y[row*n+blockIdx.x]=v;
    }
}
