// Lossless in-place transposition of 32 GGUF blocks. Each wave reads
// adjacent eight-byte codes and adjacent metadata. The original dot functions
// still do the arithmetic, with one lane's fields supplied in registers.
KERNEL void iq_repack(Byte *w, U size, U restore) {
    __shared__ Byte tile[32*98];
    w += size_t(blockIdx.x)*size*32;
    for (U i=threadIdx.x; i<size*32; i+=256) tile[i]=w[i];
    __syncthreads();
    U t=threadIdx.x, b=t/8, lane=t%8;
    auto move = [&](U raw,U packed,U n){
        for(U j=0;j<n;++j) {
            if(restore) w[b*size+raw+j]=tile[packed+j];
            else w[packed+j]=tile[b*size+raw+j];
        }
    };
    if(!lane) move(0,32*(size-2)+2*b,2);
    if(size==98){
        move(2+8*lane,8*t,8);
        move(66+4*lane,2048+4*t,4);
    }else{
        move(2+4*lane,8*t,4);
        move(34+4*lane,8*t+4,4);
        move(66+lane,2048+2*t,1);
        move(74+lane,2048+2*t+1,1);
    }
}

template<bool Three>
__device__ __forceinline__ float iq_lane(const Byte *w, const block_q8_1 *x, U index, U lane){
    constexpr U size=Three?98:82;
    w+=size_t(index/32)*32*size;
    U b=index%32, t=b*8+lane;
    if constexpr(Three){
        block_iq3_xxs v;
        __builtin_memcpy(&v.d,w+32*96+2*b,2);
        __builtin_memcpy(v.qs,w+8*t,8);
        __builtin_memcpy(v.qs+64,w+2048+4*t,4);
        return vec_dot_iq3_xxs_q8_1(&v,x+lane,0,0);
    }else{
        block_iq2_s v;
        __builtin_memcpy(&v.d,w+32*80+2*b,2);
        __builtin_memcpy(v.qs,w+8*t,4);
        __builtin_memcpy(v.qs+32,w+8*t+4,4);
        v.qh[0]=w[2048+2*t];
        v.scales[0]=w[2049+2*t];
        return vec_dot_iq2_s_q8_1(&v,x+lane,0,0);
    }
}
template<bool Three,bool Pair>
__device__ __forceinline__ void iq_mmv(const Byte *w,const Byte *up,const block_q8_1 *x,float *out,U k){
    U lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
    float a=0.f,b=0.f;
    #pragma unroll 2
    for(U i=lane/8;i<k/256;i+=4){
        a+=iq_lane<Three>(w,x+i*8,row*(k/256)+i,lane%8);
        if constexpr(Pair)b+=iq_lane<Three>(up,x+i*8,row*(k/256)+i,lane%8);
    }
    a=wave_sum(a);
    if constexpr(Pair)b=wave_sum(b);
    if(!lane)out[row]=Pair?(a*dense::sigmoid(a))*b:a;
}
KERNEL void iq_decode(const Byte *w,const Byte *up,const block_q8_1 *x,float *out,U k,U size){
    if(size==98){
        if(up)iq_mmv<true,true>(w,up,x,out,k);
        else iq_mmv<true,false>(w,up,x,out,k);
    }else{
        if(up)iq_mmv<false,true>(w,up,x,out,k);
        else iq_mmv<false,false>(w,up,x,out,k);
    }
}
