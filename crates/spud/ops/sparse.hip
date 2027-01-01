// DSA Sparse Attention & Lightning Indexer for NemoChonk.
// Indexer equation follows MIT llama.cpp 80ca635e13fe0baadbb82861e5937b0400ce7ba2
// ggml_compute_forward_lightning_indexer. The selection is in ops/pages.hip.
namespace dense {
constexpr U IDX_DIM = 128;
constexpr U IDX_HEADS = 4;

KERNEL void op_idx_stage(const float*k,__half*pending){
    U d=blockIdx.x*blockDim.x+threadIdx.x;
    if(d>=IDX_DIM)return;
    U row=blockIdx.y;
    pending[size_t(row)*IDX_DIM+d]=__float2half(k[size_t(row)*IDX_DIM+d]);
}

// Compute Lightning Indexer scores:
// score(t, pos) = sum_{h=0..3} max(0, dot(iq[t, h], idx_k[pos])) * (iw[t, h] * scale)
// for pos <= first + t, else -INFINITY.
// Grid: (ceil(total_len / 64), batch_rows), block: 128 (4 waves, 1 wave per 16 positions).
KERNEL void op_dsa_score(
        const float*iq,const float*iw,
        const __half*live_k,const __half*pending_k,
        float*scores,U first,U row_offset,U total_len,U scale_bits){
    U row=blockIdx.y;
    U qpos=first+row_offset+row;
    U lane=threadIdx.x%32;
    U wave=threadIdx.x/32;
    U pos=blockIdx.x*64+wave*16+(lane/2);
    if(pos>=total_len)return;
    if(pos>qpos){
        if((lane&1)==0)scores[size_t(row)*total_len+pos]=-INFINITY;
        return;
    }
    const __half*kp=pos>=first?pending_k+size_t(pos-first)*IDX_DIM:live_k+size_t(pos)*IDX_DIM;
    const float*qp=iq+size_t(row_offset+row)*IDX_HEADS*IDX_DIM;
    const float*wp=iw+size_t(row_offset+row)*IDX_HEADS;
    float sc=__uint_as_float(scale_bits);
    float acc=0.f;
    U half_off=(lane&1)*64;
    #pragma unroll
    for(U h=0;h<IDX_HEADS;h++){
        float dot=0.f;
        const float*qh=qp+h*IDX_DIM+half_off;
        const __half*kh=kp+half_off;
        // Keep the original FP32 FMA order on both halves of each key.
        #pragma unroll
        for(U d=0;d<64;d+=8){
            __half v[8];
            __builtin_memcpy(v,kh+d,16);
            #pragma unroll
            for(U j=0;j<8;j++)dot=fmaf(qh[d+j],__half2float(v[j]),dot);
        }
        dot+=__shfl_xor(dot,1,32);
        if((lane&1)==0){
            float w=wp[h]*sc;
            acc=fmaf(fmaxf(dot,0.f),w,acc);
        }
    }
    if((lane&1)==0)scores[size_t(row)*total_len+pos]=acc;
}
}
