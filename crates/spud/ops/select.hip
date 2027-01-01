#include "../kernels/shared/selection/topk.hpp"

namespace dense {
using spud::selection::Pair;
using spud::selection::best;
using spud::selection::block_best;
KERNEL void op_penalty(float*x,const uint2*counts,U n,U freq,U presence){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        // Match the host's separate multiplication and addition.
        float scaled=__fmul_rn(float(counts[i].y),__uint_as_float(freq));
        x[counts[i].x]-=scaled+__uint_as_float(presence);
    }
}
KERNEL void op_top(float*x,Pair*out,U n,U k,U temp){
    spud::selection::top_strided(x, out, n, k, temp);
}

KERNEL void op_top_rows(const float *x, Pair *out, U n, U k, U temp) {
    spud::selection::top_rows<spud::selection::Pairs<false>, 8>(x, out, n, k, temp);
}
#ifdef SPUD_MATRIX_TRIAL
KERNEL void op_top_decode(const float *x, Pair *out, U n, U k, U temp) {
    spud::selection::top_rows<spud::selection::Pairs<true>, 8>(x, out, n, k, temp);
}
#endif

__device__ __forceinline__ void draw_one(const Pair*in,U*id,U blocks,U k,U top,U minimum,U uniform){
    __shared__ Pair list[1024];
    const U t=threadIdx.x;
    spud::selection::merge_lists(in, list, blocks, k);
    if(t)return;
    U valid=0;
    while(valid<k&&list[valid].id!=~0u)valid++;
    if(valid<=1){*id=list[0].id;return;}
    float m=list[0].score,p=__uint_as_float(top),minp=__uint_as_float(minimum);
    if(!isfinite(m)){*id=~0u;return;}
    if(p<=0){*id=list[0].id;return;}
    if(p<1){
        double sum=0;
        for(U i=0;i<valid;i++)sum+=expf(list[i].score-m);
        float mass=0;
        for(U i=0;i<valid;i++){
            mass+=float(expf(list[i].score-m)/sum);
            if(mass>=p){valid=i+1;break;}
        }
    }
    if(minp>0)while(valid>1&&list[valid-1].score<m+logf(minp))valid--;
    double sum=0,acc=0;
    for(U i=0;i<valid;i++)sum+=exp(double(list[i].score)-m);
    for(U i=0;i<valid;i++){
        acc+=exp(double(list[i].score)-m);
        if(acc>=sum*__uint_as_float(uniform)){*id=list[i].id;return;}
    }
    *id=list[valid-1].id;
}
KERNEL void op_draw(const Pair*in,U*id,U blocks,U k,U top,U minimum,U uniform) {
    draw_one(in,id,blocks,k,top,minimum,uniform);
}
KERNEL void op_draw_rows(const Pair*in,U*id,U blocks,U k,U top,U minimum,
                         U u0,U u1,U u2,U u3,U u4,U u5,U u6,U u7) {
    const U row = blockIdx.x;
    if(row>=8)return;
    const U draws[] = {u0,u1,u2,u3,u4,u5,u6,u7};
    draw_one(in+row*blocks*k,id+row,blocks,k,top,minimum,draws[row]);
}
KERNEL void op_route(const float*x,unsigned short*ids,float*weights,U count,U k,U sigmoid_mode){
    if(blockDim.x!=256||k>16)return;
    U t=threadIdx.x;
    __shared__ Pair top[16];
    x+=blockIdx.x*count;
    for(U j=0;j<k;j++){
        Pair a={-INFINITY,~0u};
        for(U i=t;i<count;i+=256){
            bool used=false;
            for(U m=0;m<j;m++)used|=top[m].id==i;
            if(isnan(x[i])||x[i]==INFINITY)a={INFINITY,~0u};
            else if(!used&&x[i]!=-INFINITY)a=best(a,{x[i],i});
        }
        a=block_best(a);
        if(!t)top[j]=a;
        __syncthreads();
    }
    if(t<k){
        float mass=0,v=0;
        for(U j=0;j<k;j++){
            float w=sigmoid_mode?sigmoid(top[j].score):expf(top[j].score-top[0].score);
            mass+=w;if(t==j)v=w;
        }
        // Pad exhausted selections with a valid, zero-weight route. An
        // entirely masked or poisoned row is rejected through NaN weights.
        ids[blockIdx.x*k+t]=top[t].id==~0u?top[0].id:top[t].id;
        weights[blockIdx.x*k+t]=top[0].id==~0u||mass<=0?NAN:v/mass;
    }
}
// Biased top-k router for NemoChonk (512 choose 10, score/logit bias, unbiased renorm).
// NaN or +INFINITY in logits/bias sets all weights to NAN.
KERNEL void op_route_biased(
        const float*logits,const float*bias,
        unsigned short*ids,float*weights,
        U count,U k,U scale_bits,U flags,U *record){
    const bool use_sigmoid=(flags&1u)!=0;
    const bool norm=(flags&2u)!=0;
    const bool bias_on_logits=(flags&4u)!=0;
    const float scale=__uint_as_float(scale_bits);
    if(blockDim.x!=256||k>16)return;
    U t=threadIdx.x;
    __shared__ Pair top[16];
    __shared__ float top_unbiased[16];
    logits+=size_t(blockIdx.x)*count;
    U local_bad=0;
    for(U i=t;i<count;i+=256){
        float v=logits[i];
        float b=bias?bias[i]:0.f;
        if(isnan(v)||v==INFINITY||isnan(b)||isinf(b))local_bad=1;
    }
    if(__syncthreads_or(local_bad)){
        if(t<k){
            ids[size_t(blockIdx.x)*k+t]=0;
            weights[size_t(blockIdx.x)*k+t]=NAN;
            if(record) record[blockIdx.x*k+t]=~0u;
        }
        return;
    }
    float max_logit=-INFINITY;
    if(!use_sigmoid){
        Pair mx={-INFINITY,~0u};
        for(U i=t;i<count;i+=256)if(logits[i]!=-INFINITY)mx=best(mx,{logits[i],i});
        mx=block_best(mx);
        max_logit=mx.score;
    }
    // A short router fits two candidates per lane. Compute their biased
    // scores once and invalidate the winning ID in registers on every wave.
    const Pair empty={-INFINITY,~0u};
    Pair local[2]={empty,empty};
    if(count<=512){
#pragma unroll
        for(U z=0;z<2;++z){
            U i=t+256*z;
            if(i<count && logits[i]!=-INFINITY){
                float l=logits[i];
                float p=use_sigmoid?sigmoid(l):expf(l-max_logit);
                local[z]={(bias_on_logits?l:p)+(bias?bias[i]:0.f),i};
            }
        }
    }
    for(U j=0;j<k;j++){
        Pair a=best(local[0],local[1]);
        if(count>512)for(U i=t;i<count;i+=256){
            bool used=false;
            for(U m=0;m<j;m++)used|=(top[m].id==i);
            if(!used&&logits[i]!=-INFINITY){
                float l=logits[i];
                float p=use_sigmoid?sigmoid(l):expf(l-max_logit);
                float sel=(bias_on_logits?l:p)+(bias?bias[i]:0.f);
                a=best(a,{sel,i});
            }
        }
        a=block_best(a);
        if(local[0].id==a.id)local[0]=empty;
        if(local[1].id==a.id)local[1]=empty;
        if(!t){
            top[j]=a;
            if(a.id<count){
                float l=logits[a.id];
                top_unbiased[j]=use_sigmoid?sigmoid(l):expf(l-max_logit);
            }else{
                top_unbiased[j]=0.f;
            }
        }
        __syncthreads();
    }
    if(t<k){
        float mass=0.f;
        for(U j=0;j<k;j++)mass+=top_unbiased[j];
        U id=top[t].id;
        ids[size_t(blockIdx.x)*k+t]=id==~0u?0:static_cast<unsigned short>(id);
        float w=top[0].id==~0u?NAN:(norm?(mass>0.f?top_unbiased[t]/mass*scale:NAN):top_unbiased[t]*scale);
        weights[size_t(blockIdx.x)*k+t]=w;
        if(record) record[blockIdx.x*k+t]=isfinite(w)?ids[blockIdx.x*k+t]:~0u;
    }
}
}
