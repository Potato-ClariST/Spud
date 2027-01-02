#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include "wave.hpp"
// Fixed Qwen4 vision encoder. The resident stream owns the scratch
// workspace until the final projected rows have been copied to the host.
namespace vision {
constexpr U D=1152, H=72;

__device__ inline float load(const void *w, U i, U bf16) {
    return bf16 ? __uint_as_float(U(static_cast<const unsigned short*>(w)[i])<<16)
                : static_cast<const float*>(w)[i];
}

// X[N,K] * W[M,K]^T. All K in the v1 graph are multiples of 16.
// A workgroup computes 64 by 64 outputs with FP32 accumulation.
KERNEL void vision_linear(const float *x, const void *w, const float *bias,
                           float *y, U n, U k, U m, U bf16, U residual, U gelu) {
    __shared__ float a[64][17], b[64][17];
    U tid=threadIdx.x, r=tid/16, c=tid%16;
    U row=blockIdx.y*64, col=blockIdx.x*64;
    float acc[4][4]={};
    for (U p=0;p<k;p+=16) {
        #pragma unroll
        for (U j=0;j<64;j+=16) {
            U i=r+j;
            a[i][c]=row+i<n ? x[(row+i)*k+p+c] : 0.f;
            b[i][c]=col+i<m ? load(w,(col+i)*k+p+c,bf16) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (U d=0;d<16;++d) {
            #pragma unroll
            for (U i=0;i<4;++i) {
                #pragma unroll
                for (U j=0;j<4;++j)
                    acc[i][j]+=a[r+i*16][d]*b[c+j*16][d];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (U i=0;i<4;++i) {
        #pragma unroll
        for (U j=0;j<4;++j) {
            U u=row+r+i*16, v=col+c+j*16;
            if (u<n && v<m) {
                float z=acc[i][j]+bias[v];
                if (gelu) z*=0.5f*(1.f+tanhf(0.7978846f*(z+0.044715f*z*z*z)));
                if (residual) z+=y[u*m+v];
                y[u*m+v]=z;
            }
        }
    }
}

__device__ inline U px(U i,U w) {return i/4%w*2+i%2;}
__device__ inline U py(U i,U w) {return i/4/w*2+(i/2)%2;}

KERNEL void vision_position(float *x,const float *pos,U w,U h) {
    if (!w || !h) return;
    U i=blockIdx.x/(D/128), j=blockIdx.x%(D/128)*128+threadIdx.x;
    float u=47.f*px(i,w)/(2*w-1), v=47.f*py(i,w)/(2*h-1);
    U l=U(u), t=U(v), r=min(l+1,47u), b=min(t+1,47u);
    float dx=u-l, dy=v-t;
    pos+=j;
    float top=pos[(t*48+l)*D]*(1-dx)+pos[(t*48+r)*D]*dx;
    float bottom=pos[(b*48+l)*D]*(1-dx)+pos[(b*48+r)*D]*dx;
    x[i*D+j]+=top*(1-dy)+bottom*dy;
}

KERNEL void vision_norm(const float *x,const float *scale,const float *bias,float *out) {
    U base=blockIdx.x*D;
    float sum=0.f;
    for (U j=threadIdx.x;j<D;j+=256) sum+=x[base+j];
    float mean=total(sum)/D;
    float sq=0.f;
    for (U j=threadIdx.x;j<D;j+=256) {
        float v=x[base+j]-mean;
        sq+=v*v;
    }
    float inv=rsqrtf(total(sq)/D+1.e-6f);
    for (U j=threadIdx.x;j<D;j+=256)
        out[base+j]=(x[base+j]-mean)*inv*scale[j]+bias[j];
}

// Each pair rotates half a head apart. The two axes use independent
// frequency sequences, in 2x2 spatial merger order.
KERNEL void vision_rope(float *qkv,U w) {
    U i=blockIdx.x;
    for (U j=threadIdx.x;j<36;j+=64) {
        U p=j<18 ? py(i,w) : px(i,w);
        float theta=p*powf(10000.f,-float(j%18)/18.f);
        float s=sinf(theta), c=cosf(theta);
        for (U a=i*3*D+j;a<i*3*D+2*D;a+=H) {
            float x=qkv[a],y=qkv[a+36];
            qkv[a]=x*c-y*s;
            qkv[a+36]=x*s+y*c;
        }
    }
}

// Large images use one wave per query and head. Maintain the exact global
// softmax incrementally instead of materializing an N by N score matrix.
// Dispatch a bounded group of queries per launch for cancellation.
KERNEL void vision_attention_long(const float *qkv,float *out,U n,U first) {
    U i=first+blockIdx.x/16, head=blockIdx.x%16, lane=threadIdx.x;
    const float *q=qkv+i*3*D+head*H;
    float peak=-INFINITY, mass=0.f, acc[3]={};
    for(U j=0;j<n;++j){
        const float *k=qkv+j*3*D+D+head*H;
        float dot=q[lane]*k[lane]+q[lane+32]*k[lane+32];
        if(lane<8)dot+=q[lane+64]*k[lane+64];
        float score=wave_sum(dot)*rsqrtf(float(H));
        float next=fmaxf(peak,score), scale=expf(peak-next), p=expf(score-next);
        #pragma unroll
        for(U a=0;a<3;++a)if(lane+32*a<H)
            acc[a]=fmaf(p,k[D+lane+32*a],acc[a]*scale);
        mass=mass*scale+p;
        peak=next;
    }
    #pragma unroll
    for(U a=0;a<3;++a)if(lane+32*a<H)
        out[i*D+head*H+lane+32*a]=acc[a]/mass;
}

// Keep the shared score row fast path for up to 256 merged tokens.
KERNEL void vision_attention(const float *qkv,float *out,U n) {
    if (!n || n > 1024 || blockIdx.y >= n) return;
    __shared__ float scores[1024], peaks[8];
    U head=blockIdx.x, i=blockIdx.y, t=threadIdx.x, lane=t%32;
    const float *q=qkv+i*3*D+head*H;
    float peak=-INFINITY;
    for (U p=t/32;p<n;p+=8) {
        const float *k=qkv+p*3*D+D+head*H;
        float dot=q[lane]*k[lane]+q[lane+32]*k[lane+32];
        if (lane<8) dot+=q[lane+64]*k[lane+64];
        float score=wave_sum(dot)*rsqrtf(float(H));
        if (!lane) scores[p]=score;
        peak=fmaxf(peak,score);
    }
    if (!lane) peaks[t/32]=peak;
    __syncthreads();
    peak=peaks[0];
    for (U j=1;j<8;++j) peak=fmaxf(peak,peaks[j]);
    float sum=0.f;
    for (U j=t;j<n;j+=256) {
        float v=expf(scores[j]-peak);
        scores[j]=v;
        sum+=v;
    }
    float inv=1.f/total(sum);
    if (t<H) {
        float v=0.f;
        for (U j=0;j<n;++j)
            v+=scores[j]*qkv[j*3*D+2*D+head*H+t];
        out[i*D+head*H+t]=v*inv;
    }
}
} // namespace vision
