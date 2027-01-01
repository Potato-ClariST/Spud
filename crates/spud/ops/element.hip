#include "../kernels/shared/rope/rotation.hpp"

namespace dense {
KERNEL void op_element(float*x,const float*y,U n,U mode,U scale,U cap){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float a=x[i],s=__uint_as_float(scale),c=__uint_as_float(cap);
    if(!isfinite(a)){x[i]=NAN;return;}
    if(mode==0)a*=sigmoid(a)*y[i];
    if(mode==1)a*=0.5f*(1.f+tanhf(0.7978845608f*a*(1.f+0.044715f*a*a)))*y[i];
    if(mode==2){a=fminf(c,fmaxf(0.f,a));a*=a;}
    if(mode==3)a*=y?*y:s;
    if(mode==4)a=c>0?c*tanhf(a*s/c):a*s;
    if(mode==5){a=a>0.f?(c>0.f?c*tanhf(a/c):a):0.f;a*=a;}
    if(mode==6)a+=y[i];
    x[i]=a;
}
KERNEL void op_layernorm_bias(const float*x,const float*gain,const float*bias,float*out,U k,U eps){
    x+=blockIdx.x*k;out+=blockIdx.x*k;
    __shared__ double partial[8];
    double sum=0;
    for(U j=threadIdx.x;j<k;j+=blockDim.x)sum+=double(x[j]);
    const double m=spud::rms::block_sum(sum,partial);
    float mean=float(m/double(k));
    const double var=spud::rms::squares(k,[&](U j){return double(x[j])-double(mean);});
    float inv=rms_scale(var,k,__uint_as_float(eps));
    for(U j=threadIdx.x;j<k;j+=blockDim.x){
        float g=gain?gain[j]:1.f;
        float b=bias?bias[j]:0.f;
        out[j]=spud::rms::value_first(x[j]-mean,inv,g)+b;
    }
}
// Cosine and sine of every rotary pair of a prompt tile. All heads and all
// layers with the same frequencies share them, so the FP64 work runs once.
KERNEL void op_rope_table(float2*table,const float*freq,U pairs,U denom,U first,U base,U scale){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pairs)return;
    double theta=double(first+blockIdx.y)*__uint_as_float(scale)*
                 pow(double(__uint_as_float(base)),-double(2*i)/denom);
    if(freq)theta/=freq[i];
    double s,c;sincos(theta,&s,&c);
    table[size_t(blockIdx.y)*pairs+i]=make_float2(float(c),float(s));
}
KERNEL void op_rope(float*x,const float*gain,const float*freq,U heads,U d,U rotary,
                    U first,U base,U scale,U mode,U fp32_step,U eps,U offset,const float2*table){
    float*p=x+(blockIdx.y*heads+blockIdx.x)*d;
    U i=threadIdx.x;
    const bool proportional=mode==2;
    const U denom=proportional?d:rotary;
    const auto pair=spud::rope::indices(i,proportional?d/2:mode==1?rotary/2:0);
    float u=p[pair.a],v=p[pair.b];
    if(eps){
        const float inv=spud::rms::pair_scale(u,v,d,__uint_as_float(eps));
        u*=inv; v*=inv;
        if(gain){u*=gain[pair.a]+__uint_as_float(offset);v*=gain[pair.b]+__uint_as_float(offset);}
    }
    if(i<rotary/2 && table){
        float2 t=table[size_t(blockIdx.y)*(rotary/2)+i];
        spud::rope::store(p,pair,spud::rope::rotate(u,v,t.x,t.y));
        return;
    }
    // Test-only arithmetic control for the stock two-step FP32 frequency.
    if(i<rotary/2 && mode && fp32_step){
        float step=powf(__uint_as_float(base),-2.f/float(denom));
        float theta=float(first+blockIdx.y)*powf(step,float(i));
        if(freq)theta/=freq[i];
        float s,c;sincosf(theta*__uint_as_float(scale),&s,&c);
        spud::rope::store(p,pair,spud::rope::rotate(u,v,c,s));
    }else if(i<rotary/2){
        double theta=double(first+blockIdx.y)*__uint_as_float(scale)*
                     pow(double(__uint_as_float(base)),-double(2*i)/denom);
        if(freq)theta/=freq[i];
        double s,c;sincos(theta,&s,&c);
        spud::rope::store(p,pair,spud::rope::rotate(u,v,float(c),float(s)));
    }else{p[pair.a]=u;p[pair.b]=v;}
}
}
