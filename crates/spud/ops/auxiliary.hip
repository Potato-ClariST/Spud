// GGUF vision and non-causal draft operations. Shapes follow the Muse
// and Pixtral graphs in llama.cpp 65c9b1582, see THIRD_PARTY.md.
namespace aux {
KERNEL void aux_bias(float *x,const float *bias,U width,U gelu) {
    U i=blockIdx.x*256+threadIdx.x;
    float v=x[i]+(bias?bias[i%width]:0.f);
    if(gelu==1)v*=0.5f*(1.f+erff(v*0.7071067811865475f));
    if(gelu==2)v*=0.5f*(1.f+tanhf(0.79788456f*v*(1.f+0.044715f*v*v)));
    x[i]=v;
}
KERNEL void aux_rope(float *q,float *k,U dim,U width,U muse) {
    U i=blockIdx.x*256+threadIdx.x;
    U t=i/(8*dim), pair=i%(dim/2), y=t/width, x=t%width;
    bool second=pair>=dim/4;
    U pos=muse?1+(second?y:x):(second?x:y);
    float angle=pos*powf(10000.f,-float(4*(pair%(dim/4))+(!muse && second?2:0))/dim);
    float s,c;
    sincosf(angle,&s,&c);
    for(U j=0;j<2;++j){
        float *p=(j?k:q)+2*i;
        float a=p[0],b=p[1];
        p[0]=a*c-b*s; p[1]=a*s+b*c;
    }
}
KERNEL void aux_shuffle(const float *x,float *out,U width,U d){
    U i=blockIdx.x*256+threadIdx.x, t=i/(4*d), s=i%4;
    U source=(2*(t/(width/2))+s/2)*width+2*(t%(width/2))+s%2;
    out[i]=x[source*d+i/4%d];
}
KERNEL void aux_position(float *x,const float *table,U width,U height) {
    U i=blockIdx.x*256+threadIdx.x,t=i/1536;
    // Muse grid_sample uses (height,width) as (x,y), half-pixel centers
    // and zero padding. A clamped sample alone overweights boundary patches.
    float a=(float(t/width)+0.5f)*32.f/height-0.5f;
    float b=(float(t%width)+0.5f)*32.f/width-0.5f;
    int l=int(floorf(a)), u=int(floorf(b));
    table+=i%1536;
    a-=l;b-=u;
    float p=0.f;
    #pragma unroll
    for(int j=0;j<2;++j)
        #pragma unroll
        for(int k=0;k<2;++k)
            if(U(l+k)<32u && U(u+j)<32u)
                p+=(j?b:1-b)*(k?a:1-a)*table[(32*(u+j)+l+k)*1536];
    x[i]+=p;
}

// One wave handles a full query head. Each lane holds three or four
// channels and performs online softmax, without an N x N allocation.
KERNEL void aux_attention(const float *q,const float *k,const float *v,float *out,
                          const float *ring,U pos,U rows,U dim,U window_width,U history) {
    U lane=threadIdx.x, heads=gridDim.x/rows, kv=ring?8:16;
    U t=blockIdx.x/heads, h=blockIdx.x%heads, col=(h/(heads/kv))*dim+lane;
    // A non-causal block sees every noise row. Its left edge still
    // follows the current query position within the sliding window.
    U first=ring && history && pos+t+1>history?pos+t+1-history:0;
    float top=-INFINITY, mass=0.f, a[4]={}, x[4]={};
    #pragma unroll
    for(U i=0;i<4;++i)if(i*32<dim)x[i]=q[blockIdx.x*dim+lane+i*32];
    for(U s=first;s<pos+rows;++s){
        if(window_width && ((t/window_width)/32!=(s/window_width)/32 ||
                            (t%window_width)/32!=(s%window_width)/32))continue;
        const float *key=s<pos?ring+(history?s%history:s)*2048:k+(s-pos)*kv*dim;
        const float *val=s<pos?key+1024:v+(s-pos)*kv*dim;
        float dot=0.f;
        #pragma unroll
        for(U i=0;i<4;++i)if(i*32<dim)dot=fmaf(x[i],key[col+i*32],dot);
        dot=wave_sum(dot)*rsqrtf(float(dim));
        float m=fmaxf(dot,top), old=expf(top-m), p=expf(dot-m);
        #pragma unroll
        for(U i=0;i<4;++i)if(i*32<dim)a[i]=fmaf(val[col+32*i],p,old*a[i]);
        mass=old*mass+p;
        top=m;
    }
    #pragma unroll
    for(U i=0;i<4;++i)if(i*32<dim)out[blockIdx.x*dim+lane+i*32]=a[i]/mass;
}
#ifdef SPUD_DFLASH
// Split the history of a bidirectional 16-token draft across workgroups.
// Four waves reuse the same K/V subset. Each wave keeps four query rows in
// registers. The noise block always attends to itself in full.
KERNEL void draft_partial(const float *q,const float *k,const float *v,const float *ring,
                          float *partial,U pos,U heads,U history,U splits) {
    U h=blockIdx.x%heads, part=blockIdx.x/heads;
    U lane=threadIdx.x%32, t=threadIdx.x/32*4;
    U col=(h/(heads/8))*128+lane;
    U start=history && pos+1>history ? pos+1-history:0;
    float query[4][4], acc[4][4]={}, top[4], mass[4]={};
    #pragma unroll
    for (U r=0;r<4;++r) {
        top[r]=-INFINITY;
        #pragma unroll
        for (U d=0;d<4;++d) query[r][d]=q[((t+r)*heads+h)*128+32*d+lane];
    }
    for(U s=start+part;s<pos+16;s+=splits) {
        U row=history ? (s & (history-1)) : s;
        const float *key=s<pos ? ring+row*2048 : k+(s-pos)*1024;
        const float *val=s<pos ? key+1024 : v+(s-pos)*1024;
        float a[4], b[4];
        #pragma unroll
        for (U d=0;d<4;++d) {
            a[d]=key[col+d*32];
            b[d]=val[col+d*32];
        }
        #pragma unroll
        for (U r=0;r<4;++r) {
            if (history && s+history < pos+t+r+1) continue;
            float dot=0.f;
            #pragma unroll
            for (U d=0;d<4;++d) dot=fmaf(query[r][d],a[d],dot);
            dot=wave_sum(dot)*rsqrtf(128.f);
            float m=fmaxf(top[r],dot), old=expf(top[r]-m), p=expf(dot-m);
            #pragma unroll
            for (U d=0;d<4;++d) acc[r][d]=fmaf(b[d],p,old*acc[r][d]);
            mass[r]=old*mass[r]+p;
            top[r]=m;
        }
    }
    #pragma unroll
    for (U r=0;r<4;++r) {
        float *dst=partial+(((t+r)*heads+h)*splits+part)*132;
        if (!lane) {dst[128]=top[r];dst[129]=mass[r];}
        #pragma unroll
        for(U d=0;d<4;++d) dst[32*d+lane]=acc[r][d];
    }
}

KERNEL void draft_merge(const float *partial,float *out,U splits) {
    U lane=threadIdx.x;
    partial+=blockIdx.x*splits*132;
    float top=-INFINITY;
    for(U i=0;i<splits;++i) top=fmaxf(top,partial[i*132+128]);
    float mass=0.f, x[4]={};
    for(U i=0;i<splits;++i) {
        const float *src=partial+i*132;
        float p=expf(src[128]-top);
        mass=fmaf(src[129],p,mass);
        #pragma unroll
        for(U d=0;d<4;++d) x[d]=fmaf(src[32*d+lane],p,x[d]);
    }
    #pragma unroll
    for(U d=0;d<4;++d) out[blockIdx.x*128+32*d+lane]=x[d]/mass;
}

KERNEL void draft_kv(const float *k,const float *v,float *ring,U pos,U history,U width){
    U i=blockIdx.x*256+threadIdx.x;
    U base=((pos+i/width)%history)*2*width+i%width;
    ring[base]=k[i];ring[base+width]=v[i];
}
KERNEL void draft_conv(const float *x,const float *base,const float *dyn,float *out,U post,U width,U taps){
    U i=blockIdx.x*256+threadIdx.x, t=i/width, c=i%width;
    U b=post*width*taps+c,d=(2*t+post)*taps*(width/16)+c/16;
    float z=(base[b]+dyn[d])*x[i];
    for(U j=1;j<taps && j<=t;++j)
        z=fmaf(base[b+j*width]+dyn[d+j*(width/16)],x[i-j*width],z);
    out[i]=post?out[i]+z:z;
}
#endif
}
