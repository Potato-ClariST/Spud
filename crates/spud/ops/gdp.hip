// Speculative-ready Gated DeltaProduct (GDP) with Householder rank r=3.
// Math follows MIT llama.cpp 80ca635e13fe0baadbb82861e5937b0400ce7ba2 src/models/nemochonk.cpp
// and ggml_compute_forward_gated_delta_net (scale = 1/sqrt(128), L2 norm eps = 1e-6).
namespace dense {
constexpr U GDP_DK = 128;
constexpr U GDP_DV = 64;
constexpr U GDP_R = 3;

__device__ __forceinline__ float gdp_softplus(float x){
    return x>20.f?x:logf(1.f+expf(x));
}

// Compute causal depthwise conv1d (K=4) + SiLU on concatenated [q, k, v] channels,
// update next_conv[3, C], and perform L2 norm (eps=1e-6) on q and k heads.
// q: [T, H*DK], k: [T, R*H*DK], v: [T, R*H*DV], conv_w: [4, C] (innermost k=0..3).
KERNEL void op_gdp_conv(
        const float*q_in,const float*k_in,const float*v_in,
        const float*live_conv,const float*conv_w,
        float*next_conv,float*q_out,float*k_out,float*v_out,
        U heads,U rows,U versions){
    U h=blockIdx.x;
    U d_total=heads*GDP_DK;
    U k_total=GDP_R*d_total;
    U v_total=GDP_R*heads*GDP_DV;
    U C=d_total+k_total+v_total;
    U t_idx=threadIdx.x;
    // Process one channel group per head: q (128), k (3*128), v (3*64).
    // For each token t, compute conv1d across K=4 and SiLU.
    auto fetch=[&](U ch,int pos)->float{
        if(pos<0)return live_conv[size_t(3+pos)*C+ch];
        size_t r=size_t(pos);
        if(ch<d_total)return q_in[r*d_total+ch];
        if(ch<d_total+k_total)return k_in[r*k_total+(ch-d_total)];
        return v_in[r*v_total+(ch-d_total-k_total)];
    };
    auto store_conv=[&](U ch){
        for(U s=0;s<3;s++){
            int pos=int(versions?blockIdx.y+1:rows)-3+int(s);
            next_conv[(size_t(versions?blockIdx.y:0)*3+s)*C+ch]=fetch(ch,pos);
        }
    };
    __shared__ float buf[GDP_DK];
    U row=blockIdx.y;
    {
        // q head (128)
        {
            U ch=h*GDP_DK+t_idx;
            const float*w=conv_w+size_t(ch)*4;
            float acc=0.f;
            #pragma unroll
            for(int c=0;c<4;c++)acc=fmaf(fetch(ch,int(row)-3+c),w[c],acc);
            float val=acc*sigmoid(acc);
            buf[t_idx]=val;
            __syncthreads();
            double sq=double(val)*double(val);
            for(U d=16;d;d/=2)sq+=__shfl_xor(sq,d,32);
            __shared__ double part[4];
            if(!(t_idx%32))part[t_idx/32]=sq;
            __syncthreads();
            double tot=part[0]+part[1]+part[2]+part[3];
            float inv=1.f/float(sqrt(tot+1e-6));
            q_out[(size_t(row)*heads+h)*GDP_DK+t_idx]=buf[t_idx]*inv;
            if(versions||row==0)store_conv(ch);
            __syncthreads();
        }
        // k steps (3 * 128)
        for(U step=0;step<GDP_R;step++){
            U ch=d_total+(step*heads+h)*GDP_DK+t_idx;
            const float*w=conv_w+size_t(ch)*4;
            float acc=0.f;
            #pragma unroll
            for(int c=0;c<4;c++)acc=fmaf(fetch(ch,int(row)-3+c),w[c],acc);
            float val=acc*sigmoid(acc);
            buf[t_idx]=val;
            __syncthreads();
            double sq=double(val)*double(val);
            for(U d=16;d;d/=2)sq+=__shfl_xor(sq,d,32);
            __shared__ double partk[4];
            if(!(t_idx%32))partk[t_idx/32]=sq;
            __syncthreads();
            double tot=partk[0]+partk[1]+partk[2]+partk[3];
            float inv=1.f/float(sqrt(tot+1e-6));
            k_out[((size_t(row)*GDP_R+step)*heads+h)*GDP_DK+t_idx]=buf[t_idx]*inv;
            if(versions||row==0)store_conv(ch);
            __syncthreads();
        }
        // v steps (3 * 64)
        if(t_idx<GDP_DV){
            for(U step=0;step<GDP_R;step++){
                U ch=d_total+k_total+(step*heads+h)*GDP_DV+t_idx;
                const float*w=conv_w+size_t(ch)*4;
                float acc=0.f;
                #pragma unroll
                for(int c=0;c<4;c++)acc=fmaf(fetch(ch,int(row)-3+c),w[c],acc);
                v_out[((size_t(row)*GDP_R+step)*heads+h)*GDP_DV+t_idx]=acc*sigmoid(acc);
                if(versions||row==0)store_conv(ch);
            }
        }
    }
}

// Prepare decay g[t, h] and beta[t, r, h].
KERNEL void op_gdp_gates(
        const float*alpha,const float*dt_bias,const float*ssm_a,
        const float*beta_in,float*g_out,float*beta_out,
        U heads,U rows,U decay_min_bits){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    U total_g=rows*heads;
    float dmin=__uint_as_float(decay_min_bits);
    if(i<total_g){
        U h=i%heads;
        float g=gdp_softplus(alpha[i]+dt_bias[h])*ssm_a[h];
        if(isfinite(g)&&dmin<0.f)g=fminf(0.f,fmaxf(dmin,g));
        g_out[i]=g;
    }
    U total_b=rows*GDP_R*heads;
    for(U j=i;j<total_b;j+=gridDim.x*blockDim.x){
        beta_out[j]=sigmoid(beta_in[j]);
    }
}

// Register-resident FP32 GDP recurrence for 1 head per block.
// 64 threads = 1 column j per thread; each thread owns S[i=0..127, j] in registers.
// Wait: 128 floats in VGPRs fits RDNA 4, or use 2 waves (64 threads) with 128-row LDS.
// Using 128 threads (4 waves) where each thread owns 2 columns? No: 128 threads = 1 row i per thread,
// 64 columns j = 64 floats per thread in VGPRs! Easy reduction over i via LDS or 4 waves.
// Here: 64 threads where thread j holds column j of S[128, 64]? Actually 128 rows * 1 col = 128 VGPRs.
// With 128 threads (tid = 0..127), lane = tid % 64 (col j), half = tid / 64 (rows 0..63 or 64..127):
// Each thread holds exactly 64 FP32 state values in VGPRs, zero register spill!
KERNEL void op_gdp_scan(
        const float*live_s,float*next_s,
        const float*q,const float*k,const float*v,
        const float*g,const float*beta,
        float*out,U heads,U rows,U versions){
    U h=blockIdx.x;
    U tid=threadIdx.x;
    U j=tid&63;       // value column 0..63
    U half=tid>>6;    // 0: i in 0..63, 1: i in 64..127
    U i0=half*64;
    const float*s_in=live_s+size_t(h)*GDP_DK*GDP_DV;
    float*s_out=next_s+size_t(h)*GDP_DK*GDP_DV;
    float s[64];
    #pragma unroll
    for(U i=0;i<64;i++)s[i]=s_in[(i0+i)*GDP_DV+j];

    __shared__ float sk[GDP_DK];
    __shared__ float sv[GDP_DV];
    __shared__ float pred_half[GDP_DV];
    const float scale=0.08838834764831845f; // 1.0 / sqrt(128.0)

    for(U row=0;row<rows;row++){
        // Decay before Householder updates.
        float dec=expf(g[size_t(row)*heads+h]);
        #pragma unroll
        for(U i=0;i<64;i++)s[i]*=dec;

        // 3 Householder delta-rule steps.
        for(U step=0;step<GDP_R;step++){
            const float*kp=k+((size_t(row)*GDP_R+step)*heads+h)*GDP_DK;
            const float*vp=v+((size_t(row)*GDP_R+step)*heads+h)*GDP_DV;
            sk[tid]=kp[tid];
            if(tid<GDP_DV)sv[tid]=vp[tid];
            __syncthreads();
            float b=beta[(size_t(row)*GDP_R+step)*heads+h];
            float p=0.f;
            #pragma unroll
            for(U i=0;i<64;i++)p=fmaf(s[i],sk[i0+i],p);
            if(half==1)pred_half[j]=p;
            __syncthreads();
            if(half==0){
                float tot=p+pred_half[j];
                pred_half[j]=b*(sv[j]-tot);
            }
            __syncthreads();
            float delta=pred_half[j];
            #pragma unroll
            for(U i=0;i<64;i++)s[i]=fmaf(sk[i0+i],delta,s[i]);
            __syncthreads();
        }
        // Readout with q * (1/sqrt(128)).
        const float*qp=q+(size_t(row)*heads+h)*GDP_DK;
        sk[tid]=qp[tid];
        __syncthreads();
        float y=0.f;
        #pragma unroll
        for(U i=0;i<64;i++)y=fmaf(s[i],sk[i0+i],y);
        if(half==1)pred_half[j]=y;
        __syncthreads();
        if(half==0){
            out[(size_t(row)*heads+h)*GDP_DV+j]=(y+pred_half[j])*scale;
        }
        __syncthreads();
        if(versions||row+1==rows){
            size_t offset=versions?size_t(row)*heads*GDP_DK*GDP_DV:0;
            #pragma unroll
            for(U i=0;i<64;i++)s_out[offset+(i0+i)*GDP_DV+j]=s[i];
        }
    }
}

// Fused SiLU(gate) * out -> per-head 64-dim RMSNorm -> * ssm_norm.
KERNEL void op_gdp_out_norm(
        const float*raw,const float*gate,const float*norm_w,float*out,
        U heads,U eps){
    U row=blockIdx.y;
    U h=blockIdx.x;
    U j=threadIdx.x; // 0..63 (2 waves)
    size_t idx=(size_t(row)*heads+h)*GDP_DV+j;
    float g=gate[idx];
    float v=raw[idx]*(g*sigmoid(g));
    __shared__ double part[2];
    const double sq=spud::rms::block_sum(double(v)*double(v),part);
    const float inv=spud::rms::rounded_scale(sq,GDP_DV,__uint_as_float(eps));
    out[idx]=spud::rms::value_first(v,inv,norm_w[h*GDP_DV+j]);
}

struct GdpDesc { float*live_s; const float*next_s; float*live_conv; const float*next_conv; U s_floats, c_floats; };
KERNEL void op_gdp_commit(const GdpDesc*layers,U version){
    GdpDesc d=layers[blockIdx.y];
    // Stripe each layer across CUs instead of copying a multi-MiB
    // recurrent state with a single workgroup.
    const U start=blockIdx.x*blockDim.x+threadIdx.x, step=blockDim.x*gridDim.x;
    for(U i=start;i<d.s_floats;i+=step)d.live_s[i]=d.next_s[version*d.s_floats+i];
    for(U i=start;i<d.c_floats;i+=step)d.live_conv[i]=d.next_conv[version*d.c_floats+i];
}
}
