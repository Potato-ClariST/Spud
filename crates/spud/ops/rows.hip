// Rows of every model: normalization and Q8_1 activation blocks. The embedding
// is in embed.hip, next to the weight formats.

// The Qwen4 draft normalizes one 8192-value hidden vector and four
// 2048-value streams. Issue all independent reads before the reduction,
// keeping the original per-thread FMA order even for in-place updates.
template<U Width>
__device__ __forceinline__ void norm_fixed(const float *x, const float *gain, float *out) {
    constexpr U count = Width / 256;
    float values[count], gains[count], sum = 0.f;
#pragma unroll
    for (U i = 0; i < count; ++i) {
        const U j = threadIdx.x + i * 256;
        values[i] = x[j];
        gains[i] = gain[j];
        sum = __fmaf_rn(values[i], values[i], sum);
    }
    const float r = spud::rms::fp32_scale(sum, Width, 1.e-6f);
#pragma unroll
    for (U i = 0; i < count; ++i)
        out[threadIdx.x + i * 256] = spud::rms::gain_first(values[i], r, gains[i]);
}

KERNEL void __launch_bounds__(256) norm_fp32_fixed(const float *x, const float *gain, float *out,
                                                    U width, U stride, U step) {
    const size_t start = size_t(blockIdx.x) * stride;
    gain += size_t(blockIdx.x % 4) * step;
    if (width == 8192) norm_fixed<8192>(x + start, gain, out + start);
    else norm_fixed<2048>(x + start, gain, out + start);
}

// One row of k values per workgroup, at `stride`. Four gains in turn, a
// `gain_stride` apart, serve the residual streams of Qwen4. The other models
// repeat one. FP32 mode takes the root of FP32 sums and scales the gain by it
// first, which is the order Qwen4's activation blocks are rounded with.
//
// With `weights`, `x` holds three residual streams per row, and their weighted
// sum is normalized.
enum NormMode : U { NORM_RMS, NORM_LAYER, NORM_FP32 };
KERNEL void norm_rows(const float*x,const float*gain,const float*res,float*out,U k,U stride,U gain_stride,
                      U eps,U offset,U mode,const float*weights){
    const size_t at=size_t(blockIdx.x)*stride;
    out+=at;
    if(weights){
        x+=3*at;
        const auto mixed=[&](U j){return weights[0]*x[j]+weights[1]*x[stride+j]+weights[2]*x[2*stride+j];};
        // Keep the weighted streams live through the reduction on short
        // batches. Preserve the FP64 norm and its exact accumulation order.
        if (k == 3072 && blockDim.x == 256 && gridDim.x <= 8) {
            float v[12], g[12];
            double s = 0;
#pragma unroll
            for (U i = 0; i < 12; ++i) {
                U j = threadIdx.x + i * 256;
                v[i] = mixed(j);
                g[i] = gain ? gain[j] : 1.f;
                s = fma(double(v[i]), double(v[i]), s);
            }
            const float inv = dense::rms_scale(s,k,__uint_as_float(eps));
#pragma unroll
            for (U i = 0; i < 12; ++i)
                out[threadIdx.x + i*256] = spud::rms::value_first(v[i], inv, g[i]);
            return;
        }
        const double sum=spud::rms::squares(k,mixed);
        const float inv=dense::rms_scale(sum,k,__uint_as_float(eps));
        for(U j=threadIdx.x;j<k;j+=blockDim.x)
            out[j]=spud::rms::value_first(mixed(j),inv,gain?gain[j]:1.f);
        return;
    }
    x+=at;
    if(gain)gain+=(blockIdx.x%4)*gain_stride;
    const float e=__uint_as_float(eps),bias=__uint_as_float(offset);
    if(mode==NORM_FP32){
        float sum=0;
        for(U j=threadIdx.x;j<k;j+=blockDim.x)sum=fmaf(x[j],x[j],sum);
        const float r=spud::rms::fp32_scale(sum,k,e);
        for(U j=threadIdx.x;j<k;j+=blockDim.x)out[j]=spud::rms::gain_first(x[j],r,gain[j]);
        return;
    }
    float mean=0;
    if(mode==NORM_LAYER){
        for(U j=threadIdx.x;j<k;j+=blockDim.x)mean+=x[j];
        mean=total(mean)/k;
    }
    const double sum=spud::rms::squares(k,[&](U j){return x[j]-mean;});
    const float inv=dense::rms_scale(sum,k,e);
    for(U j=threadIdx.x;j<k;j+=blockDim.x){
        float g=gain?gain[j]+bias:1.f;
        out[j]=spud::rms::value_first(x[j]-mean,inv,g)+(res?res[at+j]:0.f);
    }
}

// 128 values per workgroup in any of the four layouts of mmvq.hpp, or in layout 0
// with the rounding of pack_even. `routes`
// names the token of each pair, so scattered rows gather while they pack.
constexpr U BLOCKS_EVEN=6, BLOCKS_STORED=7;
KERNEL void pack_rows(const float*x,block_q8_1*out,U k,U pitch,U layout,const U*routes,U stride,U start){
    const U i=blockIdx.x*128+threadIdx.x,row=start+blockIdx.y;
    if(i>=k)return;
    const float v=x[size_t(routes?routes[row]>>8:row)*pitch+i];
    if(layout==3)pack_strip(v,out,stride,row,blockIdx.x);
    else if(layout==BLOCKS_EVEN)pack_even(v,out[row*(k/32)+i/32]);
    else if(layout==BLOCKS_STORED)pack_even<true>(v,out[row*(k/32)+i/32]);
    else pack_wave(v,out,k,layout,stride,row,i/32);
}

// The gated activation of n values and its blocks in one pass. Rows of k values
// are `pitch` apart. FP32 SwiGLU multiplies the gate last, as Qwen4 does. A row
// has whole groups of 128 values, or in layout 0 whole waves.
enum GluMode : U { SWIGLU, GEGLU, SWIGLU_FP32 };
KERNEL void pack_glu(const float*gate,const float*up,block_q8_1*out,U k,U pitch,U layout,U stride,U n,U mode){
    const U group=blockIdx.x;
    if(group*128+threadIdx.x>=n)return;
    U row,block;
    if(k%128==0){
        const U per=k/128;
        row=group/per;block=group%per*4+threadIdx.x/32;
    }else{
        const U per=k/32,wave=group*4+threadIdx.x/32;
        row=wave/per;block=wave%per;
    }
    const size_t i=size_t(row)*pitch+block*32+threadIdx.x%32;
    const float g=gate[i],u=up[i];
    float v;
    if(mode==SWIGLU_FP32)v=g*(sig(g)*u);
    else v=g*(mode==GEGLU?0.5f*(1.f+tanhf(0.7978845608f*g*fmaf(0.044715f*g,g,1.f))):dense::sigmoid(g))*u;
    if(layout==3)pack_strip(v,out,stride,row,block/4);
    else pack_wave(v,out,k,layout,stride,row,block);
}
