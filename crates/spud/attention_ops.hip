#include "kernels/shared/rope/rotation.hpp"

// Normalized keys and queries. Only the first 64 channels rotate.
template<bool Reference>
__device__ inline void rotate_at(float *x, U stride, U pos) {
    U i=threadIdx.x;
    x+=(blockIdx.y*gridDim.x+blockIdx.x)*stride;
    double theta=double(pos)*pow(1.e7,-double(i)/32.);
    float s=float(sin(theta)), c=float(cos(theta));
    if constexpr (Reference) {
        float a=x[i],b=x[i+32];
        x[i]=a*c-b*s;
        x[i+32]=a*s+b*c;
    } else {
        spud::rope::in_place(x, spud::rope::halves(i, 32), c, s);
    }
}

// One block per head. The test oracle for rotate.
#ifdef SPUD_TEST
KERNEL void rotate_each(float *x, U stride, U pos, U step) {
    rotate_at<true>(x, stride, pos + blockIdx.y*step);
}
#endif

// FP64 1e7^(-i/32). rotate_each retains the independent device pow oracle.
__device__ __constant__ double rope_inv_freq[32] = {
    0x1.0000000000000p+0, 0x1.3566562253c7ep-1, 0x1.75f034d79e965p-2, 0x1.c3f06b4e265cep-3,
    0x1.111aedafb9a9dp-3, 0x1.4a12ad8379eb8p-4, 0x1.8eec7def5d56cp-5, 0x1.e222ec75094e2p-6,
    0x1.235a71c5ee5ccp-6, 0x1.6020a364b1284p-7, 0x1.a99428b3d26b3p-8, 0x1.012cfaad0da13p-8,
    0x1.36d219065ac0cp-9, 0x1.77a7d87ee61b0p-10, 0x1.c603c39630446p-11, 0x1.125c04ab2d71fp-11,
    0x1.4b96be9c2da2cp-12, 0x1.90c181b38fe22p-13, 0x1.e459c57e28a47p-14, 0x1.24b0fd0e890d4p-14,
    0x1.61bea2721385fp-15, 0x1.ab88830de4ad5p-16, 0x1.025b57369650bp-16, 0x1.383f8796f72a9p-17,
    0x1.7961810874a9fp-18, 0x1.c8198c91f9fccp-19, 0x1.139e9527f964ep-19, 0x1.4d1c97f4e952fp-20,
    0x1.9298ace36f12ep-21, 0x1.e69338f8adcd3p-22, 0x1.26091b11c8665p-22, 0x1.635e883bbc816p-23
};

// One block per row. Every head of the row shares one double-precision angle.
KERNEL void rotate(float *x, U stride, U pos, U step, U heads) {
    U i=threadIdx.x;
    double theta=double(pos + blockIdx.x*step)*rope_inv_freq[i];
    float s=float(sin(theta)), c=float(cos(theta));
    x+=blockIdx.x*heads*stride;
    const auto pair = spud::rope::halves(i, 32);
    for (U h=0; h<heads; ++h, x+=stride) spud::rope::in_place(x, pair, c, s);
}

// Interleaved Qwen4 sections [11,11,10]. Time stays fixed over a still image.
KERNEL void rotate_image(float *x, U stride, U base, U step, U first, U width) {
    U cell=first+blockIdx.y*step, axis=threadIdx.x%3;
    rotate_at<false>(x,stride,base+(axis==1 ? cell/width : axis==2 ? cell%width : 0));
}

KERNEL void compress(const float *raw, float *pending, float *blocks, U pos, U count,
                     PREFIX_IMAGES) {
    U i=threadIdx.x;
    if (gridDim.x > 1) {
        // One CTA per complete four-token page. Only CTA 0 may read
        // or replace pending, including an unaligned start and end.
        U page = blockIdx.x, skip = pos % 4;
        U end = 4 * (page + 1) - skip;
        float v = page ? 0.f : pending[i];
        for (U t = page ? end - 4 : 0; t < end; ++t)
            v += .25f * raw[t*128+i];
        blocks[(pos/4+page)*128+i] = v;
        if (!page) {
            v = 0.f;
            for (U t = 4*gridDim.x-skip; t < count; ++t)
                v += .25f * raw[t*128+i];
            pending[i] = v;
        }
        return;
    }
    float v=pending[i];
    for (U t=0; t<count; ++t, ++pos) {
        v+=.25f*raw[t*128+i];
        if (pos%4==3) {
            blocks[pos/4*128+i]=v;
            v=0;
        }
        if (one) PREFIX_AT(t)[i]=v;
    }
    if (!one) pending[i]=v;
}
#undef PREFIX_IMAGES
#undef PREFIX_AT

KERNEL void index_scores(const float *blocks, const float *query, float *scores, U count) {
    U b=blockIdx.x*4+threadIdx.x/32;
    if (b>=count) return;
    query+=blockIdx.y*512;
    scores+=blockIdx.y*count;
    float sum=0;
    for (U h=0; h<4; ++h) {
        float v=0;
        for (U i=threadIdx.x%32; i<128; i+=32) v+=blocks[b*128+i]*query[h*128+i];
        v=wave_sum(v);
        sum+=isfinite(v) ? fmaxf(v,0.f) : NAN;
    }
    if (!(threadIdx.x%32)) scores[b]=sum;
}

// store_kv with packed four-bit values. One wave per 32 values. The layout per
// token is K0,K1,V0,V1.
KERNEL void store_kv_q4(const float *kv, Byte *cache, U pos) {
    U i = threadIdx.x, g = blockIdx.x;
    // The two projections are [all K rows][all V rows].
    pos += blockIdx.y;
    kv += (blockIdx.y + (g/16)*(gridDim.y-1))*512;
    float v = kv[g*32+i], a=isfinite(v) ? fabsf(v) : INFINITY;
    for (U m=16; m; m/=2) a=fmaxf(a,__shfl_xor(a,m,32));
    Byte *row = cache + size_t(pos) * 832;
    if (g >= 16) {
        // GGML Q4_0 nibble order, symmetric range and binary16-rounded
        // scale. Invalid groups decode to NaN via infinity times zero.
        Byte *dst = row + 544 + (g-16)*18;
        __half scale = __float2half_rn(a/7.f);
        float d = __half2float(scale);
        if (!i) *reinterpret_cast<__half *>(dst) = scale;
        float q = d == 0 || !isfinite(d) ? 0 : nearbyintf(v/d);
        U code = U(8 + int(fmaxf(-7.f,fminf(7.f,q))));
        U other = __shfl_xor(code,16,32);
        if (i < 16) dst[2+i] = Byte(code | (other << 4));
        return;
    }
    __half scale=__float2half_rn(a/127.f);
    float d=__half2float(scale);
    Byte *dst=row+g*34;
    if (!i) *reinterpret_cast<__half*>(dst)=scale;
    // An invalid group gets an infinite scale and zero codes. Sampling
    // yields NaN, so the finite router check rejects the failed step.
    float q=d==0 || !isfinite(d) ? 0 : nearbyintf(v/d);
    dst[2+i]=Byte(int(fmaxf(-127.f,fminf(127.f,q))));
}

// Stage C: four 144-byte heads. Each has 16 E4M3 scales followed by
// 128 packed bytes. The two halves of a wave reduce independently.
KERNEL void store_kv_nvfp4(const float *kv, Byte *cache, U pos) {
    const U lane = threadIdx.x, g = blockIdx.x, t = blockIdx.y;
    const U head = g / 8, i = (g % 8) * 32 + lane;
    const float v = kv[(t + (head / 2) * gridDim.y)*512 + (head % 2)*256 + i];
    Byte *dst = cache + size_t(pos + t)*576 + head*144;
    const float x = fabsf(v);
    float peak = isfinite(x) ? x : INFINITY;
    for (U m=8; m; m/=2) peak=fmaxf(peak,__shfl_xor(peak,m,32));
    float scale = fminf(448.f, peak * (1.f/6.f));
    U sf = __builtin_amdgcn_cvt_pk_fp8_f32(scale,scale,0,false) & 255;
    if (peak > 0 && !sf) sf = 1;
    if (!isfinite(peak)) sf = 127; // propagate NaN on invalid input
    if (!(i%16)) dst[i/16] = Byte(sf);
    float d = __builtin_amdgcn_cvt_f32_fp8(sf,0);
    // Compare scaled midpoints directly. Alternating strict comparisons
    // resolve ties to even without an approximate reciprocal.
    U q = (x > .25f*d) + (x >= .75f*d) + (x > 1.25f*d) + (x >= 1.75f*d)
        + (x > 2.5f*d) + (x >= 3.5f*d) + (x > 5.f*d);
    if (!sf) q = 0;
    if (q && v < 0) q |= 8;
    U odd = __shfl_xor(q,1,32);
    if (!(i%2)) dst[16+i/2] = Byte(q | (odd<<4));
}

__device__ float sample_q8(const Byte *group, U lane) {
    return __half2float(*reinterpret_cast<const __half*>(group))*
           static_cast<signed char>(group[2+lane]);
}

// The FP32 specialization is a test control. See docs/numerical-validation.md.
template<bool fp32>
__device__ float sample_group(const Byte *cache, size_t group, U lane) {
    if constexpr (fp32) return reinterpret_cast<const float *>(cache)[group*32+lane];
    return sample_q8(cache+34*group,lane);
}

// Eight waves per query head. Each maintains a rescaled online softmax
// over disjoint positions. Combine the eight numerators with a common max.
template<bool fp32>
__device__ void attention_head(const float *q, const Byte *cache, const U *positions,
                   U count, U sparse, float *y) {
    U h=blockIdx.x, t=threadIdx.x, lane=t%32, wave=t/32;
    q+=h*512;
    float m=-INFINITY, denom=0, sums[8]={};
    for (U p=wave; p<count; p+=8) {
        U pos=sparse ? positions[p] : p;
        size_t k=size_t(pos)*32+(h/8)*8;
        float dot=0;
        #pragma unroll
        for (U j=0;j<8;++j) dot+=q[j*32+lane]*sample_group<fp32>(cache,k+j,lane);
        float score=wave_sum(dot)/16.f;
        // Reject both signs of infinity, even when a later wave has mass.
        if (!isfinite(score)) { denom=NAN; break; }
        float next=fmaxf(m,score);
        float decay=expf(m-next), w=expf(score-next);
        denom=denom*decay+w;
        m=next;
        #pragma unroll
        for (U j=0;j<8;++j)
            sums[j]=sums[j]*decay+w*sample_group<fp32>(cache,k+16+j,lane);
    }
    __shared__ float maxima[8], mass[8], partial[8][256];
    if (!lane) { maxima[wave]=m; mass[wave]=denom; }
    for (U j=0;j<8;++j) partial[wave][j*32+lane]=sums[j];
    __syncthreads();
    float peak=maxima[0], n=0, d=0;
    for (U j=1;j<8;++j) peak=fmaxf(peak,maxima[j]);
    for (U j=0;j<8;++j) {
        float w=expf(maxima[j]-peak);
        n+=w*partial[j][t];
        d+=w*mass[j];
    }
    y[h*256+t]=isfinite(q[256+t]) && d>0 ? (n/d)*sig(q[256+t]) : NAN;
}

KERNEL void attend(const float *q, const Byte *cache, const U *positions,
                   U count, U sparse, float *y) {
    attention_head<false>(q+blockIdx.y*8192,cache,positions,count+blockIdx.y,sparse,y+blockIdx.y*4096);
}

#ifdef SPUD_TEST
KERNEL void test_store_f32(const float *kv, float *cache, U pos) {
    U i=blockIdx.x*256+threadIdx.x;
    cache[size_t(pos)*1024+i]=kv[i];
}
#endif

#ifdef SPUD_TEST
KERNEL void test_attend_f32(const float *q, const Byte *cache, const U *positions,
                           U count, U sparse, float *y) {
    attention_head<true>(q,cache,positions,count,sparse,y);
}
#endif
