// Sampled verifier, opt-in. The retired quant workspace holds aligned keys.
// Keep 20 largest scaled values per 1024-token stripe, then merge stripes.
// Numeric ties (including +/- zero) select the lower vocabulary index.
#include "kernels/shared/selection/topk.hpp"

KERNEL void sample_top20_parts(const float *logits,U count,U temperature,DecodeKey *parts) {
    spud::selection::top_rows<spud::selection::Packed, 4>(logits, parts, count, 20, temperature);
}

// Host rejects more than 256 stripes before submitting either kernel.
KERNEL void sample_top20_merge(const DecodeKey *parts,U count,U *result) {
    __shared__ DecodeKey top[20];
    const U stripes=(count+1023)/1024;
    const DecodeKey *row=parts+size_t(blockIdx.x)*stripes*20;
    DecodeKey keys[20];
    const U t=threadIdx.x;
#pragma unroll
    for (U j=0;j<20;++j) keys[j]=t<stripes ? row[20*t+j] : 0;
    spud::selection::winners<spud::selection::Packed>(keys, top, 20);
    __syncthreads();
    if (t<20) {
        U *pair=result+size_t(blockIdx.x)*40+2*t;
        spud::selection::unpack(top[t], pair);
    }
}

// Exclude image and reserved controls before greedy, top-k or host sampling.
// A finite floor keeps the raw-logit health check active, including on error.
KERNEL void qwen_text_logits(float *scores, U vocab) {
    float *row = scores + blockIdx.x * vocab;
    for (U i = 248047 + threadIdx.x; i < vocab; i += blockDim.x) {
        if ((i < 248058 || i > 248069) && isfinite(row[i])) row[i] = -1.e30f;
    }
}
