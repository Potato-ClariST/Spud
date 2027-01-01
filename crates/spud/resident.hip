// SPDX-License-Identifier: Apache-2.0
// Adapted portions Copyright 2026 Deadcode and the radiance contributors.
// Modified by the Spud contributors for Qwen4 operators and HIP dispatch. See THIRD_PARTY.md.
// Qwen4 operators. Independent prompt rows use grid Y. The host dispatches on the fixed v1 graph.
#include "wave.hpp"
// One ordered dispatch marker. Read the fixed-frequency clock, not shader cycles.
KERNEL void verify_stamp(unsigned long long *stamp) {
    *stamp = __builtin_readsteadycounter();
}
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }

KERNEL void ple_gate(float *streams, const float *queries, const float *keys,
                     const float *values, float *gated) {
    U s = blockIdx.x*2048;
    values += (blockIdx.x/4)*2048;
    float sum = 0;
    for (U i=threadIdx.x; i<2048; i+=256) sum += queries[s+i]*keys[s+i];
    float v = total(sum)*rsqrtf(2048.f);
    // fmaxf would replace a NaN with the floor.
    float g = v == 0.f ? .5f : isfinite(v) ? sig(copysignf(sqrtf(fmaxf(fabsf(v),1.e-6f)), v)) : NAN;
    for (U i=threadIdx.x; i<2048; i+=256) {
        gated[s+i] = g*values[i];
        streams[s+i] += gated[s+i];
    }
}

// Ring slots hold pre-convolution samples. Read the oldest tap before
// replacing its slot. The zero-initialized prefix supplies causal padding.
// Every speculative row publishes to a separate mutable cache image. Select
// uniform kernel arguments directly to avoid a device pointer-table upload.
#define PREFIX_IMAGES float *one, float *two, float *three, float *four, float *five, float *six, float *seven, float *eight
#define PREFIX_AT(t) ((t)==0 ? one : (t)==1 ? two : (t)==2 ? three : (t)==3 ? four : (t)==4 ? five : (t)==5 ? six : (t)==6 ? seven : eight)
// The PLE convolution has dilation 3 and FP16 or BF16 coefficients.
template<bool BF16>
__device__ __forceinline__ float ple_coeff(const void *coeff, U tap) {
    if constexpr (BF16) return __uint_as_float(U(static_cast<const unsigned short *>(coeff)[tap]) << 16);
    return __half2float(static_cast<const __half *>(coeff)[tap]);
}
template<bool BF16>
__device__ __forceinline__ void conv_rows(float *x, const void *coeff, float *ring, U pos, U dilation, float *streams,
                                          U count, PREFIX_IMAGES) {
    U i = blockIdx.x * 256 + threadIdx.x, n = 3*dilation;
    for (U t=0; t<count; ++t, ++pos) {
        float *sample = x+t*(dilation==1 ? 12288 : 8192);
        float v = 0;
        for (U j=0; j<4; ++j) {
            U tap = 4*i+3-j;
            float c = dilation==1 ? static_cast<const float*>(coeff)[tap] : ple_coeff<BF16>(coeff, tap);
            v += c*(j ? ring[((pos+n-j*dilation)%n)*8192+i] : sample[i]);
        }
        // One thread owns this channel across all taps. A speculative
        // row reads its predecessor's ring and publishes a full new ring.
        if (one) {
            float *next = PREFIX_AT(t);
            for (U j=0; j<n; ++j) next[j*8192+i] = ring[j*8192+i];
            ring = next;
        }
        ring[(pos%n)*8192+i] = sample[i];
        v *= sig(v);
        if (dilation==1) sample[i] = v;
        else streams[t*8192+i] += v;
    }
}
#define CONV(name, bf16) \
    KERNEL void name(float *x, const void *coeff, float *ring, U pos, U dilation, float *streams, U count, \
                     PREFIX_IMAGES) { \
        conv_rows<bf16>(x, coeff, ring, pos, dilation, streams, count, one, two, three, four, five, six, seven, eight); \
    }
CONV(conv, false)
CONV(conv_bf16, true)

// A verification pass needs each possible prefix's complete rollback
// state. Carry the three raw samples in registers instead of reading back
// the ring just written by the preceding row. One workgroup owns one head.
KERNEL void window_conv_unit(float *x, const float *coeff, const float *ring,
                             U pos, U count, PREFIX_IMAGES) {
    const U i = blockIdx.x * 128 + threadIdx.x;
    float4 c;
    __builtin_memcpy(&c, coeff + 4 * i, sizeof(c));
    U slot = pos % 3;
    float oldest = ring[slot * 8192 + i];
    float middle = ring[((slot + 1) % 3) * 8192 + i];
    float recent = ring[((slot + 2) % 3) * 8192 + i];
    for (U t = 0; t < count; ++t) {
        const float sample = x[t * 12288 + i];
        float v = fmaf(c.w, sample, 0.f);
        v = fmaf(c.z, recent, v);
        v = fmaf(c.y, middle, v);
        v = fmaf(c.x, oldest, v);
        float *next = PREFIX_AT(t);
        next[slot * 8192 + i] = sample;
        next[((slot + 1) % 3) * 8192 + i] = middle;
        next[((slot + 2) % 3) * 8192 + i] = recent;
        slot = (slot + 1) % 3;
        oldest = middle;
        middle = recent;
        recent = sample;
        v *= sig(v);
        // Match unit_heads' 128-thread reduction and leave V unnormalized.
        if (blockIdx.x < 32) v *= 1.f / sqrtf(total(v * v) + 1.e-6f);
        x[t * 12288 + i] = v;
    }
}

// PLE prompt tiles outside speculative windows. A workgroup owns 32 channels
// and splits the tokens into one run per wave. Every run reads its raw
// predecessors, from the tile or the ring, before any run overwrites a
// sample or the ring. The taps, their order and the arithmetic match conv().
template<bool BF16>
__device__ void ple_runs(float *x, const void *coeff, float *ring, U pos, float *streams, U count) {
    // conv() rounds v * sig(v) before adding it to the streams. The tap
    // sum is conv()'s contracted chain, written out explicitly.
#pragma clang fp contract(off)
    constexpr U D = 3, n = 3 * D, stride = 8192;
    U i = blockIdx.x * 32 + threadIdx.x % 32, runs = blockDim.x / 32;
    U len = (count + runs - 1) / runs, t0 = threadIdx.x / 32 * len, t1 = min(t0 + len, count);
    float c[4], h[n];
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        U tap = 4 * i + 3 - j;
        c[j] = ple_coeff<BF16>(coeff, tap);
    }
#pragma unroll
    for (U k = 0; k < n; ++k) {
        int t = int(t0) - 1 - int(k);
        // Runs past the tile have no tokens and must not read beyond it.
        h[k] = t0 >= count ? 0.f : t >= 0 ? x[t * stride + i] : ring[((pos + n + t) % n) * 8192 + i];
    }
    __syncthreads();
    for (U t = t0; t < t1; ++t) {
        float sample = x[t * stride + i];
        // conv() accumulates into +0 even on the first tap. A bare
        // multiply would preserve -0 when all four products are -0.
        float v = fmaf(c[0], sample, 0.f);
        v = fmaf(c[1], h[D - 1], v);
        v = fmaf(c[2], h[2 * D - 1], v);
        v = fmaf(c[3], h[3 * D - 1], v);
        if (t + n >= count) ring[((pos + t) % n) * 8192 + i] = sample;
        streams[t * 8192 + i] += v * sig(v);
#pragma unroll
        for (U k = n - 1; k; --k) h[k] = h[k - 1];
        h[0] = sample;
    }
}

KERNEL void conv_tile_ple(float *x, const void *coeff, float *ring, U pos, float *streams, U count) {
    ple_runs<false>(x, coeff, ring, pos, streams, count);
}
KERNEL void conv_tile_ple_bf16(float *x, const void *coeff, float *ring, U pos, float *streams, U count) {
    ple_runs<true>(x, coeff, ring, pos, streams, count);
}

// One block owns a complete 128-channel head. Each wave processes a
// disjoint run of tokens. Read every predecessor before overwriting the
// tile, and keep the raw samples in the ring, as in ple_runs.
template<bool Normalize>
__device__ __forceinline__ void conv_head(float *x, const float *coeff, float *ring,
                                         U pos, U count, U first) {
    const U lane = threadIdx.x % 32, runs = blockDim.x / 32;
    const U len = (count + runs - 1) / runs, t0 = threadIdx.x / 32 * len, t1 = min(t0 + len, count);
    float4 c[4];
    float h[4][3];
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        const U i = first + lane + j * 32;
        __builtin_memcpy(&c[j], coeff + 4 * i, sizeof(float4));
#pragma unroll
        for (U k = 0; k < 3; ++k) {
            const int t = int(t0) - 1 - int(k);
            h[j][k] = t0 >= count ? 0.f : t >= 0 ? x[t * 12288 + i] : ring[((pos + 3 + t) % 3) * 8192 + i];
        }
    }
    __syncthreads();
    for (U t = t0; t < t1; ++t) {
        float z[4], sums[4];
#pragma unroll
        for (U j = 0; j < 4; ++j) {
            const U i = first + lane + j * 32;
            const float sample = x[t * 12288 + i];
            float v = fmaf(c[j].w, sample, 0.f);
            v = fmaf(c[j].z, h[j][0], v);
            v = fmaf(c[j].y, h[j][1], v);
            v = fmaf(c[j].x, h[j][2], v);
            if (t + 3 >= count) ring[((pos + t) % 3) * 8192 + i] = sample;
            h[j][2] = h[j][1];
            h[j][1] = h[j][0];
            h[j][0] = sample;
            z[j] = v * sig(v);
            if constexpr (Normalize) sums[j] = wave_sum(z[j] * z[j]);
        }
        float scale = 1.f;
        if constexpr (Normalize) {
            // Match unit_heads' contraction, lane-zero wave totals and
            // final XOR 2, 1 reduction across the four groups of 32.
            const float ss = (sums[0] + sums[2]) + (sums[1] + sums[3]);
            scale = 1.f / sqrtf(__shfl(ss, 0, 32) + 1.e-6f);
        }
#pragma unroll
        for (U j = 0; j < 4; ++j) x[t * 12288 + first + lane + j * 32] = z[j] * scale;
    }
}

KERNEL void conv_tile_unit(float *x, const float *coeff, float *ring, U pos, U count) {
    // Interleave normalized Q/K heads and unnormalized V heads.
    const U first = blockIdx.x / 2 * 128;
    if (blockIdx.x % 2 == 0) conv_head<true>(x, coeff, ring, pos, count, first);
    else conv_head<false>(x, coeff, ring, pos, count, 4096 + first);
}

KERNEL void unit_heads(float *qkv) {
    float *v = qkv + blockIdx.y*12288 + blockIdx.x*128 + threadIdx.x;
    float x = *v;
    *v = x*(1.f / sqrtf(total(x*x)+1.e-6f));
}

// One wave owns one row of the transposed recurrent matrix.
KERNEL void delta(float *memory, const float *qkv, const float *ba, const float *a,
                  const float *bias, float *y, U count, PREFIX_IMAGES) {
    U row = blockIdx.x*4+threadIdx.x/32, h=row/128, lane=threadIdx.x%32;
    U base = (h%16)*128;
    // Register-held token loop adapted from Radiance a0958bd6
    // r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip, Apache-2.0.
    // Keep Spud's FP32 inputs, wave reduction, Qwen4 head order and one
    // committed state per ordinary chunk. Verification saves each possible
    // prefix, as in Strata's record_window / commit (53f58154, MIT).
    float w[4];
    #pragma unroll
    for (U j=0; j<4; ++j) w[j] = memory[row*128+lane+32*j];
    for (U t=0; t<count; ++t, qkv+=12288, ba+=64, y+=4096) {
        float dt = ba[32+h]+bias[h];
        float decay = expf(a[h]*(fmaxf(dt,0.f)+log1pf(expf(-fabsf(dt)))));
        float pred=0, value=0;
        #pragma unroll
        for (U j=0; j<4; ++j) {
            U i = lane+32*j;
            w[j] *= decay;
            pred += w[j]*qkv[2048+base+i];
        }
        float change = sig(ba[h])*(qkv[4096+row]-wave_sum(pred));
        #pragma unroll
        for (U j=0; j<4; ++j) {
            U i = lane+32*j;
            w[j] += change*qkv[2048+base+i];
            value += w[j]*qkv[base+i];
        }
        value = wave_sum(value);
        if (!lane) y[row] = value*rsqrtf(128.f);
        if (one && !five) {
            float *f = PREFIX_AT(t);
            if (!lane) {
                f[row] = change;
                if (!(row%128)) f[4096+h] = decay;
            }
            if (h<16 && !(row%128)) {
                #pragma unroll
                for (U j=0; j<4; ++j) f[4128+base+lane+32*j] = qkv[2048+base+lane+32*j];
            }
        } else if (one) {
            #pragma unroll
            for (U j=0; j<4; ++j) PREFIX_AT(t)[row*128+lane+32*j] = w[j];
        }
    }
    if (one) return;
    #pragma unroll
    for (U j=0; j<4; ++j) memory[row*128+lane+32*j] = w[j];
}

// Exactly the same FP32 decay and rank-one updates as delta above.
// A wave commits one full 128-float row. Adjacent lanes access disjoint
// vectors, sharing the row's change and decay. Replay remains in token order.
KERNEL void commit_delta(float *live, const float *a, const float *b, const float *c, const float *d,
                         U keep, U words) {
    using F4 = float __attribute__((ext_vector_type(4)));
    const U i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= words) return;
    auto *dst = reinterpret_cast<F4 *>(live + i);
    if (i >= (30u<<19)) {
        const float *chosen = keep==1 ? a : keep==2 ? b : keep==3 ? c : d;
        *dst = *reinterpret_cast<const F4 *>(chosen + 30*6176 + (i - (30u<<19)));
        return;
    }
    const U layer = i>>19, row = (i>>7)&4095, h = row>>7;
    F4 w = *dst;
#pragma unroll
    for (U t=0; t<4; ++t) {
        if (t >= keep) break;
        const float *f = (t==0 ? a : t==1 ? b : t==2 ? c : d) + layer*6176;
        const F4 key = *reinterpret_cast<const F4 *>(f + 4128 + (h%16)*128 + (i%128));
        // delta consumes the decayed value in the prediction reduction.
        // Prevent contraction of decay into the subsequent addition.
#pragma unroll
        for (U j=0; j<4; ++j) {
            w[j] = __fmul_rn(w[j], f[4096+h]);
            w[j] = __fmaf_rn(f[row], key[j], w[j]);
        }
    }
    *dst = w;
}

KERNEL void delta_gate(float *y, const float *z, const float *gain) {
    U i = blockIdx.x*128+threadIdx.x;
    y += blockIdx.y*4096;
    z += blockIdx.y*12288;
    float v=y[i];
    float r=1.f / sqrtf(total(v*v)/128.f+1.e-6f);
    y[i] = v*(r*gain[threadIdx.x])*sig(z[i]);
}

KERNEL void swiglu(float *gate, const float *up) {
    U i=blockIdx.x*256+threadIdx.x;
    gate[i] *= sig(gate[i])*up[i];
}

KERNEL void shared_gate(const float *x, const float *w, float *gate) {
    float v = 0;
    x += blockIdx.x*2048;
    gate += blockIdx.x;
    for (U i=threadIdx.x; i<2048; i+=256) v+=x[i]*w[i];
    v = total(v);
    if (!threadIdx.x) *gate=sig(v);
}

KERNEL void publish_router(const float *input, float *host) {
    U i = blockIdx.x * 256 + threadIdx.x;
    host[i] = input[i];
}

// Specialize project() for the decode router. Keep lane ownership, FMA
// order and the reduction tree. The first 16 CTAs also publish the input.
KERNEL void router_f32_mapped(const float *input, const float *weights, float *host) {
    U row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    U i = blockIdx.x * 128 + threadIdx.x;
    if (i < 2048) host[i] = input[i];
    float v = 0;
#pragma unroll 16
    for (U j = lane; j < 2048; j += 32)
        v = fmaf(input[j], weights[row * 2048 + j], v);
    for (int distance = 16; distance; distance /= 2)
        v += __shfl_down(v, distance, 32);
    if (!lane) host[2048 + row] = v;
}

#include "attention_ops.hip"
