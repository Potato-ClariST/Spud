// Isolated gfx1201 pack and gather trials. Include after schedule.hip.
#pragma once

namespace pack_trial {
// Reuse the reciprocal only to find a nearby half-integer. The ordinary
// FP32 division rounds to nearest-even first, then roundf breaks ties away
// from zero. The midpoint between h and its predecessor rounds up to h
// because these half-integers have an even low bit. The previous ULP matters
// in particular at h = 0.5. Around this boundary the fused residual is exact:
// for step in [2^e,2^(e+1)), nearby inputs and step*h are multiples of
// 2^(e-25), with fewer than 512 such units in the residual at the boundary.
// The reciprocal need only put the quotient within 0.5. Even if truncation
// crosses a whole number, either adjacent midpoint yields that same number.
__device__ __forceinline__ int quantize(float x, float step, float inv) {
    float a = fabsf(x);
    float lower = truncf(a * inv);
    float h = lower + 0.5f;
    float prev = __uint_as_float(__float_as_uint(h) - 1u);
    float tolerance = (h - prev) * (0.5f * step);
    float d = __builtin_fmaf(h, step, -a);
    return int(copysignf(lower + float(d <= tolerance), x));
}

// A wave owns one K group across the active 16-token stripes of a single
// descriptor. Both halves gather metadata in one 32-lane transaction per
// stripe. Read all active pairs before consuming the scattered fragments.
template<U T>
__device__ __forceinline__ void gather(const tiles::Panel* __restrict__ src,
        tiles::Panel* __restrict__ dst, const U* __restrict__ pairs,
        U count, U groups, U lane) {
    static_assert(sizeof(tiles::Panel)==640 && sizeof(tiles::Fragment)==16);
    const U half = lane & 16u;
    U token[T];
    tiles::Fragment q[T];
    float meta[T];
#pragma unroll
    for (U t=0; t<T; ++t)
        token[t] = pairs[min(16*t+(lane%16), count-1)] >> 8;
#pragma unroll
    for (U t=0; t<T; ++t) {
        const auto* panel = src + token[t]/16;
        const U col = half + token[t]%16;
        q[t] = panel->q[col];
        const auto* base = reinterpret_cast<const unsigned char*>(panel);
        meta[t] = *reinterpret_cast<const float*>(base + 512 + 4*col);
    }
    // Issue the independent panel reads ahead of their first consumers.
    // This is a compiler scheduling boundary, not a workgroup fence.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (U t=0; t<T; ++t) {
        auto* panel = dst + size_t(t)*groups;
        auto* base = reinterpret_cast<unsigned char*>(panel);
        panel->q[lane] = q[t];
        *reinterpret_cast<float*>(base + 512 + 4*lane) = meta[t];
    }
}
} // namespace pack_trial

// One wave handles eight tokens by one K32 group. Four lanes per token,
// eight values per lane. DPP pairs the two halves of each WMMA fragment.
// The remaining lanes publish scale and sum. No LDS transpose or barrier.
KERNEL __launch_bounds__(512) void pack_trial_vec(const float* __restrict__ x,
        tiles::Panel* __restrict__ out, U k, U n) {
    using namespace codes;
    const U wave = threadIdx.x/32, lane = threadIdx.x%32, part = lane%4;
    const U cell = 8*(wave%2) + lane/4;
    const U token = 16*blockIdx.y + cell;
    const U group = 8*blockIdx.x + wave/2;
    Vec v = {};
    if (token<n) v = *reinterpret_cast<const Vec*>(x + size_t(token)*k + 32*group + 8*part);
    U peak = 0;
#pragma unroll
    for (U i=0; i<8; ++i) peak = max(peak, __float_as_uint(v[i]) & 0x7fffffffu);
    peak = max(peak, wave_partner<1>(peak));
    peak = max(peak, wave_partner<2>(peak));
    const float a = __uint_as_float(min(peak, 0x7f800000u));
    const float step = a / 127.f;
    Bytes b = {};
    int sum = 0;
    if (step>=0x1p-100f && step<=0x1p100f) {
        const float inv = __builtin_amdgcn_rcpf(step);
#pragma unroll
        for (U i=0; i<8; ++i) {
            int q = pack_trial::quantize(v[i], step, inv);
            b[i] = static_cast<signed char>(q);
            sum += q;
        }
    } else if (a>0 && isfinite(a)) {
        // Keep ordinary division for extreme scales and subnormals.
#pragma unroll 1
        for (U i=0; i<8; ++i) {
            int q = int(roundf(v[i] / step));
            b[i] = static_cast<signed char>(q);
            sum += q;
        }
    }
    sum += int(wave_partner<1>(U(sum)));
    sum += int(wave_partner<2>(U(sum)));
    const Pair lo = __builtin_bit_cast(Pair, b);
    const Pair hi = {int(wave_partner<2>(U(lo[0]))), int(wave_partner<2>(U(lo[1])))};
    auto& p = out[size_t(group)*gridDim.y + blockIdx.y];
    if (part<2) {
        p.q[16*part + cell] = {lo, hi};
    } else {
        const float d = __half2float(__float2half(step));
        const U index = 16*(part-2) + cell;
        auto* base = reinterpret_cast<unsigned char*>(&p);
        *reinterpret_cast<float*>(base + 512 + 4*index) = part==2 ? d : d*float(sum);
    }
}

KERNEL __launch_bounds__(128) void order_trial_panels(const tiles::Panel* __restrict__ src,
        tiles::Panel* __restrict__ dst, U k, U tokens, const uint3* __restrict__ desc,
        const U* __restrict__ pairs) {
    const uint3 run = desc[blockIdx.y];
    if (!run.z) return;
    const U j = 4*blockIdx.x + threadIdx.x/32, lane = threadIdx.x%32;
    src += size_t(j)*((tokens+15)/16);
    dst += size_t(schedule::stripe(run,blockIdx.y))*(k/32) + j;
    pairs += run.y;
    if (run.z<=16) pack_trial::gather<1>(src,dst,pairs,run.z,k/32,lane);
    else if (run.z<=32) pack_trial::gather<2>(src,dst,pairs,run.z,k/32,lane);
    else if (run.z<=48) pack_trial::gather<3>(src,dst,pairs,run.z,k/32,lane);
    else pack_trial::gather<4>(src,dst,pairs,run.z,k/32,lane);
}
