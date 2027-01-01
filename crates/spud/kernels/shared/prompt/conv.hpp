// Streaming Wave32 convolution adapted from tests/wmma/pipeline/scan/conv.hpp.
#pragma once

namespace convx {
using Vec = float __attribute__((ext_vector_type(4)));

// With four consecutive channels per lane, channel XOR 16,8,4 maps
// to lane XOR 4,2,1. The last two channel exchanges stay in registers.
// The original final four-group XOR 2,1 maps to lane XOR 16,8.
__device__ __forceinline__ float contiguous_scale(Vec z) {
    float p[4];
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        float s = z[j] * z[j];
        s += __uint_as_float(wave_partner<4>(__float_as_uint(s)));
        s += __uint_as_float(wave_partner<2>(__float_as_uint(s)));
        s += __uint_as_float(wave_partner<1>(__float_as_uint(s)));
        p[j] = s;
    }
    float ss = (p[0] + p[2]) + (p[1] + p[3]);
    ss += __uint_as_float(wave_partner<16>(__float_as_uint(ss)));
    ss += __uint_as_float(wave_partner<8>(__float_as_uint(ss)));
    return 1.f / sqrtf(__shfl(ss, 0, 32) + 1.e-6f);
}

// Consecutive 128-channel runs. The current row is never reread after
// publication, so use streaming loads. History is fetched before the barrier.
template<bool Normalize, U Pitch, U Channels>
__device__ __forceinline__ void run(float *x, const float *coeff, float *ring,
                                   U pos, U count, U first) {
    const U lane = threadIdx.x % 32, runs = blockDim.x / 32;
    const U len = (count + runs - 1) / runs, t0 = len * (threadIdx.x / 32);
    const U t1 = min(t0 + len, count);
    const U offset = first + 4 * lane;
    auto read = [&](const float *p) {
        return __builtin_nontemporal_load(reinterpret_cast<const Vec *>(p + offset));
    };
    auto write = [&](float *p, Vec values) {
        *reinterpret_cast<Vec *>(p + offset) = values;
    };
    float4 c[4];
    Vec h[3];
#pragma unroll
    for (U j = 0; j < 4; ++j)
        __builtin_memcpy(&c[j], coeff + 4 * (offset + j), sizeof(float4));
    if (t0 < count) {
#pragma unroll
        for (U k = 0; k < 3; ++k) {
            const int t = int(t0) - 1 - int(k);
            h[k] = read(t >= 0 ? x + t * Pitch : ring + ((pos + 3 + t) % 3) * Channels);
        }
    }
    // Runs can overwrite raw samples as soon as every wave has its history.
    __syncthreads();
    if (t0 >= count) return;
    auto update = [&](U t, Vec sample) {
        Vec z;
#pragma unroll
        for (U j = 0; j < 4; ++j) {
            float v = fmaf(c[j].w, sample[j], 0.f);
            v = fmaf(c[j].z, h[0][j], v);
            v = fmaf(c[j].y, h[1][j], v);
            v = fmaf(c[j].x, h[2][j], v);
            z[j] = v * sig(v);
        }
        h[2] = h[1];
        h[1] = h[0];
        h[0] = sample;
        if constexpr (Normalize) z *= contiguous_scale(z);
        write(x + t * Pitch, z);
    };
    for (U t = t0; t < t1; ++t) update(t, read(x + t * Pitch));
    // Publish raw samples from the registers once per run. Short runs may
    // contribute one or two rows. Only their owner may publish those rows.
#pragma unroll
    for (U k = 0; k < 3; ++k) {
        if (t1 > t0 + k && t1 + 2 >= count + k) {
            const U slot = (pos + t1 - 1 - k) % 3;
            write(ring + slot * Channels, h[k]);
        }
    }
}
} // namespace convx

KERNEL void convx_stream(float *x, const float *coeff, float *ring, U pos, U count) {
    const U first = blockIdx.x / 2 * 128;
    if (blockIdx.x % 2 == 0)
        convx::run<true, 12288, 8192>(x, coeff, ring, pos, count, first);
    else
        convx::run<false, 12288, 8192>(x, coeff, ring, pos, count, first + 4096);
}
