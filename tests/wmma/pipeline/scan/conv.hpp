// Include after resident.hip in the isolated gfx1201 trial only.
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

// Each wave owns a consecutive run, with an optional small shift of the
// boundaries to break power-of-two byte strides between simultaneous runs.
template<bool Normalize, U Depth, bool VectorV, bool VectorQ = false,
         bool Prefetch = false, bool Stagger = false, U Queue = 0, U Streaming = 0>
__device__ __forceinline__ void run(float *x, const float *coeff, float *ring,
                                   U pos, U count, U first) {
    constexpr bool VecIO = Normalize ? VectorQ : VectorV;
    const U lane = threadIdx.x % 32, runs = blockDim.x / 32;
    const U len = (count + runs - 1) / runs, wave = threadIdx.x / 32;
    auto split = [&](U w) {
        // For 32 waves, split(0)=0 and split(32)>=count. The shortest
        // interior interval has len - 7 rows and remains nonempty.
        return w * len + (Stagger && len >= 8 ? (w & 7) : 0);
    };
    const U t0 = split(wave), t1 = min(split(wave + 1), count);
    auto index = [&](U j) { return first + (VecIO ? 4 * lane + j : lane + 32 * j); };
    auto read = [&](const float *p) {
        Vec values;
        if constexpr (VecIO && Streaming >= 1) {
            values = __builtin_nontemporal_load(reinterpret_cast<const Vec *>(p + index(0)));
        } else if constexpr (VecIO) {
            values = *reinterpret_cast<const Vec *>(p + index(0));
        } else {
#pragma unroll
            for (U j = 0; j < 4; ++j) values[j] = p[index(j)];
        }
        return values;
    };
    auto write = [&](float *p, Vec values) {
        if constexpr (VecIO && Streaming >= 2) {
            __builtin_nontemporal_store(values, reinterpret_cast<Vec *>(p + index(0)));
        } else if constexpr (VecIO) {
            *reinterpret_cast<Vec *>(p + index(0)) = values;
        } else {
#pragma unroll
            for (U j = 0; j < 4; ++j) p[index(j)] = values[j];
        }
    };
    float4 c[4];
    Vec h[3];
#pragma unroll
    for (U j = 0; j < 4; ++j)
        __builtin_memcpy(&c[j], coeff + 4 * index(j), sizeof(float4));
    if (t0 < count) {
#pragma unroll
        for (U k = 0; k < 3; ++k) {
            const int t = int(t0) - 1 - int(k);
            h[k] = read(t >= 0 ? x + t * 12288 : ring + ((pos + 3 + t) % 3) * 8192);
        }
    }
    // Runs can overwrite raw samples as soon as every wave has its history.
    __syncthreads();
    if (t0 >= count) return;
    auto update = [&](U t, Vec sample) {
        Vec z;
        float sums[4];
#pragma unroll
        for (U j = 0; j < 4; ++j) {
            float v = fmaf(c[j].w, sample[j], 0.f);
            v = fmaf(c[j].z, h[0][j], v);
            v = fmaf(c[j].y, h[1][j], v);
            v = fmaf(c[j].x, h[2][j], v);
            z[j] = v * sig(v);
            if constexpr (Normalize && !VectorQ) sums[j] = wave_sum(z[j] * z[j]);
        }
        h[2] = h[1];
        h[1] = h[0];
        h[0] = sample;
        if constexpr (Normalize && VectorQ) {
            z *= contiguous_scale(z);
        } else if constexpr (Normalize) {
            const float ss = (sums[0] + sums[2]) + (sums[1] + sums[3]);
            z *= 1.f / sqrtf(__shfl(ss, 0, 32) + 1.e-6f);
        }
        write(x + t * 12288, z);
    };
    U t = t0;
    if constexpr (Queue > 0) {
        // Read at most one new row per step. The queue drains within this
        // wave's interval, even if a short final run cannot fill it.
        Vec pending[Queue] = {};
#pragma unroll
        for (U i = 0; i < Queue; ++i) {
            if (t + i < t1) pending[i] = read(x + (t + i) * 12288);
        }
        for (; t < t1; ++t) {
            const Vec current = pending[0];
#pragma unroll
            for (U i = 1; i < Queue; ++i) pending[i-1] = pending[i];
            if (t + Queue < t1) pending[Queue-1] = read(x + (t + Queue) * 12288);
            update(t, current);
        }
    } else if constexpr (Prefetch) {
        Vec current = read(x + t0 * 12288);
        for (; t + 1 < t1; ++t) {
            const Vec next = read(x + (t + 1) * 12288);
            update(t, current);
            current = next;
        }
        update(t, current);
    } else {
        for (; t + Depth <= t1; t += Depth) {
            Vec samples[Depth];
#pragma unroll
            for (U i = 0; i < Depth; ++i) samples[i] = read(x + (t + i) * 12288);
#pragma unroll
            for (U i = 0; i < Depth; ++i) update(t + i, samples[i]);
        }
        if constexpr (Depth > 1) {
            for (; t < t1; ++t) update(t, read(x + t * 12288));
        }
    }
    // Publish raw samples from the registers once per run. Short runs may
    // contribute one or two rows. Only their owner may publish those rows.
#pragma unroll
    for (U k = 0; k < 3; ++k) {
        if (t1 > t0 + k && t1 + 2 >= count + k) {
            const U slot = (pos + t1 - 1 - k) % 3;
            write(ring + slot * 8192, h[k]);
        }
    }
}
} // namespace convx

#define CONVX_KERNEL(name, depth, vector_v) \
    KERNEL void name(float *x, const float *coeff, float *ring, U pos, U count) { \
        const U first = blockIdx.x / 2 * 128; \
        if (blockIdx.x % 2 == 0) convx::run<true, depth, false>(x, coeff, ring, pos, count, first); \
        else convx::run<false, depth, vector_v>(x, coeff, ring, pos, count, 4096 + first); \
    }
CONVX_KERNEL(convx_pair, 2, false)
CONVX_KERNEL(convx_quad, 4, false)
CONVX_KERNEL(convx_vec,  2, true)
#undef CONVX_KERNEL

#define CONVX_CONTIGUOUS(name, depth, prefetch, stagger) \
    KERNEL void name(float *x, const float *coeff, float *ring, U pos, U count) { \
        const U first = blockIdx.x / 2 * 128; \
        if (blockIdx.x % 2 == 0) \
            convx::run<true, depth, true, true, prefetch, stagger>(x, coeff, ring, pos, count, first); \
        else \
            convx::run<false, depth, true, true, prefetch, stagger>(x, coeff, ring, pos, count, 4096 + first); \
    }
CONVX_CONTIGUOUS(convx_pack,  1, false, false)
CONVX_CONTIGUOUS(convx_pack2, 2, false, false)
CONVX_CONTIGUOUS(convx_next,  1, true,  false)
CONVX_CONTIGUOUS(convx_skew,  1, true,  true)
#undef CONVX_CONTIGUOUS

// Compare the regular interleaved launch to consecutive Q/K heads followed
// by V. Streaming variants keep the same arithmetic and change cache hints.
#define CONVX_STREAM(name, ordered, queue, streaming) \
    KERNEL void name(float *x, const float *coeff, float *ring, U pos, U count) { \
        const U first = (ordered ? blockIdx.x : blockIdx.x / 2) * 128; \
        if (ordered ? blockIdx.x < 32 : blockIdx.x % 2 == 0) \
            convx::run<true, 1, true, true, false, false, queue, streaming>(x, coeff, ring, pos, count, first); \
        else \
            convx::run<false, 1, true, true, false, false, queue, streaming>( \
                x, coeff, ring, pos, count, ordered ? first : 4096 + first); \
    }
CONVX_STREAM(convx_line,   true,  0, 0)
CONVX_STREAM(convx_read2,  false, 2, 0)
CONVX_STREAM(convx_read4,  false, 4, 0)
CONVX_STREAM(convx_stream, false, 0, 1)
CONVX_STREAM(convx_cold,   false, 0, 2)
#undef CONVX_STREAM
