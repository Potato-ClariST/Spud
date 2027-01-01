// Isolated Wave32 RMSNorm trials. Include after prompt16_formats.hip.
// Match dense::rms_scale and p16_norm_pack on the HALF operand route.
#pragma once
namespace half_tiles {
template<int Bit>
__device__ __forceinline__ double exchange(double v) {
    const uint2 words = __builtin_bit_cast(uint2, v);
    const uint2 peer = {wave_partner<Bit>(words.x), wave_partner<Bit>(words.y)};
    return __builtin_bit_cast(double, peer);
}

__device__ __forceinline__ double wave_total(double v) {
    v += exchange<16>(v);
    v += exchange<8>(v);
    v += exchange<4>(v);
    v += exchange<2>(v);
    return v + exchange<1>(v);
}

// FP64 sums stay in the original XOR order. Transfer both 32-bit words
// with DPP/permlane. One barrier still separates the two wave reductions.
__device__ __forceinline__ float rms(double sum, U width, float eps) {
    __shared__ double totals[8];
    const U lane = threadIdx.x % 32;
    sum = wave_total(sum);
    if (!lane) totals[threadIdx.x / 32] = sum;
    __syncthreads();
    const double y = wave_total(lane < 8 ? totals[lane] : 0.);
    const float variance = __fdiv_rn(float(y), float(width)) + eps;
    return __fdiv_rn(1.f, float(sqrt(double(variance))));
}

enum class Output { Vector, Scalar, Pair };

template<U K, Output Mode>
__device__ __forceinline__ void normalized(const float *x, const float *gain, _Float16 *out,
                                           U k, U count, float eps, float bias) {
    constexpr U Steps = K / 256;
    static_assert(Mode == Output::Vector || (K && K % 512 == 0));
    const U row = blockIdx.x, tid = threadIdx.x;
    if constexpr (K) k = K;
    x += size_t(row) * k;
    double sum = 0.;
    float saved[Steps ? Steps : 1];
    if constexpr (K) {
#pragma unroll
        for (U i = 0; i < Steps; ++i) {
            const float v = x[tid + i * 256];
            sum = fma(double(v), double(v), sum);
            if constexpr (Mode != Output::Vector) saved[i] = v;
        }
    } else {
        for (U j = tid; j < k; j += 256) sum = fma(double(x[j]), double(x[j]), sum);
    }
    const float inv = rms(sum, k, eps);
    auto at = [&](U col) { return (size_t(col / 16) * count + row) * 16 + col % 16; };
    if constexpr (Mode == Output::Vector) {
        for (U j = tid * 8; j < k; j += 2048) {
            const auto v = p16::load8(x + j) * inv * (p16::load8(gain + j) + bias);
            *reinterpret_cast<p16::H8 *>(out + at(j)) = __builtin_convertvector(v * p16::XS, p16::H8);
        }
    } else {
        auto element = [&](U i) {
            const float v = (saved[i] * inv) * (gain[tid + 256 * i] + bias);
            return _Float16(v * p16::XS);
        };
        if constexpr (Mode == Output::Scalar) {
#pragma unroll
            for (U i = 0; i < Steps; ++i) out[at(tid + 256 * i)] = element(i);
        } else {
            // Neighbours exchange the low/high halves of two successive
            // columns. Each lane writes a distinct aligned adjacent pair.
#pragma unroll
            for (U i = 0; i < Steps; i += 2) {
                const U bits = __builtin_bit_cast(U, (p16::H2{element(i), element(i+1)}));
                const U peer = wave_partner<1>(bits);
                const U word = tid & 1 ? (bits & 0xffff0000u) | (peer >> 16)
                                       : (bits & 0xffffu) | (peer << 16);
                const U col = (tid & ~1u) + 256 * (i + (tid & 1));
                *reinterpret_cast<p16::H2 *>(out + at(col)) = __builtin_bit_cast(p16::H2, word);
            }
        }
    }
}

template<Output Mode>
__device__ __forceinline__ void norm(const float *x, const float *gain, _Float16 *out,
                                     U k, U count, U eps, U offset) {
    const float e = __uint_as_float(eps), b = __uint_as_float(offset);
    if (k == 6656) normalized<6656, Mode>(x, gain, out, k, count, e, b);
    else if (k == 3072) normalized<3072, Mode>(x, gain, out, k, count, e, b);
    else if (k == 2048) normalized<2048, Mode>(x, gain, out, k, count, e, b);
    else normalized<0, Output::Vector>(x, gain, out, k, count, e, b);
}
} // namespace half_tiles

#define HALF_NORM(name, mode) \
    KERNEL void name(const float *x, const float *gain, _Float16 *out, U k, U count, U eps, U offset) { \
        half_tiles::norm<half_tiles::Output::mode>(x, gain, out, k, count, eps, offset); \
    }
HALF_NORM(p16x_norm_vector, Vector)
HALF_NORM(p16x_norm_cache,  Scalar)
HALF_NORM(p16x_norm_pair,   Pair)
#undef HALF_NORM
