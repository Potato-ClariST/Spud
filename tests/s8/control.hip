// Test-only precision controls for the pinned sources in Test-Controls.ps1.
// The runtime does not link rocBLAS or these upstream translation units.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "r4d.h"
#define SPUD_CONTROL
#include "../../crates/spud/gemv.hip"

// Keep external linkage for HIP to resolve the instantiated kernel names on Windows.
namespace control {
constexpr int S = 128, HK = 16, HV = 32, C = (2 * HK + HV) * S, CONV_TILE = 64, V = HV * S;
// Strata, Copyright (c) 2026 Niko1221 and contributors, MIT.
// Use q4_gdn_wmma.cu's HF head order for both controls and the CPU oracle.
#define Q4_GDN_VH(qh, j) ((qh) * 2 + (j))
#define Q4_GDN_QH(vh) ((vh) / 2)
__device__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
#include "q4_gdn_wmma_g11.inc"
#include "q4_gdn_wmma_g12.inc"

void check(int result) {
    if (result) {
        std::fprintf(stderr, "control failure %d\n", result);
        std::exit(1);
    }
}
template <class T> struct Buffer {
    std::vector<T> h;
    T *d = nullptr;
    explicit Buffer(size_t n) : h(n) { check(hipMalloc(&d, n * sizeof(T))); }
    ~Buffer() { (void)hipFree(d); }
    void upload() { check(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice)); }
    void read() { check(hipMemcpy(h.data(), d, h.size() * sizeof(T), hipMemcpyDeviceToHost)); }
};
template <class F> double relative(const std::vector<float> &ref, F got) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = double(got(i)) - ref[i];
        diff += d * d;
        norm += double(ref[i]) * ref[i];
    }
    if (!std::isfinite(diff) || !(norm > 0))
        std::exit(1);
    return std::sqrt(diff / norm);
}
using B = unsigned short;
B bf(float x) {
    unsigned u;
    std::memcpy(&u, &x, 4);
    return B((u + 0x8000u) >> 16);
}
float unpack(B x) {
    unsigned u = unsigned(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class F> double median(F run) {
    using clock = std::chrono::steady_clock;
    double samples[11];
    for (int i = 0; i < 8; ++i)
        run();
    check(hipDeviceSynchronize());
    for (auto &dt : samples) {
        auto start = clock::now();
        for (int j = 0; j < 50; ++j)
            run();
        check(hipDeviceSynchronize());
        dt = std::chrono::duration<double, std::micro>(clock::now() - start).count() / 50;
    }
    std::sort(samples, samples + 11);
    return samples[5];
}
void scans(int T) {
    Buffer<float> h(T * C), z(T * V), gamma(S), beta(T * HV), gate(T * HV), prefix(T * HV);
    Buffer<float> rad_state(V * S), strata_state(V * S);
    Buffer<B> q(T * HK * S), k(T * HK * S), v(T * V), bz(T * V), inverse(T * HV * 64);
    Buffer<B> scan(T * V), rad(T * V), strata(T * V);
    Buffer<_Float16> tp(((T + 15) / 16) * HV * 2 * 16 * 16);
    Buffer<int> cu(2);
    cu.h[1] = T;
    std::vector<float> state(V * S), expected(T * V);
    for (int j = 0; j < S; ++j)
        gamma.h[j] = 1.f + j / 512.f;
    for (int t = 0; t < T; ++t) {
        float *row = h.h.data() + t * C;
        for (int i = 0; i < C; ++i)
            row[i] = std::sin((t + 11.) * (i + 7.) * .013);
        for (int a = 0; a < HK * 2; ++a) {
            float ss = 1.e-6f;
            for (int i = 0; i < S; ++i)
                ss += row[a * S + i] * row[a * S + i];
            for (int i = 0; i < S; ++i) {
                float f = row[a * S + i] /= std::sqrt(ss);
                (a < HK ? q : k).h[(t * HK + a % HK) * S + i] = bf(f);
            }
        }
        for (int a = 0; a < HV; ++a) {
            int p = t * HV + a;
            gate.h[p] = -.01f * (1 + p % 13);
            beta.h[p] = .2f + .03f * (p % 19);
            prefix.h[p] = gate.h[p] + (t % 64 ? prefix.h[p - HV] : 0);
            float *key = row + (HK + a / 2) * S, *query = row + a / 2 * S;
            float ss = 0;
            for (int j = 0; j < S; ++j) {
                int i = p * S + j;
                float value = row[HK * 2 * S + a * S + j];
                v.h[i] = bf(value);
                bz.h[i] = bf(z.h[i] = std::cos(.017 * i));
                float *w = state.data() + (a * S + j) * S;
                float pred = 0, y = 0;
                for (int c = 0; c < S; ++c) {
                    w[c] *= std::exp(gate.h[p]);
                    pred += w[c] * key[c];
                }
                float update = beta.h[p] * (value - pred);
                for (int c = 0; c < S; ++c) {
                    w[c] += update * key[c];
                    y += w[c] * query[c];
                }
                expected[i] = y / std::sqrt(float(S));
                ss += expected[i] * expected[i];
            }
            for (int j = 0; j < S; ++j) {
                int i = p * S + j;
                expected[i] *= gamma.h[j] / std::sqrt(ss / S + 1.e-6f) / (1 + std::exp(-z.h[i]));
            }
        }
    }
    h.upload();
    z.upload();
    gamma.upload();
    beta.upload();
    gate.upload();
    prefix.upload();
    q.upload();
    k.upload();
    v.upload();
    bz.upload();
    cu.upload();
    strata_state.upload();
    // Reset both FP32 states on the timed stream so each repetition
    // starts from the same initial condition. Inputs are already staged.
    auto bf16 = [&] {
        check(hipMemsetAsync(rad_state.d, 0, V * S * sizeof(float), nullptr));
        check(
            r4d_gdn_kkt_solve_k128_c64_bf16(k.d, beta.d, prefix.d, inverse.d, cu.d, 1, T, HV, HK, S, 64, nullptr));
        check(r4d_gdn_chunk_scan_k128_v128_c64_bf16(q.d, k.d, v.d, inverse.d, prefix.d, beta.d, nullptr, scan.d,
                                                    rad_state.d, cu.d, 1, HV, HK, S, S, 64,
                                                    1.f / std::sqrt(float(S)), 0, nullptr));
        check(r4d_gdn_gated_rmsnorm_h128_bf16(scan.d, bz.d, gamma.d, rad.d, T * HV, S, S, S, HV, V, S, 1.e-6f, 1,
                                              nullptr));
    };
    auto fp16 = [&] {
        check(hipMemsetAsync(strata_state.d, 0, V * S * sizeof(float), nullptr));
        gdn_w12_prep_kernel<false><<<dim3(HK, (T + 15) / 16), 32 * GW_VPK>>>(h.d, nullptr, gate.d, beta.d, tp.d, T);
        gdn_w12_scan_kernel<true, false><<<HV, GW_NW * 32>>>(strata_state.d, h.d, nullptr, gate.d, beta.d, z.d,
                                                             gamma.d, reinterpret_cast<const unsigned *>(tp.d),
                                                             1.e-6f, strata.d, T, V);
        check(hipGetLastError());
    };
    bf16();
    fp16();
    rad.read();
    strata.read();
    rad_state.read();
    strata_state.read();
    std::printf("T=%d relative L2 gated output and state\nRadiance %.8g %.8g\nStrata %.8g %.8g\n", T,
                relative(expected, [&](size_t i) { return unpack(rad.h[i]); }),
                relative(state, [&](size_t i) { return rad_state.h[i]; }),
                relative(expected, [&](size_t i) { return __half2float(__ushort_as_half(strata.h[i])); }),
                relative(state, [&](size_t i) { return strata_state.h[(i % S) * V + i / S]; }));
    std::printf("T=%d median us including state reset, Radiance %.3f Strata %.3f\n",
                T, median(bf16), median(fp16));
}
// IQ4_XS uses MMQ's D4 layout. Isolate the 32-value Q8_1 activation
// conversion from ggml-cuda/quantize.cu at 65c9b158 (ggml authors, MIT).
// This is a precision screen, not an integer MMQ throughput measurement.
__global__ void q8_roundtrip(const float *in, float *out) {
    int i = blockIdx.x * 32 + threadIdx.x;
    float f = in[i], a = fabsf(f);
    for (int d = 16; d; d /= 2)
        a = fmaxf(a, __shfl_xor(a, d, 32));
    float inv = a == 0 ? 1.f : 127.f / a;
    out[i] = roundf(f * inv) * (1.f / inv);
}
__global__ void expand(const Byte *raw, float *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = weight(7, Block{raw + blockIdx.x * 136, 1}, threadIdx.x);
}
void projections() {
    constexpr int K = 2048, N = 512, M = 64;
    Buffer<Byte> raw(K * N / 256 * 136);
    Buffer<unsigned> routes(M);
    Buffer<float> expanded(K * N), x(K * M), q8(K * M), y(N * M), ref(N * M);
    for (unsigned i = 0; i < raw.h.size(); ++i)
        raw.h[i] = i % 136 == 1 ? 0x20 : Byte(41 * i + 17 * (i / 136));
    for (unsigned i = 0; i < x.h.size(); ++i)
        x.h[i] = std::sin(i * .137);
    for (unsigned i = 0; i < M; ++i)
        routes.h[i] = i << 8;
    raw.upload();
    x.upload();
    routes.upload();
    rocblas_handle handle;
    check(rocblas_create_handle(&handle));
    auto dense = [&](float *input) {
        expand<<<K * N / 256, 256>>>(raw.d, expanded.d);
        const float one = 1, zero = 0;
        check(rocblas_sgemm(handle, rocblas_operation_transpose, rocblas_operation_none, N, M, K, &one,
                            expanded.d, K, input, K, &zero, y.d, N));
    };
    auto tile = [&] {
        project_tile<<<dim3(N / 4, M / 4), 128>>>(raw.d, x.d, ref.d, N, K, 7, 256, 136, 1, M, K);
    };
    auto pairs = [&] { prompt_iq4<<<dim3(N / 4, M), 128>>>(raw.d, x.d, y.d, routes.d); };
    tile();
    ref.read();
    pairs();
    y.read();
    check(std::memcmp(y.h.data(), ref.h.data(), ref.h.size() * sizeof(float)));
    dense(x.d);
    y.read();
    double full = relative(ref.h, [&](size_t i) { return y.h[i]; });
    q8_roundtrip<<<K * M / 32, 32>>>(x.d, q8.d);
    dense(q8.d);
    y.read();
    double quant = relative(ref.h, [&](size_t i) { return y.h[i]; });
    std::printf("IQ4_XS 64x2048x512 FP32 SGEMM relative L2 %.8g with Q8_1 D4 %.8g\n", full, quant);
    std::printf("hot median us pairs %.3f tile %.3f expand+SGEMM %.3f\n", median(pairs), median(tile),
                median([&] { dense(x.d); }));
    check(rocblas_destroy_handle(handle));
    check(full > 1.e-5);
}
} // namespace control

#ifndef __HIP_DEVICE_COMPILE__
int main() {
    control::scans(67);
    control::scans(512);
    control::projections();
    return 0;
}
#endif
