#include "mmvq.hpp"
#include "kernels/shared/norm/rms.hpp"

// Match the CPU activation blocks used by hyper-connections and experts.
// K-quants consume one Q8_K scale per 256 values. A positive scale and
// sign-reversed codes represent the same dot as GGML's signed scale.
__device__ inline void hc_operand(float v, block_q8_1 *out, U k, U layout, U stride, U row, U g, bool superblock) {
    float a = warp_reduce_max<32>(isfinite(v) ? fabsf(v) : INFINITY);
    if (superblock) {
        __shared__ float peaks[8];
        if (!(threadIdx.x % 32)) peaks[threadIdx.x / 32] = a;
        __syncthreads();
        a = warp_reduce_max<32>(peaks[threadIdx.x % 8]);
    }
    float inv = a > 0 ? 127.f / a : 0.f;
    int q = a > 0 && isfinite(a) ? int(nearbyintf(v * inv)) : 0;
    float d = superblock ? (a > 0 ? 1.f / inv : 0.f) : float((_Float16)(a / 127.f));
    store_wave(q, d, out, k, layout, stride, row, g);
}

// One lane per value. The test oracle for pack_reference.
#ifdef SPUD_TEST
KERNEL void pack_lanes(const float *x, block_q8_1 *out, U k, U pitch, U layout, U stride,
                       U superblock, const U *routes, U start) {
    U i = blockIdx.x * 256 + threadIdx.x;
    U row = start + blockIdx.y, token = routes ? routes[row] >> 8 : row;
    hc_operand(x[token * pitch + i], out, k, layout, stride, row, i / 32, superblock);
}
#endif

// The same blocks as pack_lanes, with eight values per lane and one wave per
// 256 values. Maxima and integer sums do not depend on the reduction order.
__device__ inline void pack_eight(const float (&v)[8], block_q8_1 *out, U k, U layout, U stride,
                                  U row, U g, bool superblock) {
    U lane = threadIdx.x % 32;
    float a = 0.f;
    for (int e = 0; e < 8; e++) a = fmaxf(a, isfinite(v[e]) ? fabsf(v[e]) : INFINITY);
    for (U m = 1; m < (superblock ? 32u : 4u); m *= 2) a = fmaxf(a, __shfl_xor(a, m, 32));
    float inv = a > 0 ? 127.f / a : 0.f;
    bool live = a > 0 && isfinite(a);
    int sum = 0;
    uint2 bytes = make_uint2(0, 0);
    for (int e = 0; e < 8; e++) {
        int q = live ? int(nearbyintf(v[e] * inv)) : 0;
        sum += q;
        (e < 4 ? bytes.x : bytes.y) |= uint32_t(uint8_t(q)) << (8 * (e % 4));
    }
    sum += __shfl_xor(sum, 1, 32);
    sum += __shfl_xor(sum, 2, 32);
    float d = superblock ? (a > 0 ? 1.f / inv : 0.f) : float((_Float16)(a / 127.f));
    bool first = !(lane % 4);
    if (!layout) {
        block_q8_1 &b = out[row * (k / 32) + g];
        uint32_t *qs = reinterpret_cast<uint32_t *>(b.qs + lane % 4 * 8);
        qs[0] = bytes.x;
        qs[1] = bytes.y;
        if (first) b.ds = make_half2(d, d * sum);
    } else {
        auto &b = reinterpret_cast<block_q8_1_mmq *>(out)[(g / 4) * stride + row];
        *reinterpret_cast<uint2 *>(b.qs + 32 * (g % 4) + lane % 4 * 8) = bytes;
        if (first) {
            if (layout == 2)
                b.ds4[g % 4] = make_half2(d, d * sum);
            else
                b.d4[g % 4] = d;
        }
    }
}

// Requires 16-byte aligned rows.
KERNEL void pack_reference(const float *x, block_q8_1 *out, U k, U pitch, U layout, U stride,
                           U superblock, const U *routes, U start, U rows) {
    U lane = threadIdx.x % 32, s = blockIdx.x * 8 + threadIdx.x / 32, per = k / 256;
    if (s >= rows * per) return;
    U row = start + s / per, token = routes ? routes[row] >> 8 : row;
    U i = s % per * 256 + lane * 8;
    const float4 *src = reinterpret_cast<const float4 *>(x + token * pitch + i);
    const float4 lo = src[0], hi = src[1];
    const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    pack_eight(v, out, k, layout, stride, row, i / 32, superblock);
}

// SwiGLU as in the swiglu kernel, then the blocks of pack_reference.
// Rows are contiguous and 16-byte aligned.
KERNEL void pack_swiglu(const float *gate, const float *up, block_q8_1 *out, U k, U layout, U stride,
                        U superblock, U rows) {
    U lane = threadIdx.x % 32, s = blockIdx.x * 8 + threadIdx.x / 32, per = k / 256;
    if (s >= rows * per) return;
    U row = s / per, i = row * k + s % per * 256 + lane * 8;
    const float4 *gp = reinterpret_cast<const float4 *>(gate + i);
    const float4 *upp = reinterpret_cast<const float4 *>(up + i);
    const float4 g0 = gp[0], g1 = gp[1], u0 = upp[0], u1 = upp[1];
    const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const float us[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[8];
    for (int e = 0; e < 8; e++) v[e] = gs[e] * (sig(gs[e]) * us[e]);
    pack_eight(v, out, k, layout, stride, row, i % k / 32, superblock);
}

// Prompt hyper-connections: norm over each 2,048-value stream row with the
// same sums, then the blocks of pack_reference for the token's 8,192 values.
// 256 threads, eight values per thread. One block per stream row.
// With `code`, first add the previous sublayer's output to the stream as
// write_streams does and store the sum. Each row's RMS scale is stored instead of
// the normalized row: read_streams recomputes it with the same expression.
KERNEL void norm_pack(float *streams, const float *code, const float *values, const float *gain,
                      float *scales, block_q8_1 *q, U width, U layout, U stride) {
    U b = blockIdx.x, t = threadIdx.x;
    float *x = streams + b*width;
    float c = 0.f;
    if (code) {
        c = code[(b/4)*260 + 256 + b%4];
        values += (b/4)*width;
    }
    float ss = 0.f;
    for (U j=t; j<width; j+=blockDim.x) {
        float y = x[j];
        if (code) y += c*values[j];
        ss += y*y;
    }
    // Every thread has read its old values before any stream write below.
    float r = spud::rms::fp32_scale(ss, width, 1.e-6f);
    if (!t) scales[b] = r;
    U j = t * 8;
    float4 *xp = reinterpret_cast<float4 *>(x + j);
    const float4 *gp = reinterpret_cast<const float4 *>(gain + (b%4)*width + j);
    const float4 x0 = xp[0], x1 = xp[1], g0 = gp[0], g1 = gp[1];
    float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    if (code) {
        const float4 *vp = reinterpret_cast<const float4 *>(values + j);
        const float4 v0 = vp[0], v1 = vp[1];
        const float vs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (int e = 0; e < 8; e++) xs[e] += c*vs[e];
        xp[0] = make_float4(xs[0], xs[1], xs[2], xs[3]);
        xp[1] = make_float4(xs[4], xs[5], xs[6], xs[7]);
    }
    float v[8];
    for (int e = 0; e < 8; e++) v[e] = spud::rms::gain_first(xs[e], r, gs[e]);
    pack_eight(v, q, 4 * width, layout, stride, b / 4, ((b % 4) * width + j) / 32, false);
}

// Prompt MMQ packs 2,048 values per stream with 256 threads. Keep the
// injected values in LDS across the norm reduction so both inputs are
// read only once. Decode keeps the smaller norm_pack workgroup footprint.
KERNEL void norm_pack_prompt(float *streams, const float *code, const float *values,
                             const float *gain, float *scales, block_q8_1 *q,
                             U width, U /* layout */, U stride) {
    __shared__ float4 saved[512];
    const U b = blockIdx.x, t = threadIdx.x, stream = b % 4;
    auto *x = reinterpret_cast<float4 *>(streams + b * 2048);
    const float c = code ? code[(b / 4) * 260 + 256 + stream] : 0.f;
#pragma unroll
    for (U k = 0; k < 2; ++k) {
        const U at = t + k * 256;
        float4 v = x[at];
        if (code) {
            v += c * reinterpret_cast<const float4 *>(values + (b / 4) * 2048)[at];
            x[at] = v;
        }
        saved[at] = v;
    }
    __syncthreads();
    // Issue the contiguous pack loads before the strided RMS reduction.
    const auto *g = reinterpret_cast<const float4 *>(gain + stream * 2048 + t * 8);
    const float4 x0 = saved[t * 2], x1 = saved[t * 2 + 1], g0 = g[0], g1 = g[1];
    // Match the reference's strided FP32 accumulation. Explicit FMA keeps
    // the compiler from contracting the first two squares in reverse order.
    float ss = 0.f;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const float y = reinterpret_cast<const float *>(saved)[t + i * 256];
        ss = __fmaf_rn(y, y, ss);
    }
    const float r = spud::rms::fp32_scale(ss, width, 1.e-6f);
    if (!t) scales[b] = r;
    const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    float v[8];
    for (int e = 0; e < 8; ++e) v[e] = spud::rms::gain_first(xs[e], r, gs[e]);
    // Only the transposed Q8 prompt layout is dispatched here. It does
    // not consume the auxiliary sums used by other activation formats.
    pack_eight(v, q, 8192, 1, stride, b / 4, stream * 64 + t / 4, false);
}

// The activation of the read gates, in place or as the blocks of the up
// projection. Four write gates may follow them.
KERNEL void hc_code(float *code, U write, block_q8_1 *q, U superblock) {
    code += blockIdx.x*(write ? 260 : 256);
    U i = threadIdx.x;
    float v = .25f * code[i];
    v *= sig(v);
    if (q) hc_operand(v, q, 256, 0, 0, blockIdx.x, i / 32, superblock);
    else code[i] = v;
    if (write && i < 4) code[256 + i] = 2.f * sig(.25f * code[256 + i]);
}

// The prompt up projection consumes transposed Q8 blocks. Only the four
// injection coefficients need to survive in FP32 for the next sublayer.
KERNEL void hc_code_prompt(float *code, U write, block_q8_1 *q, U stride) {
    code += blockIdx.x * (write ? 260 : 256);
    const U i = threadIdx.x;
    const float v = .25f * code[i];
    hc_operand(v * sig(v), q, 256, 1, stride, blockIdx.x, i / 32, false);
    if (write && i < 4) code[256 + i] = 2.f * sig(.25f * code[256 + i]);
}

WINDOW_MV(q8, Q8_0, q8_0)
WINDOW_MV(q8k, Q8_K, q8_K)
WINDOW_MV(q4, Q4_K, q4_K)
WINDOW_MV(q5, Q5_K, q5_K)
WINDOW_MV(q6, Q6_K, q6_K)

// Qwen4 verifier projections. Fix the stride and unroll independent block
// loads, keeping the serial MMVQ lane assignment and FP32 reduction order.
template<ggml_type T, int VDR, auto dot, int K, int N, int ILP>
__device__ __forceinline__ void fixed_k_window(const void *w, const block_q8_1 *x, float *out, U rows) {
    const U lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    float sum[N] = {};
    row_sums<T, VDR, dot, N, 32, ILP>(w, x, K, row * (K / ggml_cuda_type_traits<T>::qk), lane,
                                     [](int j) { return j * (K / 32); }, sum);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float value = wave_sum(sum[j]);
        if (!lane) out[j * rows + row] = value;
    }
}

#define K_WINDOW(name, type, dot, k, ilp3, ilp4) \
    KERNEL void name(const void *w, const block_q8_1 *x, float *out, U rows, U n) { \
        if (n == 4) fixed_k_window<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1, k, 4, ilp4>(w, x, out, rows); \
        else fixed_k_window<GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1, k, 3, ilp3>(w, x, out, rows); \
    }
K_WINDOW(window_q6_head, Q6_K, q6_K, 2048, 4, 4)
K_WINDOW(window_q5_attn, Q5_K, q5_K, 2048, 2, 1)
#undef K_WINDOW

// A 256-column Q6_K projection has a single weight block per output
// row. The serial dot uses 16 lanes and leaves the other 16 at +0.
// Compute two rows per wave and retain that first addition, including
// its signed-zero behaviour, before the remaining XOR exchanges.
template<int N>
__device__ __forceinline__ void q6_hc_up(const void *w, const block_q8_1 *x, float *out, U rows) {
    static_assert(ggml_cuda_type_traits<GGML_TYPE_Q6_K>::qi / VDR_Q6_K_Q8_1_MMVQ == 16);
    const U lane = threadIdx.x % 16, row = blockIdx.x * 4 + threadIdx.x / 16;
    float sum[N] = {};
    row_sums<GGML_TYPE_Q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, N, 16, 1>(
        w, x, 256, row, lane, [](int j) { return j * 8; }, sum);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float value = half_wave_sum(__fadd_rn(sum[j], 0.f));
        if (!lane) out[j * rows + row] = value;
    }
}
KERNEL void window_q6_hc_up(const void *w, const block_q8_1 *x, float *out, U rows, U n) {
    if (n == 3) q6_hc_up<3>(w, x, out, rows);
    else q6_hc_up<4>(w, x, out, rows);
}

// Dense Q8 windows that divide evenly into 256-element wave steps.
// Preserve each lane's original sequence of scaled dots and wave_sum tree.
template<int K, int N, int ILP>
__device__ __forceinline__ void fixed_q8_window(const block_q8_0 *w, const block_q8_1 *x,
                                                float *out, U rows) {
    static_assert(K % 256 == 0 && VDR_Q8_0_Q8_1_MMVQ == 2);
    const U lane = threadIdx.x % 32;
    const U row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    constexpr int stride = K / 32;
    const U base = row * stride;
    const U offset = 2 * (lane % 4);
    float sums[N] = {};
#pragma unroll ILP
    for (int i = 0; i < K / 256; ++i) {
        const U b = i * 8 + lane / 4;
        const auto &weight = w[base + b];
        const int v[2] = {get_int_b2(weight.qs, offset), get_int_b2(weight.qs, offset + 1)};
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const auto &a = x[j * stride + b];
            const int u[2] = {get_int_b4(a.qs, offset), get_int_b4(a.qs, offset + 1)};
            sums[j] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, weight.d, __low2half(a.ds));
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float value = wave_sum(sums[j]);
        if (!lane) out[j * rows + row] = value;
    }
}

// All short verification widths share the same native weight format.
// Keep K and the number of active columns constant inside the dot loop.
template<int K, int ILP>
__device__ __forceinline__ void q8_columns(const block_q8_0 *w, const block_q8_1 *x,
                                          float *out, U rows, U n) {
    if (n == 4) fixed_q8_window<K,4,ILP>(w, x, out, rows);
    else if (n == 3) fixed_q8_window<K,3,ILP>(w, x, out, rows);
    else fixed_q8_window<K,2,K == 8192 ? 8 : ILP>(w, x, out, rows);
}

#define Q8_COLUMNS(name, k, ilp) \
    KERNEL void name(const block_q8_0 *w, const block_q8_1 *x, float *out, U rows, U n) { \
        q8_columns<k,ilp>(w, x, out, rows, n); \
    }
Q8_COLUMNS(window_q8_hc_down, 8192, 4)
Q8_COLUMNS(window_q8_hc_up, 256, 1)
// Additional geometries for the isolated evaluation fixture only.
#ifdef SPUD_DFLASH
Q8_COLUMNS(window_q8_k2048, 2048, 4)
Q8_COLUMNS(window_q8_k4096, 4096, 4)
#endif
#undef Q8_COLUMNS

// Five inputs per token: the normalized embedding, then four residuals.
KERNEL void pack_eh(const float *e, const float *h, block_q8_1 *q) {
    U row = blockIdx.x / 16, i = (blockIdx.x % 16) * 128 + threadIdx.x;
    U t = blockIdx.y;
    float v = row ? h[t*8192 + (row-1)*2048 + i] : e[t*8192 + i];
    pack_wave(v, q, 2048, 0, 0, t*5 + row, i/32);
}

// Keep the embedding partial in registers, before the wave reduction.
KERNEL void shared_eh(const void *w, const block_q8_1 *q, float *y) {
    constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
    constexpr int lanes = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qi / vdr;
    U row = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    q += blockIdx.y * 320;
    y += blockIdx.y * 8192;
    float common = 0.f;
    for (U b = lane / lanes; b < 8; b += 32 / lanes)
        common += vec_dot_q5_K_q8_1(w, q + 8*b, row*16 + b, vdr*(lane%lanes));
    float sums[4] = {common, common, common, common};
    for (U b = lane / lanes; b < 8; b += 32 / lanes) {
#pragma unroll
        for (U j=0; j<4; ++j)
            sums[j] += vec_dot_q5_K_q8_1(w, q + 64*(1+j) + 8*b, row*16 + 8 + b, vdr*(lane%lanes));
    }
#pragma unroll
    for (U j=0; j<4; ++j) {
        float v = wave_sum(sums[j]);
        if (!lane) y[2048*j+row] = v;
    }
}

// Strata q4_moe.cu k_gemv (68d642db, MIT) schedules gate and up in one
// grid. Slot zero here is the shared Q8_0 expert. Other slots are sorted
// resident IDs. All slots share the same quantized input and ggml dots.
KERNEL void decode_gu(const void *sg, const void *su, const void *rg, const void *ru,
                      const block_q8_1 *x, float *gu, unsigned long long ids) {
    U p = blockIdx.y / 2, up = blockIdx.y % 2;
    float *dst = gu + blockIdx.y * 512;
    if (!p)
        spud_mmvq<GGML_TYPE_Q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(up ? su : sg, x, dst, 2048, 512, 0);
    else
        spud_mmvq<GGML_TYPE_IQ4_XS, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
            up ? ru : rg, x, dst, 2048, 512, (ids >> (8 * (p - 1))) & 255);
}

KERNEL void decode_down(const void *sd, const void *rd, const block_q8_1 *x,
                        float *shared, float *routed, unsigned long long ids) {
    U p = blockIdx.y;
    if (!p)
        spud_mmvq<GGML_TYPE_Q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(sd, x, shared, 512, 2048, 0);
    else
        spud_mmvq<GGML_TYPE_Q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
            rd, x + p * 16, routed + (p - 1) * 2048, 512, 2048, (ids >> (8 * (p - 1))) & 255);
}

// Reuse one D4 encoding per token. Materialize the contiguous pair order
// required by the unmodified ggml MMQ loader. Each block is nine uint4s.
// Rows past the last pair are left as they are, as pack_reference does.
KERNEL void gather_d4(const uint4 *x, uint4 *out, const U *routes, U tokens, U pairs) {
    static_assert(sizeof(block_q8_1_mmq) == 9 * sizeof(uint4));
    const U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs * 9) return;
    const U token = routes[i / 9] >> 8;
    out[blockIdx.y * (pairs + 64) * 9 + i] =
        x[(blockIdx.y * (tokens + 64) + token) * 9 + i % 9];
}

SPUD_TUNED(MMVQ) SPUD_PACKED(MMVQ)
PROMPT_MV(q8k, Q8_K, q8_K)

#include "dense_operand.hpp"
// Keep the same floating-point contraction mode as the native dots.
#include "ops/iq_decode.hip"
