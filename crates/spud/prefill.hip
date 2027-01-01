// Four prompt rows share each decoded weight. Preserve project() lane
// assignment, full precision activations and the ordered FP32 shuffle tree.
// The last tile reuses a valid row for inactive lanes and suppresses stores.
KERNEL void project_tile(const Byte *data, const float *x, float *out, U rows, U cols,
                         U type, U elements, U bytes, U count, U pitch) {
    U row = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (row >= rows) return;
    U first = blockIdx.y*4;
    float sums[4] = {};
    for (U j = lane; j < cols; j += 32) {
        float w = matrix_weight(data, row, j, cols, type, elements, bytes);
        #pragma unroll
        for (U t = 0; t < 4; ++t)
            sums[t] = fmaf(x[min(first+t, count-1)*pitch+j], w, sums[t]);
    }
    #pragma unroll
    for (U t = 0; t < 4; ++t) {
        for (int d = 16; d; d /= 2) sums[t] += __shfl_down(sums[t], d, 32);
        if (!lane && first+t < count) out[(first+t)*rows+row] = sums[t];
    }
}

// Extend the Strata per-pair dispatch in gemv.hip to expert-sorted prompt
// routes. Each descriptor holds (token << 8) | expert. Down reads the
// matching intermediate slot. mix restores token and router order.
template<bool Down>
__device__ void expert_tile(const Byte *weights, const float *x, float *out, const U *routes) {
    U p = blockIdx.y, pair = routes[p];
    const Byte *base = weights + size_t(pair & 255)*4096*(Down ? 144 : 136);
    if constexpr (Down)
        contiguous<4,144,512,8,2>(base, x+p*512, out+p*2048);
    else
        contiguous<7,136,2048,8,4>(base, x+(pair>>8)*2048, out+p*512);
}

KERNEL void prompt_iq4(const Byte *data, const float *x, float *out, const U *routes) {
    expert_tile<false>(data, x, out, routes);
}

KERNEL void prompt_q4(const Byte *data, const float *x, float *out, const U *routes) {
    expert_tile<true>(data, x, out, routes);
}

// Plain F32, F16 and BF16 planes for long prompt tiles. Each lane keeps
// project()'s column class (j % 32), its FMA order and the shuffle tree for
// eight rows and eight tokens, so each load feeds eight outputs. Four waves
// cover 32 rows and two cover 16 tokens. Larger tiles spill on gfx1201.
template<U Type>
__device__ inline float plane(const Byte *data, U index) {
    if constexpr (Type == 0) return reinterpret_cast<const float *>(data)[index];
    else if constexpr (Type == 1) return __half2float(reinterpret_cast<const __half *>(data)[index]);
    else return __uint_as_float(U(reinterpret_cast<const unsigned short *>(data)[index]) << 16);
}

template<U Type>
__device__ void wide_tile(const Byte *__restrict__ data, const float *__restrict__ x,
                          float *__restrict__ out, U rows, U cols, U count, U pitch) {
    constexpr U R = 8, T = 8;
    U wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    U row0 = (blockIdx.x * 4 + wave % 4) * R;
    U tok0 = (blockIdx.y * 2 + wave / 4) * T;
    if (row0 >= rows || tok0 >= count) return;
    U w[R];
    const float *a[T];
#pragma unroll
    for (U r = 0; r < R; ++r) w[r] = min(row0 + r, rows - 1) * cols;
#pragma unroll
    for (U t = 0; t < T; ++t) a[t] = x + min(tok0 + t, count - 1) * pitch;
    float s[R][T] = {};
    for (U j = lane; j < cols; j += 32) {
        float v[R], u[T];
#pragma unroll
        for (U r = 0; r < R; ++r) v[r] = plane<Type>(data, w[r] + j);
#pragma unroll
        for (U t = 0; t < T; ++t) u[t] = a[t][j];
#pragma unroll
        for (U r = 0; r < R; ++r)
#pragma unroll
            for (U t = 0; t < T; ++t) s[r][t] = fmaf(u[t], v[r], s[r][t]);
    }
#pragma unroll
    for (U r = 0; r < R; ++r)
#pragma unroll
        for (U t = 0; t < T; ++t) {
            float sum = s[r][t];
            for (int d = 16; d; d /= 2) sum += __shfl_down(sum, d, 32);
            if (!lane && row0 + r < rows && tok0 + t < count) out[(tok0 + t) * rows + row0 + r] = sum;
        }
}

#define WIDE(name, type) \
    KERNEL void name(const Byte *data, const float *x, float *out, U rows, U cols, U count, U pitch) { \
        wide_tile<type>(data, x, out, rows, cols, count, pitch); \
    }
WIDE(project_wide_f32, 0)
WIDE(project_wide_f16, 1)
WIDE(project_wide_bf16, 2)

// BF16 planes on the matrix units, for long prompt tiles. An FP32 activation
// equals the sum of three BF16 values: round, take the remainder, repeat. Every
// product is then exact. The units add with less than FP32 precision, so the
// leading part accumulates over BLOCK steps before each FP32 addition. The other
// parts are at least 2^8 smaller and keep one accumulator.
// FP32 planes qualify when all their weights are BF16 values.
namespace plane_wmma {
using F4 = float __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
using S8 = short __attribute__((ext_vector_type(8)));
constexpr U PARTS = 3, BLOCK = 4, R = 2, T = 2, WAVES = 4;
__device__ __forceinline__ F8 mma(S8 a, S8 b, F8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
// The empty statement keeps one 128-bit load. Without it the compiler loads
// the upper half of every word on its own.
__device__ __forceinline__ F4 load4(const float *p) {
    F4 v = *reinterpret_cast<const F4 *>(p);
    asm volatile("" : "+v"(v));
    return v;
}
template<U Type>
__device__ __forceinline__ S8 weights(const Byte *data, size_t index) {
    if constexpr (Type == 2) return *reinterpret_cast<const S8 *>(data + index * 2);
    const float *p = reinterpret_cast<const float *>(data) + index;
    const F4 lo = load4(p), hi = load4(p + 4);
    S8 out;
#pragma unroll
    for (U e = 0; e < 4; ++e) {
        out[e] = short(__float_as_uint(lo[e]) >> 16);
        out[e + 4] = short(__float_as_uint(hi[e]) >> 16);
    }
    return out;
}
struct Split { S8 part[PARTS]; };
__device__ __forceinline__ Split split(const float *p) {
    const F4 lo = reinterpret_cast<const F4 *>(p)[0], hi = reinterpret_cast<const F4 *>(p)[1];
    Split out;
#pragma unroll
    for (U e = 0; e < 8; ++e) {
        float rest = e < 4 ? lo[e] : hi[e - 4];
#pragma unroll
        for (U k = 0; k < PARTS; ++k) {
            const U high = (__float_as_uint(rest) + 0x8000u) & 0xffff0000u;
            out.part[k][e] = short(high >> 16);
            rest -= __uint_as_float(high);
        }
    }
    return out;
}
}

// ROWS of the four waves in a group take different rows, the rest take
// different tokens. Matrices beyond the cache should share each weight load
// between more tokens.
template<U Type, U ROWS>
__device__ void plane_tile(const Byte *__restrict__ data, const float *__restrict__ x,
                           float *__restrict__ out, U rows, U cols, U count, U pitch) {
    using namespace plane_wmma;
    const U wave = threadIdx.x / 32, c = threadIdx.x % 16, hi = threadIdx.x % 32 / 16;
    const U row0 = (blockIdx.x * ROWS + wave % ROWS) * 16 * R;
    const U tok0 = (blockIdx.y * (WAVES / ROWS) + wave / ROWS) * 16 * T;
    if (row0 >= rows || tok0 >= count) return;
    // A holds token c and B holds matrix row c, both columns 8*hi..8*hi+7 of a
    // 16-wide step. D returns tokens 8*hi..8*hi+7 against row c.
    size_t w[R];
    const float *a[T];
#pragma unroll
    for (U r = 0; r < R; ++r) w[r] = size_t(min(row0 + r * 16 + c, rows - 1)) * cols + 8 * hi;
#pragma unroll
    for (U t = 0; t < T; ++t) a[t] = x + size_t(min(tok0 + t * 16 + c, count - 1)) * pitch + 8 * hi;
    F8 sum[R][T] = {}, low[R][T] = {};
    for (U j = 0; j < cols; j += 16 * BLOCK) {
        F8 lead[R][T] = {};
#pragma unroll
        for (U b = 0; b < BLOCK; ++b) {
            S8 v[R];
            Split u[T];
#pragma unroll
            for (U r = 0; r < R; ++r) v[r] = weights<Type>(data, w[r] + j + 16 * b);
#pragma unroll
            for (U t = 0; t < T; ++t) u[t] = split(a[t] + j + 16 * b);
#pragma unroll
            for (U r = 0; r < R; ++r)
#pragma unroll
                for (U t = 0; t < T; ++t) {
                    lead[r][t] = mma(u[t].part[0], v[r], lead[r][t]);
#pragma unroll
                    for (U k = 1; k < PARTS; ++k) low[r][t] = mma(u[t].part[k], v[r], low[r][t]);
                }
        }
#pragma unroll
        for (U r = 0; r < R; ++r)
#pragma unroll
            for (U t = 0; t < T; ++t) sum[r][t] += lead[r][t];
    }
#pragma unroll
    for (U t = 0; t < T; ++t)
#pragma unroll
        for (U r = 0; r < R; ++r) {
            const F8 y = sum[r][t] + low[r][t];
#pragma unroll
            for (U e = 0; e < 8; ++e) {
                const U row = row0 + r * 16 + c, tok = tok0 + t * 16 + hi * 8 + e;
                if (row < rows && tok < count) out[size_t(tok) * rows + row] = y[e];
            }
        }
}
#define PLANE(name, type, waves) \
    KERNEL void name(const Byte *data, const float *x, float *out, U rows, U cols, U count, U pitch) { \
        plane_tile<type, waves>(data, x, out, rows, cols, count, pitch); \
    }
PLANE(project_wmma_f32, 0, 4)
PLANE(project_wmma_bf16, 2, 4)
PLANE(project_wmma_tall_bf16, 2, 1)

// Exact short forms of project_tile. The Q5_K draft matrix keeps 260 rows,
// so it has no MMQ tile. Decode each weight once for eight tokens.
KERNEL void project_tile_q5_hc(const Byte *__restrict__ data, const float *__restrict__ x,
                               float *__restrict__ out, U count, U pitch) {
    constexpr U T = 8;
    const U row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, first = blockIdx.y * T;
    const float *a[T];
#pragma unroll
    for (U t = 0; t < T; ++t) a[t] = x + size_t(min(first + t, count - 1)) * pitch;
    float s[T] = {};
#pragma unroll 1
    for (U k = 0; k < 32; ++k) {
        Block b{data + size_t(176) * (size_t(32) * row + k)};
#pragma unroll
        for (U g = 0; g < 8; ++g) {
            const U i = 32 * g + lane;
            const float w = weight(5, b, i);
#pragma unroll
            for (U t = 0; t < T; ++t) s[t] = fmaf(a[t][256 * k + i], w, s[t]);
        }
    }
#pragma unroll
    for (U t = 0; t < T; ++t) {
        for (int d = 16; d; d /= 2) s[t] += __shfl_down(s[t], d, 32);
        if (!lane && first + t < count) out[size_t(first + t) * 260 + row] = s[t];
    }
}

template<U N>
__device__ __forceinline__ void short_bf16(const unsigned short *__restrict__ w, const float *__restrict__ x,
                                           float *__restrict__ out, U rows, U cols, U pitch) {
    const U row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    w += size_t(row) * cols;
    float s[N] = {};
#pragma unroll 8
    for (U j = lane; j < cols; j += 32) {
        const float v = __uint_as_float(U(w[j]) << 16);
#pragma unroll
        for (U t = 0; t < N; ++t) s[t] = fmaf(x[t * pitch + j], v, s[t]);
    }
#pragma unroll
    for (U t = 0; t < N; ++t) {
        for (int d = 16; d; d /= 2) s[t] += __shfl_down(s[t], d, 32);
        if (!lane) out[t * rows + row] = s[t];
    }
}
KERNEL void project_short_bf16(const Byte *data, const float *x, float *out, U rows, U cols, U count, U pitch) {
    const auto *w = reinterpret_cast<const unsigned short *>(data);
    const U first = blockIdx.y * 4, n = min(count - first, 4u);
    x += size_t(first) * pitch;
    out += size_t(first) * rows;
    if (n == 4) short_bf16<4>(w, x, out, rows, cols, pitch);
    else if (n == 3) short_bf16<3>(w, x, out, rows, cols, pitch);
    else if (n == 2) short_bf16<2>(w, x, out, rows, cols, pitch);
    else short_bf16<1>(w, x, out, rows, cols, pitch);
}
