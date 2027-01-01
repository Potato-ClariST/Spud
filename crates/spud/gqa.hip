// Adapted from Radiance a0958bd6, libr4d/r4d_attn_decode_h256_gqa6.hip
// and r4d_attn_paged_h256_gqa8_bs4.hip.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
// Spud reads packed KV rows. The caller supplies sparse row counts, stride and error offset.

#include "attention.hpp"

// Radiance CONTIG / FOLDQ / F16 decode specialization. Each wave handles
// one (query row, KV head, split). The eight queries occupy the low half
// of a 16-column WMMA fragment. K and V advance in groups of 16 positions.
namespace radiance {
// Keep hardware fragments (16-wide WMMA, eight values per lane) separate
// from model geometry. Each query head stores Q then its sigmoid gate.
template<U KvHeads>
struct GatedGqa8H256 {
    static constexpr U kv_heads = KvHeads, group = 8, width = 256;
    static constexpr U heads = kv_heads * group;
    static constexpr U query_stride = 2 * width, query_row = heads * query_stride;
    static constexpr U partial_stride = width + 8; // accumulator, reference, mass, padding
    static constexpr int fragments = width / 16;
    static constexpr float scale = log2_e / 16.f;
};

// Contiguous K heads followed by V heads. Q8/Q4 use groups of 32,
// NVFP4 uses a scale and eight code bytes per 16 samples.
template<class G, bool v4, bool nvfp4>
struct KvRow {
    static_assert(!(v4 && nvfp4));
    static constexpr U q8 = G::width / 32 * 34, q4 = G::width / 32 * 18;
    static constexpr U fp4 = G::width / 16 * 9;
    static constexpr U key = nvfp4 ? fp4 : q8;
    static constexpr U value = nvfp4 ? fp4 : v4 ? q4 : q8;
    static constexpr U values_offset = G::kv_heads * key;
    static constexpr U stride = values_offset + G::kv_heads * value;
};

// A signed byte and the stored FP16 scale are both exactly representable
// in half precision. Round the product once to the WMMA input type.
template<bool packed_mul>
__device__ inline H tile_octet(const Byte *group, U lane) {
    if constexpr (!packed_mul) return octet(group, lane);
    Codes codes;
    __builtin_memcpy(&codes, group + 2 + lane, sizeof(codes));
    _Float16 scale;
    __builtin_memcpy(&scale, group, sizeof(scale));
    return __builtin_convertvector(codes, H) * scale;
}

// A half group holds lanes 0..15 in low nibbles and 16..31 in high
// nibbles. Expand directly into the existing FP16 WMMA operand.
__device__ inline H octet_v4(const Byte *group, U lane) {
    using Bytes = unsigned char __attribute__((ext_vector_type(8)));
    Bytes bytes;
    __builtin_memcpy(&bytes, group + 2 + (lane & 15), sizeof(bytes));
    auto nibbles = (bytes >> (lane >= 16 ? 4 : 0)) & 15;
    float scale = __half2float(*reinterpret_cast<const __half *>(group));
    return __builtin_convertvector((__builtin_convertvector(nibbles, F) - 8.f) * scale, H);
}

template<class G, bool packed>
__device__ inline H nvfp4_octet(const Byte *head, U j, U hi) {
    float scale = __builtin_amdgcn_cvt_f32_fp8(head[j],0) * .5f;
    const Byte *src = head + G::width / 16 + j*8 + hi*4;
    if constexpr (packed) {
        U word;
        __builtin_memcpy(&word,src,sizeof(word));
        U even = fp4_bytes(word), odd = fp4_bytes(word >> 4);
        using Four = signed char __attribute__((ext_vector_type(4)));
        Four a = __builtin_bit_cast(Four,even), b = __builtin_bit_cast(Four,odd);
        Codes codes = __builtin_shufflevector(a,b,0,4,1,5,2,6,3,7);
        return __builtin_convertvector(__builtin_convertvector(codes,F) * scale,H);
    } else {
        H out;
#pragma unroll
        for (U e=0; e<8; ++e) {
            U code = (src[e/2] >> (4*(e%2))) & 15, m = code & 7;
            U mag = m < 4 ? m : (2 + (m & 1)) << (m/2 - 1);
            out[e] = (code & 8 ? -float(mag) : float(mag)) * scale;
        }
        return out;
    }
}

template<class G, class Rows, bool packed, bool v4 = false, bool nvfp4 = false>
__device__ __forceinline__ void attention(const float *q, const Byte *cache, const U *positions,
                                           U tokens, U dense, float *partials) {
    using Cache = KvRow<G, v4, nvfp4>;
    const U row = blockIdx.y, split = blockIdx.x / G::kv_heads;
    const U kv = blockIdx.x % G::kv_heads, splits = gridDim.x / G::kv_heads;
    const U c = threadIdx.x % 16, hi = threadIdx.x / 16, head = kv * G::group + c % G::group;
    tokens += row;
    const bool sparse = row >= dense;
    const U count = sparse ? Rows::count(tokens) : tokens;
    if (sparse) positions += (row - dense) * Rows::stride;
    q += row * G::query_row + head * G::query_stride;
    H qf[G::fragments];
    F acc[G::fragments] = {};
#pragma unroll
    for (int j = 0; j < G::fragments; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e)
            qf[j][e] = q[j * 16 + 8 * hi + e] * G::scale;
    }
    __shared__ _Float16 sv[16][G::width + 4];
    float ref = LOWEST, mass = 0;
    for (U base = 16 * split; base < count; base += 16 * splits) {
        const U p = base + c;
        U id = p < count ? (sparse ? positions[p] : p) : 0;
        const Byte *row_kv = cache + size_t(id) * Cache::stride;
        const Byte *k = row_kv + kv * Cache::key;
        const Byte *v = row_kv + Cache::values_offset + kv * Cache::value;
        F score = {};
#pragma unroll
        for (int j = 0; j < G::fragments; ++j) {
            H key;
            if constexpr (nvfp4) {
                key = nvfp4_octet<G, packed>(k,j,hi);
                H value = p < count ? nvfp4_octet<G, packed>(v,j,hi) : H{};
                __builtin_memcpy(&sv[c][j*16 + 8*hi], &value, sizeof(value));
            } else if constexpr (packed) {
                U d = j * 16 + 8 * hi;
                key = octet(k + 34 * (d / 32), d % 32);
                H value = {};
                if (p < count) {
                    if constexpr (v4) value = octet_v4(v + 18 * (d / 32), d % 32);
                    else value = octet(v + 34 * (d / 32), d % 32);
                }
                __builtin_memcpy(&sv[c][d], &value, sizeof(value));
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    U d = j * 16 + 8 * hi + e;
                    key[e] = sample_q8(k + 34 * (d / 32), d % 32);
                    if constexpr (v4) {
                        const Byte *group = v + 18 * (d / 32);
                        int code = (group[2 + d % 16] >> ((d / 16 % 2)*4)) & 15;
                        float scale = __half2float(*reinterpret_cast<const __half *>(group));
                        sv[c][d] = p < count ? (code - 8)*scale : 0.f;
                    } else {
                        sv[c][d] = p < count ? sample_q8(v + 34 * (d / 32), d % 32) : 0.f;
                    }
                }
            }
            score = wmma(key, qf[j], score);
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (base + hi * 8 + e >= count) score[e] = -INFINITY;
        const H prob = probabilities<true>(score, ref, mass, acc);
#pragma unroll
        for (int j = 0; j < G::fragments; ++j) {
            H v;
#pragma unroll
            for (int e = 0; e < 8; ++e)
                v[e] = sv[8 * hi + e][j * 16 + c];
            acc[j] = wmma(v, prob, acc[j]);
        }
        __syncthreads();
    }
    mass = complete_mass(mass);
    if (c >= G::group) return;
    float *dst = partials + ((row * G::heads + head) * splits + split) * G::partial_stride;
#pragma unroll
    for (int j = 0; j < G::fragments; ++j)
        *reinterpret_cast<F *>(dst + j * 16 + hi * 8) = acc[j];
    if (!hi) {
        dst[G::width] = ref;
        dst[G::width + 1] = sparse && positions[Rows::error] ? NAN : mass;
    }
}

// Q8 prompt rows without the LDS transpose. The packed path writes each
// lane's V octet to LDS and reads it back transposed. Its value pass, led
// by that transpose, is about 60% of a 4K-row call. One extra WMMA against
// a 16x16 identity instead returns
// the same FP16 values in the transposed operand layout, with no LDS or
// barriers. Products with 0 and 1 are exact, so results match gqa8_packed.
template<class G, class Rows, bool packed_mul = false>
__device__ __forceinline__ void attention_tile(const float *q, const Byte *cache, const U *positions,
                                               U tokens, U dense, float *partials) {
    using Cache = KvRow<G, false, false>;
    const U row = blockIdx.y, split = blockIdx.x / G::kv_heads;
    const U kv = blockIdx.x % G::kv_heads, splits = gridDim.x / G::kv_heads;
    const U c = threadIdx.x % 16, hi = threadIdx.x / 16, head = kv * G::group + c % G::group;
    tokens += row;
    const bool sparse = row >= dense;
    const U count = sparse ? Rows::count(tokens) : tokens;
    if (sparse) positions += (row - dense) * Rows::stride;
    q += row * G::query_row + head * G::query_stride;
    H qf[G::fragments];
    F acc[G::fragments] = {};
#pragma unroll
    for (int j = 0; j < G::fragments; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e)
            qf[j][e] = q[j * 16 + 8 * hi + e] * G::scale;
    }
    // B[k][n] = k == n. Lane (c, hi) holds column c and rows 8*hi..8*hi+7.
    H ident;
#pragma unroll
    for (int e = 0; e < 8; ++e)
        ident[e] = 8 * hi + e == c ? _Float16(1.f) : _Float16(0.f);
    float ref = LOWEST, mass = 0;
    for (U base = 16 * split; base < count; base += 16 * splits) {
        const U p = base + c;
        U id = p < count ? (sparse ? positions[p] : p) : 0;
        const Byte *row_kv = cache + size_t(id) * Cache::stride;
        const Byte *k = row_kv + kv * Cache::key;
        const Byte *v = row_kv + Cache::values_offset + kv * Cache::value;
        F score = {};
#pragma unroll
        for (int j = 0; j < G::fragments; ++j) {
            const U d = j * 16 + 8 * hi;
            score = wmma(tile_octet<packed_mul>(k + 34 * (d / 32), d % 32), qf[j], score);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (base + hi * 8 + e >= count) score[e] = -INFINITY;
        const H prob = probabilities<true>(score, ref, mass, acc);
#pragma unroll
        for (int j = 0; j < G::fragments; ++j) {
            const U d = j * 16 + 8 * hi;
            H value = {};
            if (p < count) value = tile_octet<packed_mul>(v + 34 * (d / 32), d % 32);
            // Rows are positions, columns dims. A * I gives D[pos][dim] in the
            // operand layout: lane (c, hi) gets dim 16*j+c, positions 8*hi+e.
            F t = wmma(value, ident, F{});
            acc[j] = wmma(__builtin_convertvector(t, H), prob, acc[j]);
        }
    }
    mass = complete_mass(mass);
    if (c >= G::group) return;
    float *dst = partials + ((row * G::heads + head) * splits + split) * G::partial_stride;
#pragma unroll
    for (int j = 0; j < G::fragments; ++j)
        *reinterpret_cast<F *>(dst + j * 16 + hi * 8) = acc[j];
    if (!hi) {
        dst[G::width] = ref;
        dst[G::width + 1] = sparse && positions[Rows::error] ? NAN : mass;
    }
}

// Insert each biased byte into the low byte of the FP16 value 1024.
// Subtracting 1024 + 128 recovers every signed byte exactly. Only the
// product with the stored scale rounds.
template<bool Contiguous>
__device__ __forceinline__ void kv16(const Byte *group, U hi, H (&out)[2]) {
    using I4 = int __attribute__((ext_vector_type(4), aligned(2)));
    using H2 = _Float16 __attribute__((ext_vector_type(2)));
    I4 codes;
    if constexpr (Contiguous) {
        codes = *reinterpret_cast<const I4 *>(group + 2 + 16 * hi);
    } else {
        // Keep the original two octets per lane for serial and verifier
        // rows. The WMMA fragments advance in the same order as attention.
        using I2 = int __attribute__((ext_vector_type(2), aligned(2)));
        const I2 lo = *reinterpret_cast<const I2 *>(group + 2 + 8 * hi);
        const I2 top = *reinterpret_cast<const I2 *>(group + 18 + 8 * hi);
        codes = I4{lo.x, lo.y, top.x, top.y};
    }
    const _Float16 s = *reinterpret_cast<const _Float16 *>(group);
#pragma unroll
    for (U i = 0; i < 2; ++i) {
        H2 v[4];
#pragma unroll
        for (U w = 0; w < 2; ++w) {
            const U u = U(codes[2 * i + w]) ^ 0x80808080u;
            v[2 * w] = __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64u, u, 0x04010400u));
            v[2 * w + 1] = __builtin_bit_cast(H2, __builtin_amdgcn_perm(0x64u, u, 0x04030402u));
        }
#pragma unroll
        for (U w = 0; w < 4; ++w) v[w] = (v[w] - H2{1152, 1152}) * H2{s, s};
        out[i] = __builtin_bit_cast(H, v);
    }
}

// Long prompts have one split and use contiguous 16-value reads. Decode
// preserves the split count, octet order and masking of the packed kernel.
template<class G, class Rows, bool Prompt>
__device__ __forceinline__ void attention_fast(const float *q, const Byte *cache, const U *positions,
                                               U tokens, U dense, float *partials) {
    using Cache = KvRow<G, false, false>;
    constexpr int groups = G::width / 32;
    const U row = blockIdx.y, split = Prompt ? 0 : blockIdx.x / G::kv_heads;
    const U kv = blockIdx.x % G::kv_heads, splits = Prompt ? 1 : gridDim.x / G::kv_heads;
    const U c = threadIdx.x % 16, hi = threadIdx.x / 16, head = kv * G::group + c % G::group;
    const U half_offset = hi * (Prompt ? 16 : 8);
    constexpr U step = Prompt ? 8 : 16;
    tokens += row;
    const bool sparse = row >= dense;
    const U count = sparse ? Rows::count(tokens) : tokens;
    if (sparse) positions += (row - dense) * Rows::stride;
    q += row * G::query_row + head * G::query_stride;
    H qf[groups][2];
    F acc[2 * groups] = {};
#pragma unroll
    for (int g = 0; g < groups; ++g)
#pragma unroll
        for (int i = 0; i < 2; ++i)
            qf[g][i] = __builtin_convertvector(*reinterpret_cast<const F *>(q + 32 * g + half_offset + step * i) * G::scale, H);
    H ident;
#pragma unroll
    for (int e = 0; e < 8; ++e) ident[e] = 8 * hi + e == c ? _Float16(1.f) : _Float16(0.f);
    float ref = LOWEST, mass = 0;
    // Overlap the next sparse position load with this tile's WMMA work.
    U next = Prompt && c < count ? (sparse ? positions[c] : c) : 0;
    for (U base = 16 * split; base < count; base += 16 * splits) {
        const U p = base + c;
        const U id = Prompt ? next : (p < count ? (sparse ? positions[p] : p) : 0);
        if constexpr (Prompt) next = p + 16 < count ? (sparse ? positions[p + 16] : p + 16) : 0;
        const Byte *row_kv = cache + size_t(id) * Cache::stride;
        const Byte *k = row_kv + kv * Cache::key;
        const Byte *v = row_kv + Cache::values_offset + kv * Cache::value;
        F score = {};
#pragma unroll
        for (int g = 0; g < groups; ++g) {
            H key[2];
            kv16<Prompt>(k + 34 * g, hi, key);
#pragma unroll
            for (int i = 0; i < 2; ++i) score = wmma(key[i], qf[g][i], score);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (base + hi * 8 + e >= count) score[e] = -INFINITY;
        const H prob = probabilities<true>(score, ref, mass, acc);
#pragma unroll
        for (int g = 0; g < groups; ++g) {
            H value[2] = {};
            // Rows past the end have no probability. Their values stay finite.
            if (p < count) kv16<Prompt>(v + 34 * g, hi, value);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                // Exact products with 0 and 1, so FP16 results lose nothing.
                const H t = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(value[i], ident, H{});
                acc[2 * g + i] = wmma(t, prob, acc[2 * g + i]);
            }
        }
    }
    mass = complete_mass(mass);
    if (c >= G::group) return;
    float *dst = partials + ((row * G::heads + head) * splits + split) * G::partial_stride;
#pragma unroll
    for (int g = 0; g < groups; ++g)
#pragma unroll
        for (int i = 0; i < 2; ++i) *reinterpret_cast<F *>(dst + 32 * g + half_offset + step * i) = acc[2 * g + i];
    if (!hi) {
        dst[G::width] = ref;
        dst[G::width + 1] = sparse && positions[Rows::error] ? NAN : mass;
    }
}
} // namespace radiance
