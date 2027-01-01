// Optional, separate L0 probe. Include after qsa.hip and gqa.hpp.
// No runtime dispatch uses this header. Verify the hardware lane mapping
// against gqa8_tile_fast before interpreting any timings.
#pragma once
namespace radiance::gqax::tr8 {
using Pair = int __attribute__((ext_vector_type(2),aligned(2)));
using GlobalPair = Pair __attribute__((address_space(1)));
using ScalePair = _Float16 __attribute__((ext_vector_type(2)));

// The Q8 blocks are two-byte aligned. No C++ vector dereference is used.
__device__ __forceinline__ Pair direct(const Byte* p) {
    return __builtin_amdgcn_global_load_tr_b64_v2i32((GlobalPair*)p);
}

// Reconstruct exactly the signed byte and rounded FP16 product from kv16.
// The scales now belong to successive positions, not to one cache row.
__device__ __forceinline__ H expand(Pair codes, const ScalePair (&steps)[4]) {
    ScalePair x[4];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const U u = U(codes[w]) ^ 0x80808080u;
        x[2*w]   = __builtin_bit_cast(ScalePair,__builtin_amdgcn_perm(0x64u,u,0x04010400u));
        x[2*w+1] = __builtin_bit_cast(ScalePair,__builtin_amdgcn_perm(0x64u,u,0x04030402u));
    }
#pragma unroll
    for (int e = 0; e < 4; ++e)
        x[e] = (x[e]-ScalePair{1152,1152})*steps[e];
    return __builtin_bit_cast(H,x);
}

__device__ __forceinline__ void run(
    const float* q, const Byte* cache, const U* positions, U tokens, U dense, float* partials) {
    const U row = blockIdx.y, kv = blockIdx.x;
    const U lane = threadIdx.x, c = lane%16, hi = lane/16;
    const U head = kv*G::group + c%8;
    const bool sparse = row >= dense;
    const U count = sparse ? Rows::count(tokens+row) : tokens+row;
    if (sparse) positions += size_t(row-dense)*Rows::stride;
    q += size_t(row)*G::query_row + head*G::query_stride;
    H query[4][2];
    __shared__ H bank[8][32];
#pragma unroll
    for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const H x = __builtin_convertvector(
                *reinterpret_cast<const F*>(q+32*g+16*hi+8*i)*G::scale,H);
            if (g < 4) query[g][i] = x;
            else bank[2*(g-4)+i][lane] = x;
        }
    H ident;
#pragma unroll
    for (U e = 0; e < 8; ++e) ident[e] = 8*hi+e == c ? _Float16(1.f) : _Float16(0.f);
    F acc[G::fragments] = {};
    float ref = LOWEST, mass = 0;
    U next = c < count ? (sparse ? positions[c] : c) : 0;
#pragma unroll 1
    for (U base = 0; base < count; base += 16) {
        const U p = base+c, id = next;
        next = p+16 < count ? (sparse ? positions[p+16] : p+16) : 0;
        const Byte* k = cache + size_t(id)*Cache::stride + kv*Cache::key;
        // Swap lane bits 3 and 4 by selecting the corresponding cache row.
        // The load-transpose then exchanges the low three lane/element bits.
        const U vid = __shfl(id,int(8*hi+(c%8)),32);
        const Byte* v = cache + size_t(vid)*Cache::stride + Cache::values_offset + kv*Cache::value;
        U raw[Groups], danger = 0;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            raw[g] = U(*reinterpret_cast<const unsigned short*>(v+34*g));
            danger |= ((raw[g]&0x7fffu) >= 0x6000u);
        }
        // Overflows, NaNs, infinities and tail rows retain the original
        // zero masking and the identity WMMA's 0*x propagation.
        const bool safe = !__any(danger != 0) && base+16 <= count;
        F score = {};
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            H key[2];
            kv16<true>(k+34*g,hi,key);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const H x = g < 4 ? query[g][i] : bank[2*(g-4)+i][lane];
                score = wmma(key[i],x,score);
            }
        }
#pragma unroll
        for (U e = 0; e < 8; ++e)
            if (base+8*hi+e >= count) score[e] = -INFINITY;
        const H prob = probabilities<true>(score,ref,mass,acc);
        if (safe) {
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const Byte* data = v+34*g+2+16*(c/8);
                const Pair a = direct(data), b = direct(data+8);
                const U pair = raw[g] | (wave_partner<1>(raw[g])<<16);
                ScalePair steps[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    steps[e] = __builtin_bit_cast(ScalePair,__shfl(pair,2*e,16));
                acc[2*g] = wmma(expand(a,steps),prob,acc[2*g]);
                acc[2*g+1] = wmma(expand(b,steps),prob,acc[2*g+1]);
            }
        } else {
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                H value[2] = {};
                if (p < count) kv16<true>(k+Cache::values_offset+34*g,hi,value);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    acc[2*g+i] = wmma(transpose(value[i],ident),prob,acc[2*g+i]);
            }
        }
    }
    mass += __shfl_xor(mass,16,32);
    if (c >= G::group) return;
    float* dst = partials + (size_t(row)*G::heads+head)*G::partial_stride;
#pragma unroll
    for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<F*>(dst+32*g+16*hi+8*i) = acc[2*g+i];
    if (!hi) {
        dst[G::width] = ref;
        dst[G::width+1] = sparse && positions[Rows::error] ? NAN : mass;
    }
}
}

KERNEL void __launch_bounds__(32) gqax_tr8(const float* q, const Byte* cache,
    const U* positions, U tokens, U dense, float* partials) {
    radiance::gqax::tr8::run(q,cache,positions,tokens,dense,partials);
}

// Optional layout check: a 256-byte 0..255 ramp, one wave, output 32x8.
KERNEL void __launch_bounds__(32) probe_gqatr(const Byte* input, Byte* out) {
    const U lane = threadIdx.x;
    const auto word = radiance::gqax::tr8::direct(input+8*lane);
    __builtin_memcpy(out+8*lane,&word,8);
}
