// Isolated Qwen4 Q8 prompt trials. Include after qsa.hip.
// Adapted from Spud gqa.hip and attention.hpp, derived from Radiance
// a0958bd6, Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
#pragma once

namespace radiance::gqax {
using G = Qwen4Gqa;
using Rows = QsaRows;
using Cache = KvRow<G,false,false>;
constexpr int Groups = G::width/32;
static_assert(G::group == 8 && G::width == 256 && G::kv_heads == 2);
static_assert(qwen4::selected == 2048 && qwen4::page_size == 4 && Rows::error == 2051);

// The two adjacent CTAs make the same decision without writing a flag.
// Check every common position, including the causal tail. A flag or padding
// word is not a position. The error is propagated independently at store time.
__device__ __forceinline__ bool same_prefix(const U* a, const U* b, U count, U lane) {
    using Four = U __attribute__((ext_vector_type(4)));
#pragma unroll 1
    for (U i = 4*lane; i < qwen4::selected; i += 128) {
        Four x,y;
        __builtin_memcpy(&x,a+i,sizeof(x));
        __builtin_memcpy(&y,b+i,sizeof(y));
        const auto d = x ^ y;
        if (__any((d[0]|d[1]|d[2]|d[3]) != 0)) return false;
    }
    const U p = qwen4::selected + lane;
    return !__any(p < count && a[p] != b[p]);
}

// Original probabilities<true> votes across one query's eight heads, each
// duplicated in columns 8..15. With two queries, restrict the vote to the
// matching eight columns in each half-wave. The two lanes of a given head
// still exchange peak and mass across bit 4, in the original order.
__device__ __forceinline__ H softmax(F score, bool second, bool live,
                                    float& ref, float& mass, F (&acc)[G::fragments]) {
    float peak = -INFINITY;
#pragma unroll
    for (U e = 0; e < 8; ++e) peak = fmaxf(peak,score[e]);
    const U votes = U(__ballot(peak > ref + 14.f));
    const float peer = __shfl_xor(peak,16,32);
    if (votes & (second ? 0xff00ff00u : 0x00ff00ffu)) {
        const float next = fmaxf(ref,fmaxf(peak,peer));
        const float alpha = exp2f(ref-next);
#pragma unroll
        for (int j = 0; j < G::fragments; ++j) acc[j] *= alpha;
        mass *= alpha;
        ref = next;
    }
    H prob = {};
    if (live) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = exp2f(score[e]-ref);
            prob[e] = v;
            mass += v;
        }
    }
    return prob;
}

__device__ __forceinline__ H transpose(H v, H ident) {
    return __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(v,ident,H{});
}

enum Style { Native, Preload, Swizzle, Lean, FullQ, FullV, Chain, ChainQ };
template<Style Mode> constexpr bool carry_keys = Mode == Chain || Mode == ChainQ;
template<Style Mode> constexpr int resident =
    Mode == Native ? Groups : (Mode == FullQ || Mode == FullV || Mode == ChainQ) ? 0 : Groups/2;
template<Style Mode> constexpr int ahead = Mode == FullV ? Groups :
    (Mode == Preload || Mode == FullQ || carry_keys<Mode>) ? Groups/2 : 0;

// A 16-byte code fragment and its scale. Place the scale first so the
// production contiguous kv16 decoder can consume this lane-local fragment.
struct Fragment {
    _Float16 scale;
    unsigned short raw[8];
};
static_assert(sizeof(Fragment) == 18);
__device__ __forceinline__ Fragment pending(const Byte* p, U hi) {
    Fragment f;
    __builtin_memcpy(&f.scale,p,2);
    __builtin_memcpy(&f.raw,p+2+16*hi,16);
    return f;
}

// V is fetched with lane bits 3 and 4 already exchanged. Each 8-lane
// subgroup now holds a separate 8x8. Swap the remaining three lane bits
// with the corresponding element bits, preserving the FP16 payload.
__device__ __forceinline__ H transpose8(H v, U c) {
    using Words = U __attribute__((ext_vector_type(4)));
    Words x = __builtin_bit_cast(Words,v);
    const U sel = c&1 ? 0x03020706u : 0x05040100u;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        x[j] = __builtin_amdgcn_perm(wave_partner<1>(x[j]),x[j],sel);
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
        const U a = x[j], b = x[j+1];
        const U lo = wave_partner<2>(a), up = wave_partner<2>(b);
        x[j] = c&2 ? up : a;
        x[j+1] = c&2 ? b : lo;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const U a = x[j], b = x[j+2];
        x[j]   = __builtin_amdgcn_update_dpp(a,b,0x164,15,10,true);
        x[j+2] = __builtin_amdgcn_update_dpp(b,a,0x164,15, 5,true);
    }
    return __builtin_bit_cast(H,x);
}

template<bool Tail, Style Mode>
__device__ __forceinline__ void tile(
    const Byte* k, const Byte* other, U hi, U c, U base, U n0, U n1,
    const H (&query)[Groups][2], const H (*saved)[32], H ident, float& ref, float& mass, F (&acc)[G::fragments],
    float* dst, Fragment (&carry)[2]) {
    const bool second = c >= G::group;
    const U count = second ? n1 : n0;
    const bool live = !Tail || base < count;
    const Byte* v = k + Cache::values_offset;
    constexpr int loaded = ahead<Mode>;
    constexpr int keep = resident<Mode>;
    Fragment ready[loaded ? loaded : 1];
    if constexpr (!Tail && loaded) {
#pragma unroll
        for (int g = 0; g < loaded; ++g) ready[g] = pending(v+34*g,hi);
        __builtin_amdgcn_sched_barrier(0);
    }
    F score = {};
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        H key[2];
        if (!Tail && carry_keys<Mode> && g < 2)
            kv16<true>(reinterpret_cast<const Byte*>(&carry[g]),0,key);
        else kv16<true>(k+34*g,hi,key);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const H q = g >= keep ? saved[2*(g-keep)+i][threadIdx.x] : query[g][i];
            score = wmma(key[i],q,score);
        }
    }
    if constexpr (!Tail && carry_keys<Mode>) {
        // The id for the following tile has already been bounded against
        // its own visible count. Start that K read before reducing this tile.
#pragma unroll
        for (int g = 0; g < 2; ++g) carry[g] = pending(other+34*g,hi);
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (Tail) {
#pragma unroll
        for (U e = 0; e < 8; ++e)
            if (base+8*hi+e >= count) score[e] = -INFINITY;
    }
    const H prob = softmax(score,second,live,ref,mass,acc);
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        if constexpr (Tail) __builtin_amdgcn_sched_barrier(0);
        H value[2] = {};
        bool exchange = false;
        if constexpr (!Tail && loaded) {
            const Fragment f = ready[g & (loaded-1)];
            if (g+loaded < Groups) ready[g & (loaded-1)] = pending(v+34*(g+loaded),hi);
            kv16<true>(reinterpret_cast<const Byte*>(&f),0,value);
        } else if constexpr (!Tail && Mode == Swizzle) {
            // Identity WMMA can propagate a nonfinite value through 0*x.
            // If any signed byte could overflow, keep that original path.
            const Byte* p = other + Cache::values_offset + 34*g;
            const float d = float(*reinterpret_cast<const _Float16*>(p));
            exchange = !__any(!(fabsf(d) <= 65504.f/128.f));
            if (exchange) kv16<true>(p,c/8,value);
            else kv16<true>(v+34*g,hi,value);
        } else if (!Tail || base+c < max(n0,n1)) {
            kv16<true>(v+34*g,hi,value);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = 2*g+i;
            if constexpr (!Tail) {
                H t;
                if (exchange) t = transpose8(value[i],c);
                else t = transpose(value[i],ident);
                acc[j] = wmma(t,prob,acc[j]);
            } else {
                // A masked probability alone cannot isolate NaN/Inf in a
                // future V. Build each query's own zero-padded operand. Both
                // WMMAs run converged. Only then select the appropriate row.
                const H a = base+c < n0 ? value[i] : H{};
                const H b = base+c < n1 ? value[i] : H{};
                const F ya = wmma(transpose(a,ident),prob,acc[j]);
                const F yb = wmma(transpose(b,ident),prob,acc[j]);
                // This is the last tile. Retire the output immediately to
                // avoid holding two candidate accumulator banks in VGPRs.
                const F out = live ? (second ? yb : ya) : acc[j];
                if (dst) *reinterpret_cast<F*>(dst+32*g+16*hi+8*i) = out;
            }
        }
    }
}

template<bool SparsePairs, Style Mode>
__device__ __forceinline__ void run(
    const float* q, const Byte* cache, const U* positions, U tokens, U dense, float* partials) {
    const U lane = threadIdx.x, c = lane%16, hi = lane/16;
    U first = blockIdx.y & ~1u;
    bool sparse = first >= dense;
    U n0 = sparse ? Rows::count(tokens+first) : tokens+first;
    U n1 = sparse ? Rows::count(tokens+first+1) : tokens+first+1;
    const U* pos = positions;
    bool pair = first+1 < gridDim.y && first+1 < dense;
    if constexpr (SparsePairs) {
        if (sparse && first+1 < gridDim.y) {
            pos += size_t(first-dense)*Rows::stride;
            pair = same_prefix(pos,pos+Rows::stride,min(n0,n1),lane);
        }
    }
    if (!pair) {
        if constexpr (Mode == Native) {
            attention_fast<G,Rows,true>(q,cache,positions,tokens,dense,partials);
            return;
        } else {
            // Reuse the same code on a single row with duplicated heads.
            // Keep both operands live but suppress the duplicate stores.
            first = blockIdx.y;
            sparse = first >= dense;
            n0 = n1 = sparse ? Rows::count(tokens+first) : tokens+first;
            if (sparse) pos = positions + size_t(first-dense)*Rows::stride;
        }
    }
    if (blockIdx.y != first) return;
    const bool second = pair && c >= G::group;
    const U row = first + U(second), kv = blockIdx.x;
    const U head = kv*G::group + c%G::group;
    q += size_t(row)*G::query_row + head*G::query_stride;
    H query[Groups][2];
    constexpr int keep = resident<Mode>;
    H (*saved)[32] = nullptr;
    if constexpr (Mode != Native) {
        // Each lane owns its slots throughout. No cross-lane LDS accesses.
        __shared__ H stash[2*(Groups-keep)][32];
        saved = stash;
    }
    F acc[G::fragments] = {};
#pragma unroll
    for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const H v = __builtin_convertvector(
                *reinterpret_cast<const F*>(q+32*g+16*hi+8*i)*G::scale,H);
            if (g >= keep) saved[2*(g-keep)+i][lane] = v;
            else query[g][i] = v;
        }
    H ident;
#pragma unroll
    for (U e = 0; e < 8; ++e) ident[e] = 8*hi+e == c ? _Float16(1.f) : _Float16(0.f);

    // The longer list supplies only the common full tiles and at most one
    // distinct final tile. QSA wraps its 0..3 tail at the page boundary.
    const U* ids = sparse && n1 > n0 ? pos+Rows::stride : pos;
    const U full = (min(n0,n1)-U(!pair)) & ~15u, limit = max(n0,n1);
    const Byte* keys = cache + kv*Cache::key;
    float ref = LOWEST, mass = 0;
    U next = c < limit ? (sparse ? ids[c] : c) : 0;
    Fragment carry[2];
    if constexpr (carry_keys<Mode>) {
#pragma unroll
        for (int g = 0; g < 2; ++g)
            carry[g] = pending(keys + size_t(next)*Cache::stride + 34*g,hi);
    }
#pragma unroll 1
    for (U base = 0; base < full; base += 16) {
        const U id = next, p = base + 16 + c;
        next = p < limit ? (sparse ? ids[p] : p) : 0;
        const Byte* other = nullptr;
        if constexpr (Mode == Swizzle) {
            const U v_id = __shfl(id,int(8*hi+c%8),32);
            other = keys + size_t(v_id)*Cache::stride;
        }
        if constexpr (carry_keys<Mode>) other = keys + size_t(next)*Cache::stride;
        tile<false,Mode>(keys + size_t(id)*Cache::stride,other,hi,c,base,n0,n1,query,saved,ident,ref,mass,acc,nullptr,carry);
    }
    // Paired counts differ by one (or three at a QSA page wrap). Reserve
    // the last 1..16 positions separately for an unpaired row as well.
    float* dst = pair || c < G::group ? partials + (size_t(row)*G::heads+head)*G::partial_stride : nullptr;
    tile<true,Mode>(keys + size_t(next)*Cache::stride,nullptr,hi,c,full,n0,n1,query,saved,ident,ref,mass,acc,dst,carry);
    mass += __shfl_xor(mass,16,32);
    if (!hi && dst) {
        dst[G::width] = ref;
        dst[G::width+1] = sparse && pos[U(second)*Rows::stride+Rows::error] ? NAN : mass;
    }
}
}

// Same single-split grid as gqa8_tile_fast: (2, rows), 32 threads.
#define GQAX(label,sparse,style) \
KERNEL void __launch_bounds__(32) gqax_##label(const float* q, const Byte* cache, \
    const U* positions, U tokens, U dense, float* partials) { \
    radiance::gqax::run<sparse,radiance::gqax::style>(q,cache,positions,tokens,dense,partials); \
}
GQAX(pair,false,Native)
GQAX(pages,true,Native)
GQAX(prefetch,true,Preload)
GQAX(swizzle,true,Swizzle)
GQAX(lean,true,Lean)
GQAX(full_q,true,FullQ)
GQAX(full_v,true,FullV)
GQAX(chain,true,Chain)
GQAX(chain_q,true,ChainQ)
// Unrelated sparse query rows use separate streams without a prefix scan.
GQAX(dense_chain,false,Chain)
GQAX(dense_chain_q,false,ChainQ)
GQAX(dense_prefetch,false,Preload)
#undef GQAX

namespace radiance::gqax {
// Single-row dispatches. The WMMA columns c and c+8 have identical Q,
// score, reference and probability. Let the low columns retain the even
// V groups and the high columns retain the odd groups. Both WMMAs use
// the previous sum directly, preserving their FP32 accumulation order.
template<bool Stash, bool Ahead>
__device__ __forceinline__ void folded(
    const float* q, const Byte* cache, const U* positions, U tokens, U dense, float* partials) {
    const U row = blockIdx.y, kv = blockIdx.x;
    const U lane = threadIdx.x, c = lane%16, hi = lane/16, odd = c/8;
    const U head = kv*G::group + c%8;
    const bool sparse = row >= dense;
    const U count = sparse ? Rows::count(tokens+row) : tokens+row;
    if (sparse) positions += size_t(row-dense)*Rows::stride;
    q += size_t(row)*G::query_row + head*G::query_stride;
    H query[Groups][2];
    const U slot = 8*hi + c%8;
    H (*shared)[16] = nullptr;
    if constexpr (Stash) {
        __shared__ H qbank[2*Groups][16];
        shared = qbank;
    }
    if (!Stash || !odd) {
#pragma unroll
        for (int g = 0; g < Groups; ++g)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const H x = __builtin_convertvector(
                    *reinterpret_cast<const F*>(q+32*g+16*hi+8*i)*G::scale,H);
                if constexpr (Stash) shared[2*g+i][slot] = x;
                else query[g][i] = x;
            }
    }
    if constexpr (Stash) __syncthreads();
    H ident;
#pragma unroll
    for (U e = 0; e < 8; ++e) ident[e] = 8*hi+e == c ? _Float16(1.f) : _Float16(0.f);
    F acc[Groups] = {};
    float ref = LOWEST, mass = 0;
    U next = c < count ? (sparse ? positions[c] : c) : 0;
#pragma unroll 1
    for (U base = 0; base < count; base += 16) {
        const U p = base+c, id = next;
        next = p+16 < count ? (sparse ? positions[p+16] : p+16) : 0;
        const Byte* k = cache + size_t(id)*Cache::stride + kv*Cache::key;
        const Byte* v = k + Cache::values_offset;
        Fragment values[Groups];
        if constexpr (Ahead) {
#pragma unroll
            for (int g = 0; g < Groups; ++g)
                values[g] = pending(v+34*g,hi);
            __builtin_amdgcn_sched_barrier(0);
        }
        F score = {};
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            H key[2];
            kv16<true>(k+34*g,hi,key);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const H x = Stash ? shared[2*g+i][slot] : query[g][i];
                score = wmma(key[i],x,score);
            }
        }
#pragma unroll
        for (U e = 0; e < 8; ++e)
            if (base+8*hi+e >= count) score[e] = -INFINITY;
        const H prob = probabilities<true>(score,ref,mass,acc);
#pragma unroll
        for (int g = 0; g < Groups; g += 2) {
            H a[2] = {}, b[2] = {};
            if (p < count) {
                if constexpr (Ahead) {
                    kv16<true>(reinterpret_cast<const Byte*>(&values[g]),0,a);
                    kv16<true>(reinterpret_cast<const Byte*>(&values[g+1]),0,b);
                } else {
                    kv16<true>(v+34*g,hi,a);
                    kv16<true>(v+34*(g+1),hi,b);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const F prior = acc[g+i];
                const F lo = wmma(transpose(a[i],ident),prob,prior);
                const F high = wmma(transpose(b[i],ident),prob,prior);
                acc[g+i] = odd ? high : lo;
            }
        }
    }
    mass += __shfl_xor(mass,16,32);
    float* dst = partials + (size_t(row)*G::heads+head)*G::partial_stride;
#pragma unroll
    for (int g = 0; g < Groups; g += 2)
#pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<F*>(dst+32*(g+odd)+16*hi+8*i) = acc[g+i];
    if (!hi && !odd) {
        dst[G::width] = ref;
        dst[G::width+1] = sparse && positions[Rows::error] ? NAN : mass;
    }
}
}

#define GQAX_FOLD(label,stash,ahead) \
KERNEL void __launch_bounds__(32) gqax_##label(const float* q, const Byte* cache, \
    const U* positions, U tokens, U dense, float* partials) { \
    radiance::gqax::folded<stash,ahead>(q,cache,positions,tokens,dense,partials); \
}
GQAX_FOLD(fold,false,false)
GQAX_FOLD(fold_q,true,false)
GQAX_FOLD(fold_prefetch,true,true)
#undef GQAX_FOLD

namespace radiance::gqax {
// Sparse-first single-row kernels. Keep a single copy of each Q head in
// 4 KiB of LDS. The two identical column groups use the original wave-wide
// softmax vote. A ring of three position IDs covers current/next/lookahead.
template<bool Tail, int K, int Columns>
__device__ __forceinline__ void single_tile(
    const Byte* key, const Byte* following, U base, U count, U slot,
    const H (&query)[2*Groups][Columns], H ident, Fragment (&carry)[K],
    float& ref, float& mass, F (&acc)[G::fragments]) {
    const U hi = threadIdx.x/16, c = threadIdx.x%16;
    const Byte* v = key + Cache::values_offset;
    Fragment ready[4];
    if constexpr (!Tail) {
#pragma unroll
        for (int g = 0; g < 4; ++g) ready[g] = pending(v+34*g,hi);
        __builtin_amdgcn_sched_barrier(0);
    }
    F score = {};
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        H k[2];
        // Let the last partial tile load its own keys. Carrying a fragment
        // through this join otherwise materialises its address in scratch.
        if (!Tail && g < K) kv16<true>(reinterpret_cast<const Byte*>(&carry[g]),0,k);
        else kv16<true>(key+34*g,hi,k);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            score = wmma(k[i],query[2*g+i][slot],score);
    }
    if constexpr (!Tail) {
        // Take the next cache rows only after the carried keys are consumed.
#pragma unroll
        for (int g = 0; g < K; ++g) carry[g] = pending(following+34*g,hi);
        __builtin_amdgcn_sched_barrier(0);
    } else {
#pragma unroll
        for (U e = 0; e < 8; ++e)
            if (base+8*hi+e >= count) score[e] = -INFINITY;
    }
    const H prob = probabilities<true>(score,ref,mass,acc);
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        H value[2] = {};
        if constexpr (Tail) {
            if (base+c < count) kv16<true>(v+34*g,hi,value);
        } else {
            const Fragment f = ready[g&3];
            if (g < 4) ready[g&3] = pending(v+34*(g+4),hi);
            kv16<true>(reinterpret_cast<const Byte*>(&f),0,value);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = 2*g+i;
            acc[j] = wmma(transpose(value[i],ident),prob,acc[j]);
        }
    }
}

template<int K, int Columns, bool Aligned>
__device__ __forceinline__ void single(
    const float* q, const Byte* cache, const U* positions, U tokens, U dense, float* partials) {
    static_assert(K == 2 || K == 4);
    static_assert(Columns == 16 || Columns == 32);
    const U row = blockIdx.y, kv = blockIdx.x, lane = threadIdx.x;
    const U c = lane%16, hi = lane/16, head = kv*G::group+c%8;
    const bool sparse = row >= dense;
    const U count = sparse ? Rows::count(tokens+row) : tokens+row;
    if (sparse) positions += size_t(row-dense)*Rows::stride;
    const U slot = Columns == 16 ? 8*hi+c%8 : lane;
    q += size_t(row)*G::query_row + head*G::query_stride;
    __shared__ H query[2*Groups][Columns];
    if (Columns == 32 || c < 8) {
#pragma unroll
        for (int g = 0; g < Groups; ++g)
#pragma unroll
            for (int i = 0; i < 2; ++i)
                query[2*g+i][slot] = __builtin_convertvector(
                    *reinterpret_cast<const F*>(q+32*g+16*hi+8*i)*G::scale,H);
    }
    if constexpr (Columns == 16) __syncthreads();
    H ident;
#pragma unroll
    for (U e = 0; e < 8; ++e) ident[e] = 8*hi+e == c ? _Float16(1.f) : _Float16(0.f);
    F acc[G::fragments] = {};
    float ref = LOWEST, mass = 0;
    const U full = count & ~15u;
    const Byte* keys = cache + kv*Cache::key;
    U current = c < count ? (sparse ? positions[c] : c) : 0;
    U next = (Aligned ? full >= 32u : c+16 < count) ? (sparse ? positions[c+16] : c+16) : 0;
    Fragment carry[K];
#pragma unroll
    for (int g = 0; g < K; ++g) carry[g] = pending(keys+size_t(current)*Cache::stride+34*g,hi);
#pragma unroll 1
    for (U base = 0; base < full; base += 16) {
        // Full tiles use exactly 16 valid positions. Clamping the tile index
        // rather than each lane keeps the prefetch converged, even on the
        // last two iterations. The unused carry references a resident row.
        const U p = (Aligned ? min(base+32,full-16) : base+32) + c;
        const U ahead_id = Aligned || p < count ? (sparse ? positions[p] : p) : 0;
        single_tile<false>(keys+size_t(current)*Cache::stride,keys+size_t(next)*Cache::stride,
                           base,count,slot,query,ident,carry,ref,mass,acc);
        current = next;
        next = ahead_id;
    }
    if (full < count) {
        if constexpr (Aligned) current = full+c < count ? (sparse ? positions[full+c] : full+c) : 0;
        single_tile<true>(keys+size_t(current)*Cache::stride,nullptr,full,count,slot,
                          query,ident,carry,ref,mass,acc);
    }
    mass += __shfl_xor(mass,16,32);
    if (c >= 8) return;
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

#define GQAX_SINGLE(label,k,columns,aligned) \
KERNEL void __launch_bounds__(32) gqax_##label(const float* q, const Byte* cache, \
    const U* positions, U tokens, U dense, float* partials) { \
    radiance::gqax::single<k,columns,aligned>(q,cache,positions,tokens,dense,partials); \
}
GQAX_SINGLE(single_chain,2,16,false)
GQAX_SINGLE(single_deep,4,16,false)
GQAX_SINGLE(single_q,2,32,false)
GQAX_SINGLE(align_chain,2,16,true)
GQAX_SINGLE(align_deep,4,16,true)
GQAX_SINGLE(align_q,2,32,true)
#undef GQAX_SINGLE
