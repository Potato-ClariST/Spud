// Isolated fused expert trial, included after schedule.hip. Four weight formats
// share the activation panel, WMMA, group restoration and FP16 output layout.
#pragma once
namespace weight_trial {
using namespace tiles;
using U2 = U __attribute__((ext_vector_type(2)));

// Each byte of both IQ3 magnitude tables is strictly positive. The borrow
// from the preceding byte cancels the 1 in each higher byte of 0x01010100.
// Select original or negated bytes independently, with no per-sign branch.
__device__ __forceinline__ U iq_sign(U x, U mask) {
    const U which = 0x03020100u | (((mask & 15u) * 0x00810204u) & 0x04040404u);
    return p16::perm(0x01010100u - x, x, which);
}

// Expand eight six-bit scale/min pairs just once per superblock. Keep
// packed coefficient bytes until the quarter that uses them.
struct Block {
    float d, dm;
    U sc0, sc1, mi0, mi1;
    Pair high[2];
};
template<U Q>
__device__ __forceinline__ Block begin(const Byte* p, U h) {
    const auto v = schedule::header<Q>(p, h);
    Block b = {};
    b.d = v.d;
    if constexpr (affine<Q>) {
        b.dm = v.dm;
        b.sc0 = v.a & 0x3f3f3f3fu;
        b.mi0 = v.b & 0x3f3f3f3fu;
        b.sc1 = (v.c & 0x0f0f0f0fu) | ((v.a >> 2) & 0x30303030u);
        b.mi1 = ((v.c >> 4) & 0x0f0f0f0fu) | ((v.b >> 2) & 0x30303030u);
        if constexpr (Q == 5) {
            b.high[0] = v.hi[0];
            b.high[1] = v.hi[1];
        }
    } else if constexpr (Q == 12) {
        b.sc0 = v.a;
        b.high[0] = load8(p + 66);
    }
    return b;
}

struct Compressed {
    Pair low[2];
    U sign[2];
};
template<U Q>
__device__ __forceinline__ Compressed load(const Byte* p, U q, U h) {
    Compressed a = {};
    if constexpr (affine<Q>) {
        const auto raw = schedule::load_quarter<Q>(p, q, h);
        a.low[0] = raw.raw[0];
        a.low[1] = raw.raw[1];
    } else {
        static_assert(Q == 10 || Q == 12);
#pragma unroll
        for (U z = 0; z < 2; ++z) {
            const U j = 2*q + z;
            a.low[z] = load8(p + 2 + 8*j);
            a.sign[z] = *reinterpret_cast<const p16::Word*>(p + (Q == 10 ? 66 : 74) + 4*j);
        }
    }
    return a;
}

template<U Q>
__device__ __forceinline__ Weight decode(const Block& b, const Compressed& a, U q, U h, U z) {
    const U sel = 0x0100u + q * 0x0202u;
    Weight w = {};
    if constexpr (affine<Q>) {
        const U sc = p16::perm(b.sc1, b.sc0, sel);
        const U mi = p16::perm(b.mi1, b.mi0, sel);
        w.d0 = b.d * float((sc >> (8*z)) & 255u);
        w.d1 = -b.dm * float((mi >> (8*z)) & 255u);
        if constexpr (Q == 5) w.d1 += 16.f * w.d0;
#pragma unroll
        for (U u = 0; u < 2; ++u) {
            Pair value = (a.low[u] >> (4*z)) & 0x0f0f0f0f;
            if constexpr (Q == 5) {
                // Low nibble plus 0xf0 if the original fifth bit is zero
                // is exactly the signed byte code (unsigned code - 16).
                auto neg = ((~b.high[u]) >> (2*q + z)) & 0x01010101;
                value |= __builtin_bit_cast(Pair, __builtin_bit_cast(U2,neg) * 240u);
            }
            if (u == 0) w.lo = value;
            else w.hi = value;
        }
    } else {
        const U sign = z ? a.sign[1] : a.sign[0];
        const Pair raw = z ? a.low[1] : a.low[0];
        const U idx = p16::perm(U(raw[1]), U(raw[0]), 0x05040100u + h*0x02020202u);
        if constexpr (Q == 10) w.d0 = b.d * (float(sign >> 28) + .5f) * .5f;
        else w.d0 = b.d * float(1 + 2*((b.sc0 >> (8*q + 4*z)) & 15u));
#pragma unroll
        for (U u = 0; u < 2; ++u) {
            const U part = h + 2*u, i = (idx >> (16*u)) & 65535u;
            U a0, a1, s;
            if constexpr (Q == 10) {
                a0 = iq3xxs_grid[i & 255u]; a1 = iq3xxs_grid[i >> 8];
                s = ksigns_iq2xs[(sign >> (7*part)) & 127u];
            } else {
                const U high = p16::perm(b.high[0][1], b.high[0][0], sel) >> (8*z + 2*part);
                a0 = iq3s_grid[(i & 255u) | ((high & 1u) << 8)];
                a1 = iq3s_grid[(i >> 8) | ((high & 2u) << 7)];
                s = sign >> (8*part);
            }
            Pair value = {int(iq_sign(a0, s)), int(iq_sign(a1, s >> 4))};
            if (u == 0) w.lo = value;
            else w.hi = value;
        }
    }
    return w;
}

template<U Q>
__device__ __forceinline__ void gate_up(
    const Byte* __restrict__ gate, const Byte* __restrict__ up,
    const Panel* __restrict__ x, _Float16* __restrict__ out,
    U k, U rows, U n, const uint3* __restrict__ desc) {
    const U ix = blockIdx.y;
    const uint3 run = desc[ix];
    if (!run.z) return;
    const U lane = threadIdx.x%32, h = lane/16;
    const U row = 64*blockIdx.x + 16*(threadIdx.x/32) + lane%16;
    const size_t offset = (size_t(run.x)*rows + row) * (k/256) * schedule::span<Q>;
    const Byte* weights[2] = {gate + offset, up + offset};
    const Panel* panel = x + size_t(schedule::stripe(run,ix)) * (k/32);
    Vec acc[2][4] = {};
#pragma unroll 1
    for (U b = 0; b < k/256; ++b) {
        Block head[2];
        Compressed next[2];
#pragma unroll
        for (U m = 0; m < 2; ++m) {
            const auto* ptr = weights[m] + b*schedule::span<Q>;
            head[m] = begin<Q>(ptr, h);
            next[m] = load<Q>(ptr, 0, h);
        }
#pragma unroll 1
        for (U q = 0; q < 4; ++q) {
            const Compressed current[2] = {next[0], next[1]};
            if (q < 3) {
#pragma unroll
                for (U m = 0; m < 2; ++m) next[m] = load<Q>(weights[m] + b*schedule::span<Q>, q+1, h);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
            for (U z = 0; z < 2; ++z) {
                // Bound live INT32 and scale vectors to one K32 reduction.
                Weight w[2];
#pragma unroll
                for (U m = 0; m < 2; ++m)
                    w[m] = decode<Q>(head[m], current[m], q, h, z);
#pragma unroll
                for (U t = 0; t < 4; ++t) {
                    __builtin_amdgcn_sched_barrier(0);
                    if (16*t >= run.z) continue;
                    const auto& a = panel[size_t(t)*(k/32) + 8*b + 2*q + z];
                    Vec d = a.scale[h], s = {};
                    if constexpr (affine<Q>) s = a.sum[h];
                    const auto gate_dot = multiply<Q>(a.q[lane], w[0]);
                    const auto up_dot = multiply<Q>(a.q[lane], w[1]);
                    acc[0][t] = restore<Q>(acc[0][t], gate_dot, w[0], d, s);
                    acc[1][t] = restore<Q>(acc[1][t], up_dot, w[1], d, s);
                }
            }
        }
    }
    out += size_t(row/64)*n*64 + row%64;
#pragma unroll
    for (U t = 0; t < 4; ++t)
#pragma unroll
        for (U e = 0; e < 8; ++e) {
            U idx = 16*t + 8*h + e;
            if (idx >= run.z) continue;
            const float g = acc[0][t][e];
            const float y = g*(acc[1][t][e]*p16::XS)/(1.f + expf(-g));
            out[size_t(run.y + idx)*64] = p16::settle(_Float16(y));
        }
}
}

#define WEIGHT_TRIAL(q) \
KERNEL __launch_bounds__(128) void weight_trial_##q( \
    const unsigned char* gate, const unsigned char* up, const tiles::Panel* x, _Float16* out, \
    U k, U rows, U n, const uint3* desc, U /*prior*/) { \
    weight_trial::gate_up<q>(gate,up,x,out,k,rows,n,desc); \
}
WEIGHT_TRIAL(4)
WEIGHT_TRIAL(5)
WEIGHT_TRIAL(10)
WEIGHT_TRIAL(12)
#undef WEIGHT_TRIAL
