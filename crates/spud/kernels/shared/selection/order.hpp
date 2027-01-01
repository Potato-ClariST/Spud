#pragma once
// Packed ranking adapted from Radiance a0958bd6, libr4d/r4d_sample_stages_f32.hip.
// Copyright 2026 Deadcode and the radiance contributors, Apache-2.0.
namespace spud::selection {
using Key = unsigned long long;
struct Pair { float score; U id; };
static_assert(sizeof(Key) == 8 && sizeof(Pair) == 8);

// The low word favours lower IDs. Zero is padding and every finite key
// compares above it. Bitwise ranking places +0 above -0. Numeric ranking
// collapses the zeros. Masked ranking skips -inf and poisons NaN/+inf.
enum class Order { Bitwise, Numeric, Masked };

template<Order Policy>
__device__ __forceinline__ Key key(U bits, U id) {
    if constexpr (Policy == Order::Masked) {
        const float x = __uint_as_float(bits);
        if (x == -INFINITY) return 0;
        if (!isfinite(x)) return 0xffffffff00000000ull;
    } else {
        if ((bits & 0x7f800000u) == 0x7f800000u) return ~0ull;
    }
    if constexpr (Policy != Order::Bitwise)
        if (__uint_as_float(bits) == 0.f) bits = 0;
    const U ordered = bits >> 31 ? ~bits : bits ^ 0x80000000u;
    return (Key(ordered) << 32) | ~id;
}

__device__ __forceinline__ U id(Key k) {
    return k == ~0ull ? ~0u : ~U(k);
}

// Top-20 readback stores FP32 bits followed by ID. Its empty and invalid
// records are distinct from the in-device masking convention.
__device__ __forceinline__ void unpack(Key k, U* pair) {
    if (!k) { pair[0] = pair[1] = 0; return; }
    if (k == ~0ull) { pair[0] = 0x7fc00000u; pair[1] = ~0u; return; }
    const U high = U(k >> 32);
    pair[0] = high >> 31 ? high ^ 0x80000000u : ~high;
    pair[1] = ~U(k);
}

// DFlash stores ID first. Logit draws and routing store score first.
// Compare named fields so both keep their existing in-memory layout.
template<class Candidate>
__device__ __forceinline__ bool better(Candidate a, Candidate b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

__device__ __forceinline__ Pair best(Pair a, Pair b) {
    return better(b, a) ? b : a;
}

template<int First = 16, class Candidate>
__device__ __forceinline__ Candidate wave_best(Candidate a) {
#pragma unroll
    for (U step = First; step; step >>= 1) {
        Candidate b;
        b.id = __shfl_xor(a.id, step, 32);
        b.score = __shfl_xor(a.score, step, 32);
        if (better(b, a)) a = b;
    }
    return a;
}

// Every lane consumes the winner to retire register entries. The barrier
// after reading the wave leaders protects the next rank's scratch reuse.
__device__ __forceinline__ Pair block_best(Pair a) {
    __shared__ Pair partial[8];
    const U t = threadIdx.x;
    a = wave_best(a);
    if (!(t % 32)) partial[t / 32] = a;
    __syncthreads();
    a = wave_best<4>(partial[t % 8]);
    __syncthreads();
    return a;
}

template<int N = 16, class Word>
__device__ __forceinline__ Word wave_max(Word x) {
    if constexpr (sizeof(Word) == sizeof(U)) {
        x = max(x, wave_partner<N>(x));
    } else {
        const Key y = (Key(wave_partner<N>(U(x >> 32))) << 32) | wave_partner<N>(U(x));
        x = y > x ? y : x;
    }
    if constexpr (N > 1) return wave_max<N / 2>(x);
    else return x;
}

// Only lane zero publishes a packed winner. The single-token 256-thread
// variant replicates eight leaders and needs only the last three steps.
template<U Threads, bool Replicate = false>
__device__ __forceinline__ Key block_max(Key v) {
    static_assert(Threads == 256 || Threads == 1024);
    static_assert(!Replicate || Threads == 256);
    __shared__ Key partial[Threads / 32];
    const U t = threadIdx.x;
    v = wave_max(v);
    if (!(t % 32)) partial[t / 32] = v;
    __syncthreads();
    if (t < 32) {
        if constexpr (Replicate) return wave_max<4>(partial[t % 8]);
        else if constexpr (Threads == 1024) return wave_max(partial[t]);
        else return wave_max(t < 8 ? partial[t] : Key(0));
    }
    return 0;
}
} // namespace spud::selection
