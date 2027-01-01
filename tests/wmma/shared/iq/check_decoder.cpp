// Host-only exercise of the actual IQ3 decoder. One untimed pass fills the
// emulated shared LUT, then a second pass observes it after all lanes ran.
// The GPU benchmark separately checks barriers, WMMA and the output masks.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

using U = unsigned;
using std::min;
namespace p16 {
using B = unsigned char;
using H = _Float16;
using H2 = H __attribute__((ext_vector_type(2)));
using H8 = H __attribute__((ext_vector_type(8)));
constexpr float WS = 256;
inline float half_at(const B* src) {
    H x;
    std::memcpy(&x, src, 2);
    return float(x);
}
inline H2 both(float x) { return H2{H(x), H(x)}; }
inline void byte_pairs(U v, H2* dst) {
    for (U n = 0; n < 4; ++n) dst[n/2][n%2] = H(1024 + ((v >> (8*n)) & 255));
}
inline H8 signs(U lo, U hi, U mask, float d) {
    H8 v;
    for (U n = 0; n < 8; ++n) {
        H mag = H(((n < 4 ? lo : hi) >> (8*(n%4))) & 255);
        v[n] = mag * H((mask & (1 << n) ? -d : d)*WS);
    }
    return v;
}
template<class D, U, U, U, U, bool, class... Args> void dense(Args...) {}
}
#define KERNEL
#define __launch_bounds__(...)
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __syncthreads() ((void)0)
#include "kernels/shared/iq/dense.hpp"

using p16::B;
using p16::H;

// Independent scalar GGUF decode at one K column, following the block layout
// in prompt16_formats.hip. Round scale before multiplying the codebook value.
template<U Q>
H reference(const B* p, U col) {
    const U g = col/32, within = col%32, i = col/4;
    const U neg = Q == 10 ? 66 : 74;
    U bits;
    std::memcpy(&bits, p+neg+4*g, 4);
    const U sign = Q == 10 ? (ksigns_iq2xs[(bits >> (7*(within/8))) & 127u] >> (col%8)) & 1u
                           : (bits >> within) & 1u;
    const U id = p[2+i] + (Q == 10 ? 0 : (((p[66+g] >> (i%8)) & 1u) << 8));
    const U grid = Q == 10 ? iq3xxs_grid[id] : iq3s_grid[id];
    const H magnitude = H((grid >> (8*(col%4))) & 255u);
    const float factor = Q == 10 ? (float(bits >> 28) + 0.5f)*0.5f
                                 : 1.f + 2.f*((p[106+g/2] >> (4*(g%2))) & 15);
    const H scale = H(p16::half_at(p)*factor*256);
    return magnitude*(sign ? -scale : scale);
}

template<U Q, U Rows, U Segment, U Threads, bool Cached>
bool check(std::mt19937& rng) {
    using D = spud_iq3_dense::Decoder<Q, Rows, Segment, Threads, Cached>;
    constexpr U K = 768, blocks = K/256, stride = (Q == 10 ? 98 : 110)*blocks;
    static_assert(D::row_bytes(K) == stride);
    B bytes[(Rows+1)*stride];
    for (auto& x : bytes) x = B(rng());
    for (U i = 0; i < (Rows+1)*blocks; ++i) {
        const H scale = i%13 ? H((int(rng()%1025)-512)/65536.f) : H(-0.f);
        std::memcpy(bytes+i*(stride/blocks), &scale, 2);
    }
    alignas(16) H tile[Segment/16][Rows][16];
    for (U j = 0; j < K; j += Segment) {
        for (int pass = (Cached && !j) ? 2 : 1; pass > 0; --pass) {
            std::memset(tile, 0xff, sizeof(tile));
            for (U tid = 0; tid < Threads; ++tid) {
                D d;
                d.fetch(bytes, stride, 2, Rows+1, j, tid);
                d.decode(j, tid, tile);
            }
        }
        for (U r = 0; r < Rows; ++r)
            for (U k = 0; k < Segment; ++k) {
                const B* p = bytes + min(r+2, Rows)*stride + ((j+k)/256)*(stride/blocks);
                const H expect = reference<Q>(p, (j+k)%256);
                const H actual = tile[k/16][r][k%16];
                if (std::memcmp(&expect, &actual, 2)) {
                    std::fprintf(stderr, "Q=%u segment=%u tile=%u tid_count=%u cached=%d row=%u K=%u\n",
                                 Q, Segment, Rows, Threads, Cached, r, j+k);
                    return false;
                }
            }
    }
    return true;
}
template<U Q>
bool all(std::mt19937& rng) {
    return check<Q,64,128,256,true>(rng) && check<Q,64,128,256,false>(rng)
        && check<Q,64,256,256,true>(rng) && check<Q,64,256,256,false>(rng)
        && check<Q,32,256,256,true>(rng) && check<Q,64,256,512,true>(rng);
}
int main() {
    std::mt19937 rng(30901);
    if (!all<10>(rng) || !all<12>(rng)) return 1;
    std::puts("IQ3: 12 decoder layouts, 540672 FP16 values matched");
}
