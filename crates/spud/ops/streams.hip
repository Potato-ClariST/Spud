// Residual streams of the hyper-connections. A token has up to four streams of
// `n` values each, one after the other. Qwen4 reads them through a gate per value
// and NemoChonk through one weight per stream, which norm_rows applies.

// u goes into every stream of its token. It replaces them, or is added with one
// factor per stream, or joins the streams that `mix` (3 by 3) has mixed first.
// The mix follows MIT llama.cpp 80ca635e13fe0baadbb82861e5937b0400ce7ba2
// src/models/nemochonk.cpp: out[a] = sum_b mix[b + a*3] * s[b] + w[a] * u.
// Each thread loads all of its streams before it stores one.
KERNEL void write_streams(float *streams, const float *mix, const float *w, U w_stride, const float *u,
                          U n, U count) {
    const U i = blockIdx.x * 256 + threadIdx.x, token = blockIdx.y;
    if (i >= n) return;
    float *s = streams + size_t(token) * count * n + i;
    const float v = u[size_t(token) * n + i];
    if (w) w += size_t(token) * w_stride;
    if (mix) {
        const float a = s[0], b = s[n], c = s[2 * n];
#pragma unroll
        for (U r = 0; r < 3; ++r) s[r * n] = mix[3 * r] * a + mix[3 * r + 1] * b + mix[3 * r + 2] * c + w[r] * v;
        return;
    }
#pragma unroll
    for (U r = 0; r < 4; ++r) {
        if (r < count) s[r * n] = w ? fmaf(w[r], v, s[r * n]) : v;
    }
}

// The mean of four normalized streams, each value through its own gate. With
// `gain`, `x` holds the streams before normalization and `scales` the RMS scale
// of each, as norm_pack leaves them. The result also goes to `q` as Q8_1 blocks.
KERNEL void read_streams(const float *x, const float *gain, const float *scales, const float *gates,
                         float *out, block_q8_1 *q) {
    constexpr U n = 2048;
    const U i = blockIdx.x * 256 + threadIdx.x, token = blockIdx.y;
    x += token * 4 * n;
    gates += token * 4 * n;
    float v = 0.f;
    if (gain) {
        scales += token * 4;
        // Issue the independent stream and gate loads together.
#pragma unroll
        for (U s = 0; s < 4; ++s) {
            const U j = i + s * n;
            v = fmaf(x[j] * (scales[s] * gain[j]), sig(gates[j]), v);
        }
    } else {
#pragma unroll
        for (U j = i; j < 4 * n; j += n) v = fmaf(x[j], sig(gates[j]), v);
    }
    v *= .25f;
    out[token * n + i] = v;
    if (q) pack_wave(v, q, n, 0, 0, token, i / 32);
}

// A pair of rows per stream for the draft blocks: the embedding of the token,
// then its hidden stream. NemoChonk's order follows llama.cpp #35028 (MIT).
KERNEL void pair_rows(const float *e, const float *h, float *out, U n, U count, U e_stride) {
    const U i = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    if (i >= n) return;
    out += size_t(row) * 2 * n + i;
    out[0] = e[size_t(row / count) * e_stride + i];
    out[n] = h[size_t(row) * n + i];
}
