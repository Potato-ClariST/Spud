// The weighted sum of each token's expert rows, in router order. It starts from
// the token's shared expert, if there is one. Rows below `split` are at `near`
// and the others at `far`. A token's `top` rows start `pitch` after those of the
// previous token. With `placed`, the row of every rank follows the factors.
//
// The result goes to `out`, or straight into the four residual streams of Qwen4
// with the token's stream factors, which are `code_stride` apart. The fused
// update follows Strata q4_glue.cu moe_merge_inject_kernel (68d642db, MIT).
KERNEL void mix_experts(const float *near, const float *far, U split, U pitch, U placed,
                        const float *weights, U stride, const float *shared, U shared_stride, const float *gate,
                        U n, U top, float *out, float *streams, const float *code, U code_stride) {
    const U token = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    weights += size_t(token) * stride;
    const auto term = [&](U j) {
        const U row = placed ? U(weights[top + j]) : token * pitch + j;
        return row < split ? near[size_t(row) * n + i] : far[size_t(row - split) * n + i];
    };
    float v = shared ? fmaf(shared[size_t(token) * shared_stride + i], gate[token], weights[0] * term(0))
                     : fmaf(weights[0], term(0), 0.f);
    if (top == 8) {
#pragma unroll
        for (U j = 1; j < 8; ++j) v = fmaf(weights[j], term(j), v);
    } else {
        for (U j = 1; j < top; ++j) v = fmaf(weights[j], term(j), v);
    }
    if (!streams) {
        out[size_t(token) * n + i] = v;
        return;
    }
    streams += size_t(token) * 4 * n + i;
    code += size_t(token) * code_stride;
#pragma unroll
    for (U s = 0; s < 4; ++s) streams[s * n] = fmaf(code[s], v, streams[s * n]);
}
