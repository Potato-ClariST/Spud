#pragma once
// One list for dense, paired, routed, windowed and slot products.
// The three columns are the exported suffix, GGML type and dot suffix.
#define SPUD_FLOATS(X) X(f32, XF32, xf32) X(f16, XF16, xf16) X(bf16, XBF16, xbf16)
#define SPUD_TUNED(X) X(q8, Q8_0, q8_0) X(q4, Q4_K, q4_K) X(q5, Q5_K, q5_K) X(q6, Q6_K, q6_K) X(q8k, Q8_K, q8_K)
#define SPUD_PACKED(X) X(iq4, IQ4_XS, iq4_xs) X(iq3, IQ3_S, iq3_s) X(iq3xxs, IQ3_XXS, iq3_xxs) X(iq2s, IQ2_S, iq2_s)
#define SPUD_LOW(X) X(q1_0, Q1_0, q1_0) X(q2_0, Q2_0, q2_0) X(tq1_0, TQ1_0, tq1_0) X(tq2_0, TQ2_0, tq2_0)
#define SPUD_OTHER_EXCEPT_MX(X) X(nl, IQ4_NL, iq4_nl) X(q4_0, Q4_0, q4_0) X(q4_1, Q4_1, q4_1) X(q5_0, Q5_0, q5_0) \
    X(q5_1, Q5_1, q5_1) X(q2, Q2_K, q2_K) X(q3, Q3_K, q3_K) X(iq2xxs, IQ2_XXS, iq2_xxs) X(iq2xs, IQ2_XS, iq2_xs) \
    X(iq1s, IQ1_S, iq1_s) X(iq1m, IQ1_M, iq1_m) X(nvfp4, NVFP4, nvfp4) SPUD_LOW(X)
#define SPUD_OTHER(X) SPUD_OTHER_EXCEPT_MX(X) X(mxfp4, MXFP4, mxfp4)
#define SPUD_QUANTS(X) SPUD_TUNED(X) SPUD_PACKED(X) SPUD_OTHER(X)
#define SPUD_MATRICES(X) SPUD_FLOATS(X) SPUD_QUANTS(X)
