// Compiler-only reproducer. Each input word holds one token's two K32
// scales. Reinterpretation followed by the inverse must preserve all words.
using U = unsigned int;
using Words = U __attribute__((ext_vector_type(8)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

extern "C" __attribute__((global)) void direct(const Words* in, Words* out) {
    const Words pair = *in;
    Words result;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const auto v = __builtin_bit_cast(HalfPair, pair[i]);
        result[i] = __builtin_bit_cast(U, v);
    }
    *out = result;
}

extern "C" __attribute__((global)) void scalar(const Words* in, Words* out) {
    const Words pair = *in;
    Words result;
#pragma unroll
    for (U i = 0; i < 8; ++i) {
        const U word = pair[i];
        const auto v = __builtin_bit_cast(HalfPair, word);
        result[i] = __builtin_bit_cast(U, v);
    }
    *out = result;
}
