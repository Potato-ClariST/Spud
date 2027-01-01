#pragma once
// Load four native codes per word. Keep scale and the signed DOT4
// accumulation in TritGroup. All byte products fit within 16 bits.
namespace spud_quant {
template<U Kind> struct PackedTrit {
    static_assert(Kind == 27 || Kind == 28);
    __device__ __forceinline__ static U four(const B* p, U i) {
        U raw, codes;
        if constexpr (Kind == 28) {
            __builtin_memcpy(&raw, p + (i / 128) * 32 + i % 32, 4);
            codes = (raw >> (2 * ((i / 32) % 4))) & 0x03030303u;
        } else {
            const U offset = i < 160 ? i % 32 : i < 240 ? 32 + i % 16 : 48;
            const U digit = i < 160 ? i / 32 : i < 240 ? (i-160) / 16 : (i-240) / 4;
            const U power = digit == 4 ? 81u : (0x1b090301u >> (8*(digit%4))) & 255u;
            __builtin_memcpy(&raw, p + offset, 4);
            // Multiply modulo 256 first, then take the high byte of 3*x.
            constexpr U mask = 0x00ff00ffu;
            const U lo = (((raw & mask) * power) & mask) * 3u;
            const U hi = ((((raw >> 8) & mask) * power) & mask) * 3u;
            codes = ((lo >> 8) & mask) | (hi & (mask << 8));
        }
        // The bias prevents a borrow across byte boundaries when a digit is 0.
        return ((codes | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
    }
};
}
