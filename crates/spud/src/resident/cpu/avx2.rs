//! Adapted from ggml_vec_dot_iq4_xs_q8_K and ggml_vec_dot_q4_K_q8_K
//! (llama.cpp 65c9b158, ggml/src/ggml-cpu/arch/x86/quants.c).
//! Copyright (c) 2023-2026 The ggml authors. MIT, see third_party/llama.cpp/LICENSE.
//! Use ggml's packed code and scale expansion with Spud's FP32 FMA order.
use super::*;

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn accumulate(mut sum: __m256, codes: __m256i, x: &[f32; 32], d: f32, m: f32) -> __m256 {
    let lo = _mm256_castsi256_si128(codes);
    let hi = _mm256_extracti128_si256::<1>(codes);
    let parts = [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)];
    for (part, a) in parts.into_iter().zip(x.as_chunks::<8>().0) {
        let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(part));
        let w = _mm256_sub_ps(_mm256_mul_ps(q, _mm256_set1_ps(d)), _mm256_set1_ps(m));
        // SAFETY: a is exactly eight floats, no alignment required.
        sum = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(a.as_ptr()) }, w, sum);
    }
    sum
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn project(enc: Encoding, data: &[u8], x: &[f32], y: &mut [f32]) {
    assert!(matches!(enc, IQ4_XS | Q4_K) && x.len().is_multiple_of(256));
    let size = enc.block().1;
    let stride = size * (x.len() / 256);
    assert_eq!(data.len(), stride * y.len());
    let table = _mm_setr_epi8(
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    );
    for (row, out) in data.chunks_exact(stride).zip(y) {
        let mut sum = _mm256_setzero_ps();
        for (b, a) in row.chunks_exact(size).zip(x.as_chunks::<256>().0) {
            let halves = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(
                b[..4].try_into().unwrap(),
            )));
            let d = _mm_cvtss_f32(halves);
            let groups = a.as_chunks::<32>().0;
            if enc == IQ4_XS {
                let mask = _mm_set1_epi8(15);
                let mut high = u16::from_le_bytes([b[2], b[3]]);
                for (g, bytes) in b[8..].as_chunks::<16>().0.iter().enumerate() {
                    // SAFETY: each group has 16 packed bytes and 32 activations.
                    let q = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
                    let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, mask));
                    let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), mask));
                    let code = _mm256_set_m128i(hi, lo);
                    let low = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
                    let factor = (low | ((high as u8 & 3) << 4)) as i32 - 32;
                    high >>= 2;
                    sum = unsafe { accumulate(sum, code, &groups[g], d * factor as f32, 0.) };
                }
            } else {
                let mask = _mm256_set1_epi8(15);
                let min = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(halves, halves));
                let word = |i| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
                let (s, m, sm) = (word(4), word(8), word(12));
                let unpack = |base: u32, extra: u32| {
                    let lo = base & 0x3f3f3f3f;
                    let hi = (extra & 0x0f0f0f0f) | (((base >> 6) & 0x03030303) << 4);
                    (u64::from(lo) | (u64::from(hi) << 32)).to_le_bytes()
                };
                let scales = unpack(s, sm);
                let mins = unpack(m, sm >> 4);
                for (j, bytes) in b[16..].as_chunks::<32>().0.iter().enumerate() {
                    // SAFETY: a 32-byte load covers exactly two adjacent groups.
                    let q = unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
                    let lo = _mm256_and_si256(q, mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), mask);
                    for (i, code) in [lo, hi].into_iter().enumerate() {
                        let g = 2 * j + i;
                        sum = unsafe {
                            accumulate(
                                sum,
                                code,
                                &groups[g],
                                d * scales[g] as f32,
                                min * mins[g] as f32,
                            )
                        };
                    }
                }
            }
        }
        let mut parts = [0.; 8];
        unsafe { _mm256_storeu_ps(parts.as_mut_ptr(), sum) };
        *out = parts.iter().sum();
    }
}
