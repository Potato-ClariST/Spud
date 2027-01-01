//! Adapted from quantize_row_q8_K_ref in ggml-quants.c and the AVX2
//! IQ4_XS/Q4_K x Q8_K dots in ggml-cpu/arch/x86/quants.c, llama.cpp
//! 65c9b158. Copyright (c) 2023-2026 The ggml authors. MIT.
//! Fold adjacent 16-value sums into 32-value groups for affine Q4_K.
use super::*;
use anyhow::ensure;

#[derive(Clone, Copy)]
pub(super) struct Block {
    d: f32,
    codes: [i8; 256],
    sums: [i16; 8],
}

pub(super) fn pack<const N: usize>(x: &[f32]) -> Result<[Block; N]> {
    assert_eq!(x.len(), N * 256);
    let mut blocks = [Block {
        d: 0.,
        codes: [0; 256],
        sums: [0; 8],
    }; N];
    for (b, row) in blocks.iter_mut().zip(x.as_chunks::<256>().0) {
        let mut peak = 0f32;
        for &v in row {
            ensure!(v.is_finite(), "nonfinite Q8_K input");
            if v.abs() > peak.abs() {
                peak = v;
            }
        }
        if peak == 0. {
            continue;
        }
        let inv = -127. / peak;
        ensure!(inv.is_finite(), "Q8_K scale overflow");
        b.d = 1. / inv;
        ensure!(b.d.is_finite(), "nonfinite Q8_K scale");
        for (dst, &v) in b.codes.iter_mut().zip(row) {
            *dst = (v * inv).round_ties_even().clamp(-127., 127.) as i8;
        }
        for (out, group) in b.sums.iter_mut().zip(b.codes.as_chunks::<32>().0) {
            *out = group.iter().map(|&v| i16::from(v)).sum();
        }
    }
    Ok(blocks)
}

// Adapt Strata 68d642db dot_avx2.cpp iq4_xs_scales / iq4_xs_lanes.
// Copyright (c) 2026 Niko1221 and the Strata contributors, MIT.
// Two groups share a 32-byte lookup. Keep Spud's FP32 row reduction.
#[target_feature(enable = "avx2")]
unsafe fn iq4_lanes(w: &[u8], a: &Block, table: __m128i) -> __m256i {
    let lo = _mm256_srlv_epi32(
        _mm256_set1_epi32(i32::from_le_bytes(w[4..8].try_into().unwrap())),
        _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28),
    );
    let hi = _mm256_srlv_epi32(
        _mm256_set1_epi32(u16::from_le_bytes([w[2], w[3]]).into()),
        _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14),
    );
    let scales = _mm256_sub_epi32(
        _mm256_or_si256(
            _mm256_and_si256(lo, _mm256_set1_epi32(15)),
            _mm256_slli_epi32::<4>(_mm256_and_si256(hi, _mm256_set1_epi32(3))),
        ),
        _mm256_set1_epi32(32),
    );
    let mut ls = [0i32; 8];
    // SAFETY: exactly eight i32 scales.
    unsafe { _mm256_storeu_si256(ls.as_mut_ptr().cast(), scales) };
    let lut = _mm256_broadcastsi128_si256(table);
    let mask = _mm256_set1_epi8(15);
    let mut sums = [_mm256_setzero_si256(); 2];
    for k in 0..4 {
        // SAFETY: four full loads at 8, 40, 72 and 104 in a 136-byte block.
        let q = unsafe { _mm256_loadu_si256(w[8 + 32 * k..].as_ptr().cast()) };
        let l = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, mask));
        let h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(q), mask));
        let groups = [
            _mm256_permute2x128_si256::<0x20>(l, h),
            _mm256_permute2x128_si256::<0x31>(l, h),
        ];
        for j in 0..2 {
            let i = k * 2 + j;
            // SAFETY: i is in 0..8 and each activation group has 32 bytes.
            let b = unsafe { _mm256_loadu_si256(a.codes[32 * i..].as_ptr().cast()) };
            let pairs =
                _mm256_maddubs_epi16(_mm256_abs_epi8(groups[j]), _mm256_sign_epi8(b, groups[j]));
            sums[j] = _mm256_add_epi32(
                sums[j],
                _mm256_madd_epi16(pairs, _mm256_set1_epi16(ls[i] as i16)),
            );
        }
    }
    _mm256_add_epi32(sums[0], sums[1])
}

// All dot products in a group are integer. Even the largest signed
// IQ4_XS pair fits i16 (2*127*127). Accumulate scaled groups in i32.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn project(enc: Encoding, data: &[u8], x: &[Block], y: &mut [f32]) {
    assert!(matches!(enc, IQ4_XS | Q4_K) && !x.is_empty());
    let bytes = enc.block().1;
    let stride = x.len() * bytes;
    assert_eq!(data.len(), stride * y.len());
    let table = _mm_setr_epi8(
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    );
    for (row, out) in data.chunks_exact(stride).zip(y) {
        let mut acc = _mm256_setzero_ps();
        let mut bias = 0.0f32;
        for (w, a) in row.chunks_exact(bytes).zip(x) {
            let halves = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(
                w[..4].try_into().unwrap(),
            )));
            let d = _mm_cvtss_f32(halves) * a.d;
            let mut correction = 0i32;
            let dots = if enc == IQ4_XS {
                // SAFETY: exact 136-byte weight block and eight Q8 groups.
                unsafe { iq4_lanes(w, a, table) }
            } else {
                let mut sum = _mm256_setzero_si256();
                for (g, codes) in a.codes.as_chunks::<32>().0.iter().enumerate() {
                    // SAFETY: a whole activation group and one complete pair
                    // of packed Q4_K groups in bytes 16..144.
                    let b = unsafe { _mm256_loadu_si256(codes.as_ptr().cast()) };
                    let q = unsafe { _mm256_loadu_si256(w[16 + 32 * (g / 2)..].as_ptr().cast()) };
                    let q = if g % 2 == 0 {
                        q
                    } else {
                        _mm256_srli_epi16::<4>(q)
                    };
                    let values = _mm256_and_si256(q, _mm256_set1_epi8(15));
                    let (scale, min) = if g < 4 {
                        (w[4 + g] & 63, w[8 + g] & 63)
                    } else {
                        (
                            (w[8 + g] & 15) | ((w[g] >> 6) << 4),
                            (w[8 + g] >> 4) | ((w[4 + g] >> 6) << 4),
                        )
                    };
                    correction += i32::from(min) * i32::from(a.sums[g]);
                    let pairs = _mm256_maddubs_epi16(values, b);
                    sum = _mm256_add_epi32(
                        sum,
                        _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale.into())),
                    );
                }
                sum
            };
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dots), acc);
            if enc == Q4_K {
                let min = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(halves, halves));
                bias = (-a.d * min).mul_add(correction as f32, bias);
            }
        }
        let mut lanes = [0.; 8];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        *out = lanes.iter().sum::<f32>() + bias;
    }
}

#[test]
fn signed_scale_and_extremes() -> Result<()> {
    let mut x = [0.; 512];
    x[..32].fill(-2.);
    x[32] = 2.;
    let [a, b] = pack::<2>(&x)?;
    assert_eq!(a.codes[0], -127);
    assert_eq!(a.codes[32], 127);
    assert_eq!(a.sums[0], -4064);
    assert!(a.d > 0. && b.d == 0.);
    x[0] = f32::NAN;
    assert!(pack::<2>(&x).is_err());
    Ok(())
}

#[test]
fn integer_dots_match_dequantized_inputs() -> Result<()> {
    if !simd() {
        return Ok(());
    }
    let mut x = [0.; 512];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i * 17 % 53) as f32 - 26.) / 27.;
    }
    x[0] = 2.;
    x[256] = -3.;
    let packed = pack::<2>(&x)?;
    for enc in [IQ4_XS, Q4_K] {
        let bytes = enc.block().1;
        let mut data = vec![0; bytes * 2 * 35];
        for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 67 + j * 29) as u8;
            }
            b[1] = 0x24;
            if enc == Q4_K {
                b[3] = 0x28;
            }
        }
        let mut expected = [0.; 35];
        for (r, out) in data.chunks_exact(bytes * 2).zip(&mut expected) {
            let mut dot = 0f64;
            for (w, a) in r.chunks_exact(bytes).zip(&packed) {
                let mut decoded = [0.; 256];
                quant::block(enc, w, &mut decoded)?;
                for (v, q) in decoded.into_iter().zip(a.codes) {
                    dot += f64::from(v) * f64::from(a.d) * f64::from(q);
                }
            }
            *out = dot as f32;
        }
        let mut got = [0.; 35];
        // SAFETY: simd() above checked the required features.
        unsafe { project(enc, &data, &packed, &mut got) };
        assert!(crate::relative(&expected, &got) <= 1e-5);
    }
    Ok(())
}
