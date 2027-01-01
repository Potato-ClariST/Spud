//! Scalar numerical interpretation of Spud's original-order blocks. See
//! https://onnx.ai/onnx/repo-docs/DequantizePacked.html#mathematical-decoding-rules
use crate::grids::*;
use anyhow::{Result, ensure};
use spud_format::layout::Encoding::{self, *};

fn word(b: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([b[pos], b[pos + 1]])
}

fn half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let mantissa = u32::from(bits & 1023);
    let mag = match (bits >> 10) & 31 {
        0 => (mantissa as f32 * (1.0 / 16777216.0)).to_bits(),
        31 => 0x7f800000 | (mantissa << 13),
        e => (u32::from(e + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | mag)
}

// Group bytes into strips. Within a strip, read all low fields before high ones.
fn plane(bytes: &[u8], j: usize, width: usize, bits: usize) -> i32 {
    let fields = 8 / bits;
    let offset = j / (width * fields) * width + j % width;
    i32::from(bytes[offset] >> (bits * (j / width % fields))) & ((1 << bits) - 1)
}

const FP4_DOUBLE: [i32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
const NL: [i32; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Decode exactly one block. Inputs and outputs must have the format's exact sizes.
pub fn block(enc: Encoding, b: &[u8], out: &mut [f32]) -> Result<()> {
    ensure!(
        enc.block() == (out.len(), b.len()),
        "invalid {enc:?} block length"
    );
    let h = |p| half(word(b, p));
    match enc {
        F32 => out[0] = f32::from_le_bytes(b.try_into()?),
        BF16 => out[0] = f32::from_bits(u32::from(word(b, 0)) << 16),
        F16 => out[0] = h(0),
        Q1_0 | Q2_0 | TQ2_0 => {
            let d = if enc == TQ2_0 { h(64) } else { h(0) };
            for (j, y) in out.iter_mut().enumerate() {
                let q = match enc {
                    Q1_0 => 2 * plane(&b[2..], j, 1, 1),
                    Q2_0 => plane(&b[2..], j, 1, 2),
                    _ => plane(b, j, 32, 2),
                };
                *y = d * (q - 1) as f32;
            }
        }
        TQ1_0 => {
            // Three strips of 5, 5 and 4 base-three digits per byte.
            for (j, y) in out.iter_mut().enumerate() {
                let (start, width, col) = match j {
                    0..160 => (0, 32, j),
                    160..240 => (32, 16, j - 160),
                    _ => (48, 4, j - 240),
                };
                let frac = b[start + col % width].wrapping_mul([1, 3, 9, 27, 81][col / width]);
                *y = h(52) * (f32::from(3 * u16::from(frac) / 256) - 1.);
            }
        }
        NVFP4 => {
            // Stored GGML weights have split nibbles within groups of 16,
            // unlike the runtime's adjacent-nibble attention cache.
            for (i, group) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                ensure!(b[i] < 127, "invalid unsigned NVFP4 scale");
                let d = 0.5 * e4m3(b[i]);
                for (j, y) in group.iter_mut().enumerate() {
                    *y = d * FP4_DOUBLE[plane(&b[4 + 8 * i..], j, 8, 4) as usize] as f32;
                }
            }
        }
        Q8_K => {
            // FP32 scale, 256 signed codes, then 16 auxiliary int16 sums.
            let d = f32::from_le_bytes(b[..4].try_into()?);
            for (y, &q) in out.iter_mut().zip(&b[4..260]) {
                *y = d * f32::from(q as i8);
            }
        }
        Q8_0 => {
            let d = h(0);
            for (v, &q) in out.iter_mut().zip(&b[2..]) {
                *v = d * (q as i8 as f32);
            }
        }
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | IQ4_NL | MXFP4 => {
            let d = if enc == MXFP4 {
                let e = u32::from(b[0]);
                f32::from_bits(if e < 2 { 0x200000 << e } else { (e - 1) << 23 })
            } else {
                h(0)
            };
            for (j, y) in out.iter_mut().enumerate() {
                let q = plane(&b[b.len() - 16..], j, 16, 4);
                let v = match enc {
                    IQ4_NL => NL[q as usize],
                    MXFP4 => FP4_DOUBLE[q as usize],
                    Q4_0 => q - 8,
                    Q5_0 => q + 16 * plane(&b[2..], j, 1, 1) - 16,
                    Q5_1 => q + 16 * plane(&b[4..], j, 1, 1),
                    _ => q,
                };
                *y = d * v as f32;
                if matches!(enc, Q4_1 | Q5_1) {
                    *y += h(2);
                }
            }
        }
        Q2_K => {
            for (j, y) in out.iter_mut().enumerate() {
                let s = b[j / 16];
                *y = h(80) * f32::from(s & 15) * plane(&b[16..], j, 32, 2) as f32
                    - h(82) * f32::from(s >> 4);
            }
        }
        Q3_K => {
            for (j, y) in out.iter_mut().enumerate() {
                let s = plane(&b[96..], j / 16, 8, 4) + 16 * plane(&b[104..], j / 16, 4, 2) - 32;
                let v = plane(&b[32..], j, 32, 2) + 4 * plane(b, j, 32, 1) - 4;
                *y = h(108) * (s * v) as f32;
            }
        }
        Q4_K | Q5_K => {
            let (d, m) = (h(0), h(2));
            let s = &b[4..16];
            for (g, group) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let (scale, min) = if g < 4 {
                    (s[g] & 63, s[g + 4] & 63)
                } else {
                    (
                        (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
                        (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
                    )
                };
                let a = d * f32::from(scale);
                let base = m * f32::from(min);
                for (k, y) in group.iter_mut().enumerate() {
                    let j = g * 32 + k;
                    let mut v = plane(&b[b.len() - 128..], j, 32, 4);
                    if enc == Q5_K {
                        v += 16 * plane(&b[16..], j, 32, 1);
                    }
                    *y = a * v as f32 - base;
                }
            }
        }
        Q6_K => {
            let d = h(208);
            for (j, y) in out.iter_mut().enumerate() {
                let q = plane(b, j, 64, 4) + 16 * plane(&b[128..], j, 32, 2) - 32;
                *y = d * (i32::from(b[192 + j / 16] as i8) * q) as f32;
            }
        }
        IQ4_XS => {
            let d = h(0);
            for (g, group) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let s = plane(&b[4..], g, 1, 4) + 16 * plane(&b[2..], g, 1, 2) - 32;
                for (k, y) in group.iter_mut().enumerate() {
                    *y = d * s as f32 * NL[plane(&b[8..], g * 32 + k, 16, 4) as usize] as f32;
                }
            }
        }
        _ => grid_block(enc, b, out),
    }
    Ok(())
}

fn even_parity(v: u8) -> u8 {
    let low = v & 127;
    low | (((low.count_ones() & 1) as u8) << 7)
}

fn grid_block(enc: Encoding, b: &[u8], out: &mut [f32]) {
    let d = if enc == IQ1_M {
        half(
            (0..4)
                .map(|i| u16::from(b[49 + i * 2] >> 4) << (4 * i))
                .sum(),
        )
    } else {
        half(word(b, 0))
    };
    for (i, lane) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (g, l) = (i / 4, i % 4);
        let packed = |p| {
            let v = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
            (even_parity((v >> (7 * l)) as u8), (v >> 28) as f32 + 0.5)
        };
        let nibble = |p, k| plane(&b[p..], k, 1, 4) as usize;
        let ix = |p| usize::from(b[p]);
        let (rows, signs, scale) = match enc {
            IQ2_XXS => {
                let (s, a) = packed(6 + 8 * g);
                ([IQ2XXS[ix(2 + 8 * g + l)], 0], s, a / 4.)
            }
            IQ2_XS => {
                let v = word(b, 2 + i * 2);
                (
                    [IQ2XS[usize::from(v & 511)], 0],
                    even_parity((v >> 9) as u8),
                    (nibble(66, i / 2) as f32 + 0.5) / 4.,
                )
            }
            IQ2_S => {
                let row = ix(2 + i) + 256 * ((ix(66 + g) >> (2 * l)) & 3);
                (
                    [IQ2S[row], 0],
                    b[34 + i],
                    (nibble(74, i / 2) as f32 + 0.5) / 4.,
                )
            }
            IQ3_XXS => {
                let (s, a) = packed(66 + 4 * g);
                ([IQ3XXS[ix(2 + 2 * i)], IQ3XXS[ix(3 + 2 * i)]], s, a / 2.)
            }
            IQ3_S => {
                let rows = std::array::from_fn(|k| {
                    IQ3S[ix(2 + 2 * i + k) + 256 * ((ix(66 + g) >> (2 * l + k)) & 1)]
                });
                (rows, b[74 + i], (1 + 2 * nibble(106, g)) as f32)
            }
            IQ1_M | IQ1_S => {
                let (row, negative, t) = if enc == IQ1_M {
                    let r = nibble(32, i);
                    let w = word(b, 48 + (i / 8) * 2);
                    (ix(i) + 256 * (r & 7), r >= 8, (w >> (3 * (i / 2 % 4))) & 7)
                } else {
                    let w = word(b, 34 + 2 * g);
                    (
                        ix(2 + i) + 256 * usize::from((w >> (3 * l)) & 7),
                        w >= 32768,
                        (w >> 12) & 7,
                    )
                };
                let shift = if negative { -0.125 } else { 0.125 };
                for (k, v) in lane.iter_mut().enumerate() {
                    let x = [0., 1., -1.][usize::from((IQ1S[row] >> (2 * k)) & 3)];
                    *v = d * f32::from(2 * t + 1) * (x + shift);
                }
                continue;
            }
            _ => unreachable!(),
        };
        for (k, v) in lane.iter_mut().enumerate() {
            let x = if matches!(enc, IQ3_XXS | IQ3_S) {
                let idx = usize::from((rows[k / 4] >> (4 * (k % 4))) & 15);
                if enc == IQ3_S {
                    2 * idx + 1
                } else {
                    [4, 12, 20, 28, 36, 44, 52, 62][idx]
                }
            } else {
                [8, 25, 43][usize::from((rows[0] >> (2 * k)) & 3)]
            };
            let mag = d * scale * x as f32;
            *v = if signs & (1 << k) != 0 { -mag } else { mag };
        }
    }
}

// Stage C reference. Search representable scales independently of HIP's
// FP8 conversion. Positive finite E4M3 includes the exponent-15 bin.
fn e4m3(code: u8) -> f32 {
    let frac = f32::from(code & 7);
    match code >> 3 {
        0 => frac / 512.,
        e => (1. + frac / 8.) * 2f32.powi(i32::from(e) - 7),
    }
}

fn nv_scale(peak: f32) -> u8 {
    if peak == 0. {
        return 0;
    }
    let x = peak * (1. / 6.);
    let (mut lo, mut hi) = (1u8, 126u8);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if e4m3(mid) < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo > 1 {
        let threshold = (e4m3(lo - 1) + e4m3(lo)) * 0.5;
        if x < threshold || (x == threshold && lo % 2 == 1) {
            return lo - 1;
        }
    }
    lo
}

/// Quantize a 256-element head and expand it in place for scalar attention.
/// A fixed global factor of one keeps each append independent of future rows.
pub fn roundtrip_nvfp4(x: &mut [f32; 256]) -> Result<[u8; 144]> {
    const E2M1: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    ensure!(x.iter().all(|v| v.is_finite()), "invalid NVFP4 input");
    let mut bytes = [0u8; 144];
    for (j, group) in x.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let peak = group.iter().map(|x| x.abs()).fold(0., f32::max);
        bytes[j] = nv_scale(peak);
        let d = e4m3(bytes[j]);
        for (i, v) in group.iter_mut().enumerate() {
            let mut best = 0;
            let mut distance = f64::INFINITY;
            for (code, &mag) in E2M1.iter().enumerate() {
                let error = (f64::from(v.abs()) - f64::from(mag * d)).abs();
                if error < distance || (error == distance && code % 2 == 0) {
                    distance = error;
                    best = code;
                }
            }
            if *v == 0. {
                best = 0;
            } else if v.abs() >= 6. * d {
                best = 7;
            }
            let negative = *v < 0. && best != 0;
            let code = best as u8 | (u8::from(negative) << 3);
            bytes[16 + 8 * j + i / 2] |= code << (4 * (i % 2));
            *v = E2M1[best] * if negative { -d } else { d };
        }
    }
    Ok(bytes)
}

#[test]
fn nvfp4_subnormals_ties_and_limits() -> Result<()> {
    for code in 0..=126 {
        assert_eq!(nv_scale(6. * e4m3(code)), code);
    }
    for lower in 1..126 {
        assert_eq!(
            nv_scale(3. * (e4m3(lower) + e4m3(lower + 1))),
            lower + (lower % 2)
        );
    }
    let mut x = [0.; 256];
    x[..10].copy_from_slice(&[0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5., -6., 0., -0.]);
    x[16] = f32::MAX;
    x[32] = 0.001;
    let bytes = roundtrip_nvfp4(&mut x)?;
    assert_eq!(&bytes[..4], &[56, 126, 1, 0]);
    assert_eq!(&bytes[16..21], &[0xa0, 0xc2, 0xe4, 0xf6, 0]);
    assert_eq!(&x[..8], &[0., -1., 1., -2., 2., -4., 4., -6.]);
    assert_eq!(x[16], 2688.);
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        x[0] = bad;
        assert!(roundtrip_nvfp4(&mut x).is_err());
    }
    Ok(())
}

/// Stage B value storage oracle. Return the exact encoded row and leave
/// the expanded samples in x for scalar attention diagnostics.
pub fn roundtrip_q4(x: &mut [f32]) -> Result<Vec<u8>> {
    ensure!(x.len().is_multiple_of(32), "incomplete Q4 group");
    let mut encoded = Vec::with_capacity(x.len() / 32 * 18);
    for group in x.as_chunks_mut::<32>().0 {
        let max = group.iter().map(|x| x.abs()).fold(0., f32::max);
        let scale = half::f16::from_f32(max / 7.);
        ensure!(
            scale.is_finite() && group.iter().all(|v| v.is_finite()),
            "invalid Q4 input"
        );
        encoded.extend(scale.to_le_bytes());
        let d = scale.to_f32();
        let mut codes = [0u8; 32];
        for (v, code) in group.iter_mut().zip(&mut codes) {
            let q = if d == 0. {
                0.
            } else {
                (*v / d).round_ties_even().clamp(-7., 7.)
            };
            *code = (q + 8.) as u8;
            *v = q * d;
        }
        for i in 0..16 {
            encoded.push(codes[i] | codes[i + 16] << 4);
        }
    }
    Ok(encoded)
}

#[test]
fn q4_group_order_rounding_and_invalid_inputs() -> Result<()> {
    let mut x = [0.; 64];
    x[..4].copy_from_slice(&[-7., 3.5, -2.5, -0.5]);
    x[16..20].copy_from_slice(&[7., -3.5, 2.5, 0.5]);
    let bytes = roundtrip_q4(&mut x)?;
    assert_eq!(&bytes[..6], &[0, 0x3c, 0xf1, 0x4c, 0xa6, 0x88]);
    assert_eq!(&x[..4], &[-7., 4., -2., 0.]);
    assert_eq!(&bytes[18..20], &[0, 0]);
    assert_eq!(&bytes[20..], &[0x88; 16]);
    assert!(roundtrip_q4(&mut x[..31]).is_err());
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        x[31] = v;
        assert!(roundtrip_q4(&mut x).is_err());
    }
    Ok(())
}
