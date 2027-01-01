//! Construct encoded fixtures from known values, independently of the reader.
use spud_format::layout::Encoding::{self, *};
use spud_reference::{Gemv, Scalar, quant::block};

fn decoded(enc: Encoding, b: &[u8]) -> Vec<f32> {
    let mut out = vec![f32::NAN; enc.block().0];
    block(enc, b, &mut out).unwrap();
    out
}

#[test]
fn floating_point_and_bad_lengths() {
    for (bits, value) in [
        (0x8000u16, -0f32),
        (1, 2f32.powi(-24)),
        (0x7bff, 65504.),
        (0xbc00, -1.),
        (0x7c00, f32::INFINITY),
    ] {
        assert_eq!(
            decoded(F16, &bits.to_le_bytes())[0].to_bits(),
            value.to_bits()
        );
    }
    assert!(decoded(F16, &[1, 0x7c])[0].is_nan());
    assert_eq!(decoded(BF16, &[0xc0, 0xbf]), [-1.5]);
    assert_eq!(decoded(F32, &[0, 0, 0x20, 0x40]), [2.5]);
    assert!(block(Q8_0, &[0; 33], &mut [0.; 32]).is_err());
    assert!(block(IQ4_XS, &[0; 136], &mut [0.; 255]).is_err());
}

#[test]
fn low_bit_scales_strips_and_signs() {
    let mut wide = [0xff; 292];
    wide[..4].copy_from_slice(&(-0.125f32).to_le_bytes());
    for (i, v) in wide[4..260].iter_mut().enumerate() {
        *v = i as u8;
    }
    let expected: Vec<_> = (0..=255u8).map(|i| -0.125 * f32::from(i as i8)).collect();
    assert_eq!(decoded(Q8_K, &wide), expected);
    let mut b = [0xe4; 18];
    b[..2].copy_from_slice(&[0, 0x38]);
    assert_eq!(
        decoded(Q1_0, &b),
        [-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5].repeat(16)
    );
    assert_eq!(decoded(Q2_0, &b), [-0.5, 0., 0.5, 1.].repeat(16));
    let mut b = [0xe4; 66];
    b[32..64].fill(0x1b);
    b[64..].copy_from_slice(&[0, 0x3c]);
    for (i, group) in decoded(TQ2_0, &b).as_chunks::<32>().0.iter().enumerate() {
        assert_eq!(group, &[[-1., 0., 1., 2., 2., 1., 0., -1.][i]; 32]);
    }
    let mut b = [0; 54];
    b[52..].copy_from_slice(&[0, 0x3c]);
    for (start, width, digits) in [(0, 32, 5), (32, 16, 5), (48, 4, 4)] {
        for code in 0..3usize.pow(digits) {
            b[start..start + width].fill((code * 256).div_ceil(3usize.pow(digits)) as u8);
            let v = decoded(TQ1_0, &b);
            for digit in 0..digits {
                let i = start * 5 + digit as usize * width;
                let expected = (code / 3usize.pow(digits - 1 - digit) % 3) as f32 - 1.;
                assert!(v[i..i + width].iter().all(|&x| x == expected));
            }
        }
    }
    let mut b = [0xf1; 36];
    b[..4].copy_from_slice(&[0, 1, 56, 126]);
    for (group, scale) in
        decoded(NVFP4, &b)
            .as_chunks::<16>()
            .0
            .iter()
            .zip([0., 1. / 512., 1., 448.])
    {
        assert_eq!(&group[..8], &[0.5 * scale; 8]);
        assert_eq!(&group[8..], &[-6. * scale; 8]);
    }
    b[1] = 127;
    assert!(block(NVFP4, &b, &mut [0.; 64]).is_err());
}

#[test]
fn conventional_blocks_and_nonlinear_levels() {
    for enc in [Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4] {
        let mut b = if enc == MXFP4 {
            vec![127]
        } else {
            vec![0, 0x38]
        }; // half scale
        if matches!(enc, Q4_1 | Q5_1) {
            b.extend([0, 0xbc]);
        }
        if matches!(enc, Q5_0 | Q5_1) {
            b.extend([0x55, 0xaa, 0xff, 0]);
        }
        b.extend((0..16).map(|i| i + 16 * (15 - i)));
        let values = decoded(enc, &b);
        for (i, &v) in values.iter().enumerate() {
            let q = if i < 16 { i } else { 31 - i };
            let hi = if matches!(i, 0 | 2 | 4 | 6 | 9 | 11 | 13 | 15 | 16..=23) {
                16
            } else {
                0
            };
            let twice = match enc {
                Q4_0 => q as i32 - 8,
                Q4_1 => q as i32 - 2,
                Q5_0 => q as i32 + hi - 16,
                Q5_1 => q as i32 + hi - 2,
                MXFP4 => [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12][q],
                _ => [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ][q],
            };
            assert_eq!(v, twice as f32 / 2., "{enc:?} {i}");
        }
    }
    let mut mx = [0x11; 17];
    for (e, expected) in [
        (0, 0x200000u32),
        (1, 0x400000),
        (2, 0x800000),
        (255, 0x7f000000),
    ] {
        mx[0] = e;
        assert_eq!(decoded(MXFP4, &mx)[0].to_bits(), expected);
    }
}

#[test]
fn signed_dot_across_a_partial_tile() {
    let mut b = vec![];
    for i in 0..35 {
        b.extend([0, 0x38]);
        b.extend([i, 128, 127]);
        b.extend([0; 29]);
    }
    let mut out = [0.; 35];
    Scalar.gemv(Q8_0, &b, &[1.; 32], &mut out).unwrap();
    for (i, v) in out.into_iter().enumerate() {
        assert_eq!(v, (i as f32 - 1.) / 2.);
    }
}

#[test]
fn two_and_three_bit_planes() {
    let mut q2 = [0; 84];
    let mut q3 = [0; 110];
    q2[80..].copy_from_slice(&[0, 0x3c, 0, 0x40]);
    q3[109] = 0x3c;
    for g in 0..16 {
        q2[g] = (g + 16 * (15 - g)) as u8;
        let scale = g * 4 + 2;
        q3[96 + g % 8] |= ((scale % 16) << (4 * (g / 8))) as u8;
        q3[104 + g % 4] |= ((scale / 16) << (2 * (g / 4))) as u8;
    }
    for i in 0..256 {
        let n = (i + 3 * (i / 32)) % 8;
        let p = i / 128 * 32 + i % 32;
        let pair = ((n % 4) << (2 * (i / 32 % 4))) as u8;
        q2[16 + p] |= pair;
        q3[32 + p] |= pair;
        q3[i % 32] |= ((n / 4) << (i / 32)) as u8;
    }
    let (a, b) = (decoded(Q2_K, &q2), decoded(Q3_K, &q3));
    for i in 0..256 {
        let g = (i / 16) as i32;
        let v = ((i + 3 * (i / 32)) % 8) as i32;
        assert_eq!(a[i], (g * (v % 4) - 2 * (15 - g)) as f32);
        assert_eq!(b[i], ((4 * g - 30) * (v - 4)) as f32);
    }
}

#[test]
fn mixed_expert_scales_minima_and_high_bits() {
    for enc in [Q4_K, Q5_K, IQ4_XS, Q6_K] {
        let mut b = vec![0; enc.block().1];
        let mut expected = vec![];
        if enc == Q6_K {
            b[209] = 0x38;
        } else {
            b[1] = 0x38;
        }
        if matches!(enc, Q4_K | Q5_K) {
            b[3] = 0x40;
        }
        for g in 0..8 {
            let a = (g * 9) as u8;
            let m = 63 - a;
            if matches!(enc, Q4_K | Q5_K) {
                if g < 4 {
                    b[4 + g] = a;
                    b[8 + g] = m;
                } else {
                    b[g] |= (a >> 4) << 6;
                    b[g + 4] |= (m >> 4) << 6;
                    b[8 + g] = (a & 15) | (m << 4);
                }
            } else if enc == IQ4_XS {
                b[2 + g / 4] |= (a >> 4) << (2 * (g % 4));
                b[4 + g / 2] |= (a & 15) << (4 * (g % 2));
            }
            for k in 0..32 {
                let j = g * 32 + k;
                let q = (k + g * 5) % 64;
                let low = (q % 16) as u8;
                let twice = match enc {
                    Q6_K => {
                        let s = (j / 16 * 16) as i32 - 123;
                        b[192 + j / 16] = s as u8;
                        b[j / 128 * 64 + j % 64] |= low << (4 * (j / 64 % 2));
                        b[128 + j / 128 * 32 + k] |= ((q / 16) as u8) << (2 * (g % 4));
                        s * (q as i32 - 32)
                    }
                    IQ4_XS => {
                        b[8 + 16 * g + k % 16] |= low << (4 * (k / 16));
                        let levels = [
                            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89,
                            113,
                        ];
                        (i32::from(a) - 32) * levels[q % 16]
                    }
                    _ => {
                        let bits = if enc == Q5_K { 5 } else { 4 };
                        if bits == 5 {
                            b[16 + k] |= (((q >> 4) & 1) as u8) << g;
                        }
                        b[16 + (bits - 4) * 32 + 32 * (g / 2) + k] |= low << (4 * (g % 2));
                        i32::from(a) * (q % (1 << bits)) as i32 - 4 * i32::from(m)
                    }
                };
                expected.push(twice as f32 / 2.);
            }
        }
        assert_eq!(decoded(enc, &b), expected, "{enc:?}");
    }
}

// Visit every normative codebook row in order, varying lane signs and local
// scales. Expected FNV-1a checksums were calculated directly from the ONNX
// table symbols and the chosen factors, without packing or reading a block.
// Feed one signed integer (output * 8) per sample, exact for these fixtures.
#[test]
fn every_grid_row() {
    for (enc, blocks, expected) in [
        (IQ2_XXS, 8, 0x0c3c73de),
        (IQ2_XS, 16, 0x503f938f),
        (IQ2_S, 32, 0x57c5e7bc),
        (IQ3_XXS, 4, 0x30c6b535),
        (IQ3_S, 8, 0x312c1e25),
        (IQ1_S, 64, 0x18527c1d),
        (IQ1_M, 64, 0x0a0ed90d),
    ] {
        let mut hash = 2166136261u32;
        for step in 0..blocks {
            let mut b = vec![0; enc.block().1];
            if enc == IQ1_M {
                b[53] = 0xc0;
                b[55] = 0x30;
            } else {
                b[1] = 0x3c;
            }
            for g in 0..8 {
                let mut parity = (g as u32) << 28;
                let mut high = ((g as u16) << 12) | (((g % 2) as u16) << 15);
                for l in 0..4 {
                    let i = g * 4 + l;
                    let row = step * 32 + i;
                    let sign = (g * 71 + l * 29 + 1) as u8;
                    parity |= u32::from(sign & 127) << (7 * l);
                    match enc {
                        IQ2_XXS => b[2 + 8 * g + l] = row as u8,
                        IQ2_XS | IQ2_S => {
                            let s = (2 * g + 16 * (2 * g + 1)) as u8;
                            if enc == IQ2_XS {
                                let v = row as u16 | (u16::from(sign & 127) << 9);
                                b[2 + i * 2..4 + i * 2].copy_from_slice(&v.to_le_bytes());
                                b[66 + g] = s;
                            } else {
                                b[2 + i] = row as u8;
                                b[34 + i] = sign;
                                b[66 + g] |= (step as u8 / 8) << (2 * l);
                                b[74 + g] = s;
                            }
                        }
                        IQ3_XXS | IQ3_S => {
                            b[2 + 2 * i] = (2 * row) as u8;
                            b[3 + 2 * i] = (2 * row + 1) as u8;
                            if enc == IQ3_S {
                                b[66 + g] = if step >= 4 { 255 } else { 0 };
                                b[74 + i] = sign;
                                b[106 + g / 2] |= (g as u8) << (4 * (g % 2));
                            }
                        }
                        IQ1_S => {
                            b[2 + i] = row as u8;
                            high |= ((row / 256) as u16) << (3 * l);
                        }
                        IQ1_M => {
                            b[i] = row as u8;
                            b[32 + i / 2] |= ((row / 256 + 8 * (i % 2)) as u8) << (4 * (i % 2));
                            let local = ((i / 2 % 8) as u16) << (3 * (i / 2 % 4));
                            b[48 + i / 8 * 2] |= local as u8;
                            b[49 + i / 8 * 2] |= (local >> 8) as u8;
                        }
                        _ => unreachable!(),
                    }
                }
                match enc {
                    IQ2_XXS => b[6 + g * 8..10 + g * 8].copy_from_slice(&parity.to_le_bytes()),
                    IQ3_XXS => b[66 + g * 4..70 + g * 4].copy_from_slice(&parity.to_le_bytes()),
                    IQ1_S => b[34 + g * 2..36 + g * 2].copy_from_slice(&high.to_le_bytes()),
                    _ => (),
                }
            }
            for x in decoded(enc, &b) {
                assert_eq!((x * 8.).fract(), 0.);
                hash = (hash ^ (x * 8.) as i32 as u32).wrapping_mul(16777619);
            }
        }
        assert_eq!(hash, expected, "{enc:?}");
    }
}
