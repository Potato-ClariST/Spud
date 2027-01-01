use super::*;
use crate::plan::tiers::Experts;
use crate::resident::gpu::HostWeights;
use Encoding::*;
#[cfg(not(feature = "matrix-trial"))]
pub(in crate::resident) const FORMATS: [Encoding; 25] = [
    F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_K, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M,
    IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4,
];
#[cfg(feature = "matrix-trial")]
pub(in crate::resident) const FORMATS: [Encoding; 29] = [
    F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_K, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M,
    IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4, Q1_0, Q2_0, TQ1_0, TQ2_0,
];

/// Finite blocks with varied codes, and their decoded values.
pub(in crate::resident) fn fixture(
    enc: Encoding,
    k: usize,
    n: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    seeded(enc, k, n, 47)
}
/// `fixture` with other codes, for matrices that a test must tell apart.
pub(in crate::resident) fn seeded(
    enc: Encoding,
    k: usize,
    n: usize,
    mut seed: u32,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let (block, size) = enc.block();
    let mut raw = vec![0; size * k * n / block];
    let mut w = vec![0.; k * n];
    for (b, row) in raw.chunks_exact_mut(size).zip(w.chunks_exact_mut(block)) {
        for a in b.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *a = (seed >> 24) as u8;
        }
        let v = (i32::from(b[0]) - 128) as f32 / 128.;
        let half = half::f16::from_f32(0.03125).to_le_bytes();
        match enc {
            F32 => b.copy_from_slice(&v.to_le_bytes()),
            F16 => b.copy_from_slice(&half::f16::from_f32(v).to_le_bytes()),
            BF16 => b.copy_from_slice(&half::bf16::from_f32(v).to_le_bytes()),
            // Unit-sized codes need a larger scale than the IQ tables to
            // keep the squared expert activations away from FP16 underflow.
            Q1_0 | Q2_0 => b[..2].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes()),
            TQ1_0 | TQ2_0 => {
                b[size - 2..].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes())
            }
            MXFP4 => b[0] = 125,
            // Positive E4M3 scales around 1/16. Codes above 126 are invalid.
            NVFP4 => b[..4].copy_from_slice(&[24, 25, 27, 30]),
            IQ1_M => {
                let bits = u16::from_le_bytes(half);
                for i in 0..4 {
                    let high = &mut b[49 + 2 * i];
                    *high = (*high & 15) | ((((bits >> (4 * i)) & 15) as u8) << 4);
                }
            }
            Q8_K => b[..4].copy_from_slice(&0.03125f32.to_le_bytes()),
            Q2_K => {
                b[80..82].copy_from_slice(&half);
                b[82..].copy_from_slice(&half);
            }
            Q3_K | Q6_K => b[size - 2..].copy_from_slice(&half),
            _ => {
                b[..2].copy_from_slice(&half);
                if matches!(enc, Q4_1 | Q5_1 | Q4_K | Q5_K) {
                    b[2..4].copy_from_slice(&half);
                }
            }
        }
        spud_reference::quant::block(enc, b, row)?;
    }
    Ok((raw, w))
}
#[test]
fn scalar_blocks_and_shapes() -> Result<()> {
    let mut kinds = std::collections::BTreeSet::new();
    for enc in FORMATS {
        let (b, w) = fixture(enc, 256, 3)?;
        ensure!(kinds.insert(dense_type(enc).unwrap()));
        ensure!(w.iter().all(|a| a.is_finite()) && w.iter().any(|&x| x != 0.));
        ensure!(b.len() as u64 == enc.bytes(&[256, 3])?);
        ensure!(enc.bytes(&[0, 3]).is_err());
        if enc.block().0 > 1 {
            ensure!(enc.bytes(&[255, 3]).is_err());
        }
    }
    // The type IDs index the GPU decoders without gaps.
    ensure!(kinds.into_iter().eq(0..FORMATS.len() as u32));
    Ok(())
}

#[test]
#[cfg(feature = "matrix-trial")]
fn low_bit_fixtures_keep_scales_and_digit_order() -> Result<()> {
    for (id, enc) in [(25, Q1_0), (26, Q2_0), (27, TQ1_0), (28, TQ2_0)] {
        assert_eq!(FORMATS[id], enc);
        assert_eq!(dense_type(enc), Some(id as u32));
        let (raw, decoded) = seeded(enc, 768, 2, 103)?;
        let (n, size) = enc.block();
        for (block, row) in raw.chunks_exact(size).zip(decoded.chunks_exact(n)) {
            let (scale, codes) = match enc {
                TQ1_0 => (&block[52..], &block[..52]),
                TQ2_0 => (&block[64..], &block[..64]),
                _ => (&block[..2], &block[2..]),
            };
            assert_eq!(scale, half::f16::from_f32(0.25).to_le_bytes());
            for (i, &value) in row.iter().enumerate() {
                let code = match enc {
                    Q1_0 => 2 * ((codes[i / 8] >> (i % 8)) & 1),
                    Q2_0 => (codes[i / 4] >> (2 * (i % 4))) & 3,
                    TQ2_0 => (codes[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3,
                    TQ1_0 => {
                        // Decode the fraction in base three independently
                        // of the wrapping products used by quant::block.
                        let (byte, digit) = match i {
                            0..160 => (i % 32, i / 32),
                            160..240 => (32 + i % 16, (i - 160) / 16),
                            _ => (48 + i % 4, (i - 240) / 4),
                        };
                        (u32::from(codes[byte]) * 3u32.pow(digit as u32 + 1) / 256 % 3) as u8
                    }
                    _ => unreachable!(),
                };
                assert_eq!(value, (f32::from(code) - 1.) * 0.25, "{enc:?} value {i}");
            }
        }
    }
    Ok(())
}

fn reference(enc: Encoding, raw: &[u8], w: &[f32], x: &[f32], vector: bool) -> f32 {
    let mut sum = 0.;
    for (j, (a, b)) in w.chunks(32).zip(x.chunks(32)).enumerate() {
        let dot = a
            .iter()
            .zip(b)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>();
        // IQ vector dots truncate integer subtotals before multiplying by d.
        sum += if vector && matches!(enc, IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS) {
            let off = j / 8 * enc.block().1;
            let d = f64::from(half::f16::from_le_bytes([raw[off], raw[off + 1]]));
            if enc == IQ2_XXS {
                (dot / d).trunc() * d
            } else {
                let den = if enc == IQ3_XXS { 2. } else { 4. };
                let half = dot / d * den;
                let correction = if enc == IQ3_XXS {
                    half / (f64::from(raw[off + 69 + (j % 8) * 4] >> 4) + 0.5)
                } else {
                    a.chunks(16)
                        .zip(b.chunks(16))
                        .enumerate()
                        .map(|(i, (l, r))| {
                            let scale = raw[off + if enc == IQ2_S { 74 } else { 66 } + j % 8]
                                >> (4 * i)
                                & 15;
                            l.iter()
                                .zip(r)
                                .map(|(&u, &v)| f64::from(u) * f64::from(v))
                                .sum::<f64>()
                                * den
                                / d
                                / (f64::from(scale) + 0.5)
                        })
                        .sum::<f64>()
                };
                ((half - correction * 0.5 + (correction * 0.5).trunc()) / den).trunc() * d
            }
        } else {
            dot
        };
    }
    sum as f32
}
#[test]
#[ignore = "requires gfx1201"]
fn all_formats_and_tiers() -> Result<()> {
    let mut gpu = Gpu::open_dense()?;
    let mut failures = vec![];
    for enc in FORMATS {
        let k = 256;
        let (raw, w) = fixture(enc, k, 65)?;
        let data = gpu.alloc(raw.len())?;
        data.upload(&raw)?;
        let ids = gpu.alloc(12)?;
        ids.upload(&[64u32, 1, 65])?;
        let out = gpu.alloc(4 * 3 * k)?;
        let m = Matrix {
            data,
            k,
            n: 65,
            enc,
        };
        embed::lookup(&gpu, m, ids, out, 3)?;
        let observed = read(out, 3 * k)?;
        ensure!(
            observed[..k] == w[k * 64..]
                && observed[k..2 * k] == w[k..2 * k]
                && observed[2 * k..].iter().all(|a| a.is_nan()),
            "embed {enc:?}"
        );
        let x: Vec<f32> = (0..9 * k)
            .map(|i| {
                if i % 32 == 0 {
                    127.
                } else {
                    ((i * 17 + 3) % 109) as f32 - 54.
                }
            })
            .collect();
        let input = upload(&mut gpu, &x)?;
        let work = gpu.alloc((9 + 64) * k / 32 * 36)?;
        for (n, rows) in [(65, 1), (64, 9)] {
            let stride = raw.len() / 65;
            let slab = &raw[..n * stride];
            let mut mapped = HostWeights::new(slab.len().next_multiple_of(4), true)?;
            mapped[..slab.len()].copy_from_slice(slab);
            let experts = moe::ExpertsMatrix {
                tiers: Experts {
                    vram_experts: 1,
                    mapped_experts: 1,
                    pageable_experts: 1,
                },
                shape: Matrix { n, ..m },
                mapped: mapped.device(),
                pageable: slab,
                stage: gpu.alloc(slab.len())?,
            };
            let mut expected = vec![];
            for vec in x[..rows * k].chunks(k) {
                for (bytes, row) in slab.chunks(stride).zip(w.chunks(k)) {
                    expected.push(reference(enc, bytes, row, vec, rows == 1));
                }
            }
            ensure!(experts.resolve(3).is_err());
            for id in 0..3 {
                experts.project(&gpu, id, input, work, out, rows)?;
                let observed = read(out, rows * n)?;
                let e = crate::relative(&expected, &observed);
                if !e.is_finite() || e > 1e-5 {
                    failures.push((enc, rows, id, e));
                }
                if id == 0 {
                    eprintln!("{enc:?} rows={rows} relative={e:e}");
                }
            }
        }
    }
    ensure!(failures.is_empty(), "{failures:?}");
    Ok(())
}
// Every encoding through the matrix units: against FP64 on the decoded
// weights, at sizes with short last groups, next to the Q8_1 kernels.
#[test]
#[ignore = "requires gfx1201"]
fn half_prompts_cover_all_formats() -> Result<()> {
    let mut gpu = Gpu::open_dense()?;
    let (k, tokens) = (768, 1161);
    let mut seed = 9u32;
    let x: Vec<f32> = (0..tokens * k)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (seed >> 16) as f32 / 32768. - 1.;
            if i % 499 == 0 { v * 20. } else { v }
        })
        .collect();
    let input = upload(&mut gpu, &x)?;
    let work = gpu.alloc((tokens + 64) * k * 2)?;
    let mut failures = vec![];
    for enc in FORMATS {
        // 80 rows need the tail kernel, 65 clamp a last group to one row.
        for n in [320, 80, 65] {
            let (raw, w) = fixture(enc, k, n)?;
            let data = gpu.alloc(raw.len())?;
            data.upload(&raw)?;
            let out = gpu.alloc(4 * tokens * n)?;
            let m = Matrix { data, k, n, enc };
            for rows in [tokens, 512, 129, 128] {
                gpu.policy.prompt16 = true;
                out.clear()?;
                let a = linear::pack(&gpu, m, input, work, rows)?;
                linear::project(&gpu, m, a, out, rows)?;
                let got = read(out, rows * n)?;
                let (mut num, mut den, mut worst) = (0f64, 0f64, 0f64);
                for (t, vec) in x[..rows * k].chunks(k).enumerate() {
                    // A few matrix rows for every token, all of them over 16 tokens.
                    for r in (t % 16..n).step_by(16) {
                        let (mut want, mut size) = (0f64, 0f64);
                        for (&a, &b) in w[r * k..][..k].iter().zip(vec) {
                            let v = f64::from(a) * f64::from(b);
                            want += v;
                            size += v * v;
                        }
                        let miss = (f64::from(got[t * n + r]) - want).abs();
                        worst = worst.max(miss / size.sqrt());
                        num += miss * miss;
                        den += want * want;
                    }
                }
                let e = (num / den).sqrt();
                if !e.is_finite() || e > 2e-3 || !worst.is_finite() || worst > 2e-2 {
                    failures.push((enc, n, rows, e, worst));
                }
                if n == 320 && rows == tokens {
                    eprintln!("{enc:?} relative={e:.1e} worst={worst:.1e}");
                }
                if n == 80 && rows == 129 {
                    // A bad token spoils its own row and no other.
                    for bad in [f32::NAN, f32::INFINITY] {
                        input.floats(77 * k + 300, 1).upload(&[bad])?;
                        let a = linear::pack(&gpu, m, input, work, rows)?;
                        linear::project(&gpu, m, a, out, rows)?;
                        let spoiled = read(out, rows * n)?;
                        for (i, (a, b)) in got.iter().zip(&spoiled).enumerate() {
                            // An infinite sum becomes NaN, which no softmax can hide.
                            let fine = if i / n == 77 {
                                b.is_nan()
                            } else {
                                a.to_bits() == b.to_bits()
                            };
                            ensure!(fine, "{enc:?} and {bad} at {i}");
                        }
                    }
                    input.floats(77 * k + 300, 1).upload(&[x[77 * k + 300]])?;
                }
            }
        }
    }
    ensure!(failures.is_empty(), "{failures:?}");
    Ok(())
}

// Milliseconds of the Q8_1 and the FP16 products, for choosing between them.
#[test]
#[ignore = "requires gfx1201, prints timings"]
fn half_prompt_speed() -> Result<()> {
    let mut gpu = Gpu::open_dense()?;
    let shapes: &[(usize, usize)] = &[(3840, 15360), (15360, 3840), (4096, 2048)];
    let tokens = 1024;
    let (input, work) = (
        gpu.alloc(tokens * 15360 * 4)?,
        gpu.alloc((tokens + 64) * 15360 * 2)?,
    );
    input.clear()?;
    let out = gpu.alloc(tokens * 15360 * 4)?;
    let slab = gpu.alloc(3840 * 15360 * 4)?;
    for enc in FORMATS {
        let (raw, _) = fixture(enc, 3840, 64)?;
        for block in 0..15360 / 64 {
            slab.part(block * raw.len(), raw.len()).upload(&raw)?;
        }
        let mut line = format!("{enc:?}");
        for &(k, n) in shapes {
            let m = Matrix {
                data: slab.part(0, enc.bytes(&[k as u64, n as u64])? as usize),
                k,
                n,
                enc,
            };
            for rows in [512, 1024] {
                let mut ms = [[f64::INFINITY; 2]; 2];
                for (side, half) in [(0, false), (1, true)] {
                    gpu.policy.prompt16 = half;
                    for _ in 0..4 {
                        gpu.sync()?;
                        let t = std::time::Instant::now();
                        let a = linear::pack(&gpu, m, input, work, rows)?;
                        gpu.sync()?;
                        let packed = t.elapsed().as_secs_f64() * 1e3;
                        linear::project(&gpu, m, a, out, rows)?;
                        gpu.sync()?;
                        ms[side][0] = ms[side][0].min(packed);
                        ms[side][1] = ms[side][1].min(t.elapsed().as_secs_f64() * 1e3 - packed);
                    }
                }
                let rate = |t: f64| (k * n * rows) as f64 / 1e9 / t;
                line += &format!(
                    " | {k}->{n} x{rows}: {:.2}+{:.2} ({:.0}T) -> {:.2}+{:.2} ({:.0}T)",
                    ms[0][1],
                    ms[0][0],
                    rate(ms[0][1]),
                    ms[1][1],
                    ms[1][0],
                    rate(ms[1][1])
                );
            }
        }
        eprintln!("{line}");
    }
    Ok(())
}
