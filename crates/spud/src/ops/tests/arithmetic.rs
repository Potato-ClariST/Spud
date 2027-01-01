use super::*;
use act::Op;
use spud_format::PositionEncoding::*;

#[test]
#[ignore = "requires gfx1201"]
fn fixed_fp32_norm_matches_strided_rows() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    for (width, rows, step) in [(8192usize, 1usize, 0usize), (8192, 3, 0), (2048, 12, 2048)] {
        let stride = width + 13;
        let values: Vec<_> = (0..rows * stride)
            .map(|i| ((i * 193 % 1013) as f32 - 506.) * 0.013)
            .collect();
        let gains: Vec<_> = (0..width + 3 * step)
            .map(|i| (i * 7 % 23) as f32 * 0.117)
            .collect();
        let gain = upload(&mut g, &gains)?;
        let x = upload(&mut g, &values)?;
        let old = upload(&mut g, &values)?;
        launch!(
            &g,
            c"norm_rows",
            rows,
            256,
            x,
            gain,
            ptr(None),
            old,
            width as u32,
            stride as u32,
            step as u32,
            1e-6f32.to_bits(),
            0u32,
            2u32,
            ptr(None)
        );
        norm::fp32(&g, x, gain, x, rows, [width, stride, step])?;
        let [mut expected, mut actual] = [(); 2].map(|()| vec![0u32; values.len()]);
        old.read(&mut expected)?;
        x.read(&mut actual)?;
        assert!(actual == expected, "FP32 norm width {width}, rows {rows}");
    }
    Ok(())
}

fn rms(row: &[f32], center: bool, eps: f64) -> Vec<f64> {
    let n = row.len() as f64;
    let mean = if center {
        row.iter().map(|&a| f64::from(a)).sum::<f64>() / n
    } else {
        0.
    };
    let variance = row
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / n;
    row.iter()
        .map(|&x| (f64::from(x) - mean) / (variance + eps).sqrt())
        .collect()
}
fn values(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 13 % 127) as f32 - 59.) / 32.)
        .collect()
}
#[test]
fn norm_oracle() {
    assert_eq!(rms(&[2., 2.], true, 0.125), [0., 0.]);
    assert_eq!(rms(&[1., 1.], false, 3.), [0.5, 0.5]);
}
#[test]
#[ignore = "requires gfx1201"]
fn norms_rope_activations() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let k = 259;
    let input = values(k * 3);
    let x = upload(&mut g, &input)?;
    let gain = upload(&mut g, &input[..k])?;
    let output = g.alloc(input.len() * 4)?;
    let eps = 0.002f32;
    for layer in [false, true] {
        for offset in [0., 1.] {
            let norm = norm::Norm { eps, offset, layer };
            norm.apply(&g, k, 3, x, Some(gain), Some(x), output)?;
            let reference = input
                .chunks(k)
                .flat_map(|r| rms(r, layer, eps.into()))
                .enumerate()
                .map(|(i, v)| (v * f64::from(input[i % k] + offset) + f64::from(input[i])) as f32)
                .collect::<Vec<_>>();
            close(output, &reference)?;
            ensure!(
                norm::Norm {
                    eps: f32::NAN,
                    ..norm
                }
                .apply(&g, k, 3, x, None, None, x)
                .is_err()
            );
        }
    }
    for (i, op) in [
        Op::SwiGlu(x),
        Op::GeGlu(x),
        Op::Relu2Clamped(0.75),
        Op::Scale(-1.5, None),
        Op::LogitSoftcap(0.5, 2.),
    ]
    .into_iter()
    .enumerate()
    {
        output.upload(&input)?;
        act::apply(&g, output, input.len(), op)?;
        let expected = input
            .iter()
            .map(|&a| {
                let v = f64::from(a);
                (match i {
                    0 => v * v / (1. + (-v).exp()),
                    1 => {
                        v * v
                            * 0.5
                            * (1.
                                + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3)))
                                    .tanh())
                    }
                    2 => v.clamp(0., 0.75).powi(2),
                    3 => v * (-1.5),
                    _ => 2. * (v / 4.).tanh(),
                }) as f32
            })
            .collect::<Vec<_>>();
        close(output, &expected)?;
    }
    ensure!(act::apply(&g, output, 7, Op::Scale(f32::INFINITY, None)).is_err());
    for dim in [64, 128, 256, 512] {
        for rotary in [dim / 4, dim / 2, dim] {
            let layer = TransformerLayer {
                heads: 2,
                kv: 1,
                dim,
                rotary,
                base: 8192.,
                scale: 0.5,
                frequencies: true,
                tied_kv: false,
            };
            let v = values(6 * dim);
            let a = upload(&mut g, &v)?;
            let gains = upload(&mut g, &v[..dim])?;
            let freq = upload(&mut g, &vec![2.; dim / 2])?;
            for mode in [NoPe, AdjacentRope, NeoX, ProportionalNeoX] {
                a.upload(&v)?;
                let norm = norm::Norm {
                    eps,
                    offset: 1.,
                    layer: false,
                };
                let op = rope::Rope {
                    layer,
                    mode,
                    scale: 0.5,
                    norm: Some(norm),
                    freq: Some(freq),
                    table: None,
                };
                op.apply(&g, a, 2, 17, 3, Some(gains))?;
                if mode != NoPe {
                    // Tabulated angles give the same bits.
                    let direct = read(a, v.len())?;
                    let angles = g.alloc(rope::Rope::table_bytes(layer, 3))?;
                    op.tabulate(&g, angles, 17, 3)?;
                    a.upload(&v)?;
                    let table = Some(angles);
                    rope::Rope { table, ..op }.apply(&g, a, 2, 17, 3, Some(gains))?;
                    let shared = read(a, v.len())?;
                    assert!(
                        direct
                            .iter()
                            .zip(&shared)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                let mut expected = vec![];
                for (idx, r) in v.chunks(dim).enumerate() {
                    let mut y = rms(r, false, eps.into());
                    for (a, &b) in y.iter_mut().zip(&v) {
                        *a *= 1. + f64::from(b);
                    }
                    if mode != NoPe {
                        for i in 0..layer.rotary / 2 {
                            let (a, b, denom) = match mode {
                                AdjacentRope => (2 * i, 2 * i + 1, rotary),
                                NeoX => (i, i + rotary / 2, rotary),
                                ProportionalNeoX => (i, i + dim / 2, dim),
                                NoPe => unreachable!(),
                            };
                            let t = (17 + idx / 2) as f64
                                * 0.25
                                * 8192f64.powf(-2. * i as f64 / denom as f64);
                            let (s, c) = t.sin_cos();
                            (y[a], y[b]) = (y[a] * c - y[b] * s, y[a] * s + y[b] * c);
                        }
                    }
                    expected.extend(y.into_iter().map(|x| x as f32));
                }
                close(a, &expected)?;
                // With normalization disabled, inactive channels must remain bit exact.
                a.upload(&v)?;
                rope::Rope { norm: None, ..op }.apply(&g, a, 2, 17, 3, None)?;
                for (j, (actual, original)) in read(a, v.len())?.iter().zip(&v).enumerate() {
                    let lane = j % dim;
                    let active = match mode {
                        NoPe => false,
                        ProportionalNeoX => lane % (dim / 2) < rotary / 2,
                        _ => lane < rotary,
                    };
                    if !active {
                        assert_eq!(actual.to_bits(), original.to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201"]
fn fused_pack_planes() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let (k, n, rows) = (256, 64, 9);
    let make = |data: Span, enc| Matrix { data, enc, k, n };
    let m = make(g.alloc(k * n * 4)?, Encoding::Q8_0);
    let other = make(m.data, Encoding::Q4_0);
    let v = values(rows * k);
    let x = upload(&mut g, &v)?;
    let gain = upload(&mut g, &vec![1.; k])?;
    let w = g.alloc((rows + 64) * k / 32 * 36)?;
    let b = g.alloc(w.size())?;
    let cfg = norm::Norm {
        eps: 0.125,
        offset: 0.,
        layer: false,
    };
    let (one, two) = cfg.pack(&g, m, Some((other, b)), rows, x, gain, w)?;
    let check = |a: linear::Operand, ds: bool, input: &[f32]| -> Result<()> {
        let mut packed = vec![0u8; a.data.size()];
        a.data.read(&mut packed)?;
        for (j, s) in input.chunks(k).enumerate() {
            for (block, s) in s.chunks(32).enumerate() {
                let start = 144 * ((block / 4) * (rows + 64) + j);
                let p = &packed[start..];
                let peak = s.iter().fold(0f64, |a, &b| a.max(f64::from(b).abs()));
                let inv = (127. / peak) as f32;
                let scale = 1. / inv;
                let raw: Vec<_> = s.iter().map(|a| (a * inv).round() as i8).collect();
                let at = 16 + (block % 4) * 32;
                for (idx, &q) in raw.iter().enumerate() {
                    ensure!(
                        p[at + idx] as i8 == q,
                        "row {j}, block {block}, element {idx}, got {}, expected {q}, scaled {}",
                        p[at + idx] as i8,
                        s[idx] * inv
                    );
                }
                let off = 4 * (block % 4);
                if ds {
                    let sum = raw.iter().map(|&x| i32::from(x)).sum::<i32>();
                    ensure!(p[off..off + 2] == half::f16::from_f32(scale).to_le_bytes());
                    ensure!(
                        p[off + 2..off + 4]
                            == half::f16::from_f32(scale * sum as f32).to_le_bytes()
                    );
                } else {
                    let observed = f32::from_le_bytes(p[off..off + 4].try_into()?);
                    ensure!((observed - scale).abs() <= scale * 1e-5);
                }
            }
        }
        Ok(())
    };
    // Fused packing rounds variance, root and inverse to f32 before Q8.
    // A single late rounding can flip a code at the exact half-step.
    let expected = v
        .chunks(k)
        .flat_map(|r| {
            let sum = r.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>();
            let root = f64::from(sum as f32 / k as f32 + cfg.eps).sqrt() as f32;
            let inv = 1f32 / root;
            r.iter().map(move |&a| a * inv)
        })
        .collect::<Vec<_>>();
    check(one, false, &expected).context("RMS D4")?;
    check(two, true, &expected)?;
    for gelu in [false, true] {
        let packed = act::pack(&g, m, rows, x, x, w, gelu)?;
        let expected = v
            .iter()
            .map(|&a| {
                let v = f64::from(a);
                (if gelu {
                    v * v
                        * 0.5
                        * (1.
                            + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3)))
                                .tanh())
                } else {
                    v * v / (1. + (-v).exp())
                }) as f32
            })
            .collect::<Vec<_>>();
        check(packed, false, &expected).context("GLU D4")?;
    }
    Ok(())
}

// The fused FP16 operands against the separate norm or activation and pack.
#[test]
#[ignore = "requires gfx1201"]
fn half_prompts_fuse_norm_and_activation() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    g.policy.prompt16 = true;
    let (k, n, rows) = (2304, 64, 131);
    let data = g.alloc(k * n * 4)?;
    let m = Matrix {
        data,
        enc: Encoding::Q4_0,
        k,
        n,
    };
    let v: Vec<f32> = values(rows * k).iter().map(|v| v * 0.1).collect();
    let up: Vec<f32> = v.iter().rev().map(|v| v + 0.25).collect();
    let gains: Vec<f32> = (0..k).map(|i| 0.5 + i as f32 / k as f32).collect();
    let (x, up, gain) = (
        upload(&mut g, &v)?,
        upload(&mut g, &up)?,
        upload(&mut g, &gains)?,
    );
    let plain = g.alloc(rows * k * 4)?;
    let (a, b) = (g.alloc(rows * k * 2)?, g.alloc(rows * k * 2)?);
    let same = |a: Span, b: Span| -> Result<()> {
        let half = |s: Span| -> Result<Vec<f32>> {
            let mut words = vec![0u32; rows * k / 2];
            s.read(&mut words)?;
            Ok(words
                .iter()
                .flat_map(|w| [*w as u16, (w >> 16) as u16])
                .map(|v| half::f16::from_bits(v).to_f32())
                .collect())
        };
        let (a, b) = (half(a)?, half(b)?);
        ensure!(a.iter().any(|v| *v != 0.));
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            ensure!(
                (a - b).abs() <= 2e-3 * b.abs() + 1e-6,
                "value {i}: {a} and {b}"
            );
        }
        Ok(())
    };
    let cfg = norm::Norm {
        eps: 1e-5,
        offset: 0.5,
        layer: false,
    };
    cfg.pack(&g, m, None, rows, x, gain, a)?;
    cfg.apply(&g, k, rows, x, Some(gain), None, plain)?;
    linear::pack(&g, m, plain, b, rows)?;
    same(a, b).context("norm")?;
    for gelu in [false, true] {
        act::pack(&g, m, rows, x, up, a, gelu)?;
        plain.copy_from(x)?;
        let op = if gelu {
            act::Op::GeGlu(up)
        } else {
            act::Op::SwiGlu(up)
        };
        act::apply(&g, plain, rows * k, op)?;
        linear::pack(&g, m, plain, b, rows)?;
        same(a, b).with_context(|| format!("gelu={gelu}"))?;
    }
    // Float matrices read FP32 rows below 128 and with the earlier kernels,
    // which need no room in the smaller operand buffer.
    g.policy.prompt16 = false;
    let float = Matrix {
        data,
        enc: Encoding::F16,
        k,
        n,
    };
    let operand = g.alloc((rows + 64) * k / 32 * 36)?;
    act::pack(&g, float, rows, x, up, operand, false)?;
    Ok(())
}

/// Rows shorter than a group of 128 keep the order of the multiplications.
/// The first value sets a scale of 1/64 and the second lies just below 1.5.
#[test]
#[ignore = "requires gfx1201"]
fn short_glu_rows_round_like_long_ones() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    for k in [32usize, 96, 128, 256] {
        let (mut gate, mut up) = (vec![0f32; 2 * k], vec![0f32; 2 * k]);
        for row in 0..2 {
            (gate[row * k], up[row * k]) = (32., 127. / 2048.);
            (gate[row * k + 1], up[row * k + 1]) = (3., f32::from_bits(0x3c065f6c));
        }
        let (gate, up) = (upload(&mut g, &gate)?, upload(&mut g, &up)?);
        let out = g.alloc(2 * (k / 32) * 36)?;
        out.clear()?;
        linear::glu(&g, gate, up, [k; 2], 2, 0, linear::Glu::Swi, out)?;
        let mut blocks = vec![0u8; out.size()];
        out.read(&mut blocks)?;
        for (i, block) in blocks.chunks(36).enumerate() {
            let expected = if i % (k / 32) == 0 { [127, 1] } else { [0, 0] };
            ensure!(
                block[4..6] == expected,
                "k={k} block {i}: {:?}",
                &block[4..6]
            );
        }
    }
    Ok(())
}

// The sum starts from +0 in one rounding, so a first term halfway between zero
// and the smallest subnormal keeps its sign. A shared expert goes first.
#[test]
#[ignore = "requires gfx1201"]
fn expert_mixtures_round_once_per_term() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let tiny = f32::MIN_POSITIVE;
    let mut seed = 5u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    for top in [4usize, 8] {
        let n = 257;
        let mut weights: Vec<f32> = (0..top).map(|_| noise().abs()).collect();
        weights[0] = 2f32.powi(-24);
        let mut rows: Vec<f32> = (0..top * n).map(|_| noise()).collect();
        for j in 0..top {
            rows[j * n] = if j == 0 { -tiny } else { -0. };
        }
        let shared: Vec<f32> = (0..n).map(|_| noise()).collect();
        let gate = [0.75f32];
        let [w, x, s, y] = [&weights[..], &rows, &shared, &gate].map(|v| upload(&mut g, v));
        let (w, x, s, y) = (w?, x?, s?, y?);
        let out = g.alloc(n * 4)?;
        for with_shared in [false, true] {
            mix::Mix {
                rows: x,
                far: None,
                order: mix::Order::Router { pitch: top },
                weights: (w, top),
                shared: with_shared.then_some((s, n, y)),
                n,
                top,
            }
            .run(&g, 1, mix::Sink::Rows(out))?;
            let got = read(out, n)?;
            for i in 0..n {
                let (mut v, from) = if with_shared {
                    (shared[i].mul_add(gate[0], weights[0] * rows[i]), 1)
                } else {
                    (0., 0)
                };
                for j in from..top {
                    v = weights[j].mul_add(rows[j * n + i], v);
                }
                ensure!(
                    got[i].to_bits() == v.to_bits(),
                    "top={top} shared={with_shared} value {i}: {} for {v}",
                    got[i]
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201"]
fn row_kernels_check_their_shapes() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let x = upload(&mut g, &vec![127f32; 32 * 128])?;
    let owner = g.alloc(96 * 144)?;
    for (k, layout, bytes, fits) in [
        (32, linear::EVEN, 32 * 36, true),
        (32, linear::EVEN, 32 * 36 - 4, false),
        (32, linear::EVEN_STORED, 32 * 36, true),
        (32, linear::EVEN_STORED, 32 * 36 - 4, false),
        (32, 0, 32 * 36, true),
        (32, 0, 32 * 36 - 4, false),
        // The blocks of a transposed layout always span 128 values.
        (32, 1, 96 * 36, false),
        (128, 1, 96 * 144, true),
        (128, 1, 96 * 144 - 4, false),
        (128, 3, 96 * 144, true),
        (128, 4, 96 * 144, false),
        (33, 0, 96 * 144, false),
    ] {
        let out = owner.part(0, bytes);
        let packed = linear::blocks(&g, x, k, k, 32, layout, None, out);
        ensure!(
            packed.is_ok() == fits,
            "pack k={k} layout={layout} bytes={bytes}"
        );
        let glu = linear::glu(&g, x, x, [k; 2], 32, layout, linear::Glu::Fp32, out);
        // The gated activation has no blocks with ties to even.
        ensure!(
            glu.is_ok() == (fits && !matches!(layout, linear::EVEN | linear::EVEN_STORED)),
            "glu k={k} layout={layout} bytes={bytes}"
        );
    }
    // Routes do not excuse an input shorter than one row, and the rows of a
    // norm must not overlap, since each group writes one.
    let routes = g.alloc(4)?;
    routes.upload(&[0u32])?;
    for (floats, fits) in [(31, false), (32, true)] {
        let short = x.floats(0, floats);
        let packed = linear::blocks(&g, short, 32, 32, 1, 0, Some(routes), owner);
        ensure!(packed.is_ok() == fits, "routed input of {floats}");
    }
    let gain = upload(&mut g, &[1f32; 64])?;
    for (rows, stride, fits) in [(2, 31, false), (2, 32, true), (1, 0, true)] {
        let normed = norm::fp32(&g, x, gain, owner, rows, [32, stride, 32]);
        ensure!(normed.is_ok() == fits, "norm rows={rows} stride={stride}");
    }
    // A partial last wave counts in the sum of squares.
    for width in [33usize, 100, 128, 300] {
        let mut values = vec![0f32; width];
        (values[0], values[width - 1]) = (1., 1.);
        let x = upload(&mut g, &values)?;
        let gain = upload(&mut g, &vec![1f32; width])?;
        let out = g.alloc(width * 4)?;
        norm::fp32(&g, x, gain, out, 1, [width, width, 0])?;
        let expected = (2. / width as f32 + 1e-6).sqrt().recip();
        let got = read(out, width)?;
        ensure!(
            (got[0] - expected).abs() < 1e-5 && got[0] == got[width - 1],
            "width {width}: {}",
            got[0]
        );
    }
    Ok(())
}
