//! Prompt packing, tile offsets and MMQ arithmetic.
use super::*;

// Q8_0 MMQ accumulates one scaled 32-value integer dot at a time.
// Reproduce that order independently, including the near-cancellation
// at token 23 of the first row. The fixture has exact Q8_1 scale 1/128
// and positive normal Q8_0 half scales with high byte 0x24.
fn q8_mmq(raw: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0f32;
    for (b, values) in raw.as_chunks::<34>().0.iter().zip(x.as_chunks::<32>().0) {
        assert_eq!(b[1], 0x24);
        let scale = (1024. + f32::from(b[0])) / 65536.;
        let dot: i32 = b[2..]
            .iter()
            .zip(values)
            .map(|(&a, &v)| i32::from(a as i8) * (v * 128.) as i32)
            .sum();
        sum += dot as f32 * scale / 128.;
    }
    sum
}

// Q4_K/Q5_K MMQ stores (scale*d, min*dmin) as half2 in LDS.
// Recover the two coefficients with constant code blocks, then round
// the positive normal fixture values to 10 mantissa bits (nearest even).
fn affine_mmq(enc: Encoding, raw: &[u8], x: &[f32], out: &mut [f32]) -> Result<()> {
    use spud_reference::quant::block;
    let half = |v: f32| f32::from_bits((v.to_bits() + 4095 + ((v.to_bits() >> 13) & 1)) & !8191);
    let bytes = enc.block().1;
    for (row, dst) in raw.chunks_exact(bytes * x.len() / 256).zip(out) {
        let mut sum = 0f64;
        for (b, x) in row.chunks_exact(bytes).zip(x.as_chunks::<256>().0.iter()) {
            let mut codes = [0.; 256];
            let mut scales = [0.; 256];
            let mut mins = [0.; 256];
            let mut a = b.to_vec();
            a[0..4].copy_from_slice(&[0, 0x3c, 0, 0]);
            a[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
            block(enc, &a, &mut codes)?;
            a.copy_from_slice(b);
            a[16..].fill(0);
            block(enc, &a, &mut mins)?;
            a[2..4].fill(0);
            a[bytes - 128..].fill(0x11);
            block(enc, &a, &mut scales)?;
            for i in 0..256 {
                let w = half(scales[i]) * codes[i] - half(-mins[i]);
                sum += f64::from(w) * f64::from(x[i]);
            }
        }
        *dst = sum as f32;
    }
    Ok(())
}

#[test]
fn sorted_tile_offsets() -> Result<()> {
    let mut routes = vec![7; 17];
    routes.extend([9, 265, 521]);
    let meta = descriptors(&routes, 7, 3, 3, 16)?;
    assert_eq!(&meta[20..], &[0, 0, 16, 0, 16, 1, 2, 17, 3]);
    assert!(descriptors(&routes, 7, 2, 3, 16).is_err());
    assert!(descriptors(&routes, 7, 3, 2, 16).is_err());
    assert!(descriptors(&routes, 7, 3, 3, 96).is_err());
    #[cfg(not(feature = "replay"))]
    assert!(descriptors(&routes, 7, 3, 3, 128).is_err());
    #[cfg(feature = "replay")]
    {
        let wide = vec![7; 129];
        assert_eq!(
            &descriptors(&wide, 7, 1, 1, 128)?[129..],
            &[0, 0, 128, 0, 128, 1]
        );
    }
    for width in [32, 64] {
        assert_eq!(
            &descriptors(&routes, 7, 3, 3, width)?[20..],
            &[0, 0, 17, 2, 17, 3]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_full_prompt_pack_grid() -> Result<()> {
    let mut g = Gpu::open()?;
    let rows = 65536;
    // Two distinct route sources alternate on both sides of the grid split.
    // Match the exact D4 and DS4 bytes against a two-row reference.
    g.quant = Some(g.alloc((rows + 64) * 8 * 36)?);
    let x = g.alloc(2 * 256 * 4)?;
    x.upload(
        &(0..512)
            .map(|i| (i as f32 - 300.) / 17.)
            .collect::<Vec<_>>(),
    )?;
    let routes = g.alloc(rows * 4)?;
    routes.upload(&(0..rows).map(|i| ((i % 2) << 8) as u32).collect::<Vec<_>>())?;
    for layout in [1, 2] {
        let reference = pack(&g, x, 256, 256, 2, layout, None)?;
        let mut small = vec![0u8; 2 * 66 * 144];
        reference.read(&mut small)?;
        reference.clear()?;
        let q = pack(&g, x, 256, 256, rows, layout, Some(routes))?;
        let mut actual = vec![0u8; 2 * (rows + 64) * 144];
        q.read(&mut actual)?;
        for group in 0..2 {
            for i in 0..rows {
                let src = (group * 66 + i % 2) * 144;
                let dst = (group * (rows + 64) + i) * 144;
                assert_eq!(&actual[dst..dst + 144], &small[src..src + 144]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_shared_q8_prompt_repack_q8k() -> Result<()> {
    use crate::resident::profile::Profile;

    fn bytes(s: Span) -> Result<Vec<u8>> {
        let mut data = vec![0u8; s.size()];
        s.read(&mut data)?;
        Ok(data)
    }

    // Three small projections exercise the two different pack kernels.
    let (n, cols, rows) = (3, 2048, 512);
    let mut g = Gpu::open()?;
    let mut layer = Layer::default();
    let scratch = g.alloc(token_bytes(n))?;
    g.quant = Some(scratch);
    g.policy.shared_q8_prompt = true;
    let x = g.alloc(n * cols * 4)?;
    x.upload(
        &(0..n * cols)
            .map(|i| ((i * 53 + i / cols * 23) % 255) as f32 / 128. - 1.)
            .collect::<Vec<_>>(),
    )?;
    let y = g.alloc(3 * n * rows * 4)?;
    let mut group = Vec::new();
    for (id, (name, enc)) in [("k", Q8_0), ("v", Q8_0), ("other", Q8_K)]
        .into_iter()
        .enumerate()
    {
        let (block, size) = enc.block();
        let stride = cols * rows / block * size;
        let mut raw = vec![0u8; stride];
        for (i, b) in raw.chunks_exact_mut(size).enumerate() {
            let codes = if enc == Q8_K {
                b[..4].copy_from_slice(&0.03125f32.to_le_bytes());
                &mut b[4..260]
            } else {
                b[..2].copy_from_slice(&0x3400u16.to_le_bytes());
                &mut b[2..]
            };
            // Opposite pairs keep Q8_K's stored 16-value sums at zero.
            for (j, pair) in codes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let v = ((i * 29 + j * 7 + id * 47) % 127) as u8;
                pair.copy_from_slice(&[v, v.wrapping_neg()]);
            }
        }
        let data = g.alloc(stride)?;
        data.upload(&raw)?;
        layer.device.insert(
            name.into(),
            Matrix {
                label: name.into(),
                data,
                enc,
                kind: spud_format::capabilities::projection_kind(enc).unwrap(),
                blocks: Some(BlockKernel::Quant),
                cols,
                rows,
                stride,
            },
        );
        group.push((name, y.floats(id * n * rows, n * rows)));
    }

    // A valid smaller matrix with the wrong input width must reject the
    // entire group, even when the first two projections could share.
    let mut profile = Profile::new(false, None);
    profile.begin(false, n);
    g.diagnostics.profile = Some(profile.into());
    scratch.clear()?;
    y.clear()?;
    let m = layer.device.get_mut("other").unwrap();
    m.cols /= 2;
    m.stride /= 2;
    assert!(!layer.try_shared_q8_prompt(&g, x, n, &group)?);
    assert_eq!(g.diagnostics.profile.as_ref().unwrap().borrow().launches, 0);
    assert!(bytes(scratch)?.iter().chain(&bytes(y)?).all(|&b| b == 0));
    let m = layer.device.get_mut("other").unwrap();
    m.cols *= 2;
    m.stride *= 2;

    // The independent layout-0 pack must overwrite the Q8_0 workspace only
    // after both MMQs. Measure the expected final bytes in that order.
    for &(name, dst) in &group[..2] {
        layer.mm(&g, name, x, dst, n)?;
    }
    let shared = bytes(scratch)?;
    layer.mm(&g, group[2].0, x, group[2].1, n)?;
    let expected = bytes(y)?;
    let repacked = bytes(scratch)?;
    assert!(shared != repacked);
    assert_eq!(
        g.diagnostics.profile.take().unwrap().into_inner().launches,
        6
    );

    group.rotate_right(1);
    scratch.clear()?;
    y.clear()?;
    let mut profile = Profile::new(false, None);
    profile.begin(false, n);
    g.diagnostics.profile = Some(profile.into());
    assert!(layer.try_shared_q8_prompt(&g, x, n, &group)?);
    assert!(bytes(y)? == expected);
    assert!(bytes(scratch)? == repacked);
    let profile = g.diagnostics.profile.take().unwrap().into_inner();
    assert_eq!(profile.launches, 5);
    let data = serde_json::to_value(profile)?;
    let ops = &data["prefill"]["operators"]["input"];
    assert_eq!(ops["pack_reference"]["calls"], 1);
    assert_eq!(ops["pack_rows"]["calls"], 1);
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_ggml_matched_operands() -> Result<()> {
    let mut g = Gpu::open()?;
    g.quant = Some(g.alloc(10 << 20)?);
    for (enc, k, r, mv, mm, width) in [
        (IQ4_XS, 2048, 512, c"mmvq_iq4", c"mmq_iq4", 16),
        (IQ3_S, 2048, 512, c"mmvq_iq3", c"mmq_iq3", 16),
        (IQ3_S, 2048, 512, c"mmvq_iq3", c"mmq_iq3_64", 64),
        (Q4_K, 512, 2048, c"mmvq_q4", c"mmq_q4", 16),
        (Q4_K, 2048, 512, c"mmvq_q4", c"mmq_q4", 16),
        (Q5_K, 2048, 512, c"mmvq_q5", c"mmq_q5_16", 16),
        (Q5_K, 512, 2048, c"mmvq_q5", c"mmq_q5_16", 16),
        (Q6_K, 2048, 512, c"mmvq_q6", c"mmq_q6_16", 16),
        (Q8_0, 2048, 512, c"mmvq_q8", c"mmq_q8_16", 16),
        (Q8_K, 2048, 512, c"mmvq_q8k", c"prompt_q8k", 64),
        (Q8_K, 512, 2048, c"mmvq_q8k", c"prompt_q8k", 64),
        (Q6_K, 512, 2048, c"mmvq_q6", c"mmq_q6_16", 16),
        (Q5_K, 2048, 128, c"mmvq_q5", c"mmq_q5", 64),
        (Q6_K, 256, 128, c"mmvq_q6", c"mmq_q6", 64),
        (Q8_0, 512, 128, c"mmvq_q8", c"mmq_q8", 64),
        (Q8_0, 8192, 260, c"mmvq_q8", c"mmq_q8", 64),
    ] {
        let (elements, bytes) = enc.block();
        let mut raw = vec![0u8; 32 * k / elements * bytes];
        for (i, b) in raw.chunks_exact_mut(bytes).enumerate() {
            // Include the row separately. At K=8192 a Q8_0 row is
            // exactly 256 blocks, so using i alone repeats a single dot.
            let row = i / (k / elements);
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 83 + j * 41 + 31 + row * 47) as u8;
            }
            match enc {
                Q8_K => b[..4].copy_from_slice(&(-0.03125f32).to_le_bytes()),
                Q6_K => b[209] = 0x20,
                Q4_K | Q5_K => {
                    b[1] = 0x20;
                    b[3] = 0x28;
                }
                _ => b[1] = 0x24,
            }
        }
        let w = g.alloc(r * k / elements * bytes)?;
        w.upload(&raw.repeat(r.div_ceil(32))[..w.size()])?;
        let n = width + 3;
        let pitch = k + 4;
        // Exact Q8_1 scales and group sums, including zero groups.
        // This tests identical operands rather than FP32 input drift.
        let input: Vec<f32> = (0..pitch * n)
            .map(|i| {
                let t = i / pitch;
                let j = i % pitch;
                if (j / 32 + t).is_multiple_of(13) {
                    0.
                } else if j.is_multiple_of(32) {
                    127. / 128.
                } else {
                    ((j * 53 + t * 23) % 255) as f32 / 128. - 127. / 128.
                }
            })
            .collect();
        let x = g.alloc(input.len() * 4)?;
        x.upload(&input)?;
        let y = g.alloc(n * r * 4)?;
        if matches!(enc, Q8_0 | Q8_K | Q4_K | Q5_K | Q6_K) {
            // All verifier widths must match independent MMVQ rows, including
            // the last partial group and the 260-row HC projection.
            let window = match enc {
                Q8_K => c"window_q8k",
                Q8_0 => c"window_q8",
                Q4_K => c"window_q4",
                Q5_K => c"window_q5",
                _ => c"window_q6",
            };
            let q = pack(&g, x, pitch, k, 8, 0, None)?;
            let mut args = [
                w.into(),
                q.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(r)?.into(),
                crate::resident::gpu::Argument::U64(0),
                0u32.into(),
            ];
            g.grid(mv, "mmvq", [r / 4, 8], 128, &mut args)?;
            let mut expected = vec![0u32; 8 * r];
            y.read(&mut expected)?;
            for rows in 2usize..=8 {
                y.clear()?;
                args[5] = u32::try_from(rows)?.into();
                g.grid(
                    window,
                    "window",
                    [r / 4, rows.div_ceil(crate::resident::VERIFY_TILE)],
                    128,
                    &mut args[..6],
                )?;
                let mut got = vec![0u32; 8 * r];
                y.read(&mut got)?;
                assert_eq!(&got[..rows * r], &expected[..rows * r]);
                assert!(got[rows * r..].iter().all(|&v| v == 0));
                if matches!(rows, 3 | 4) {
                    let (fixed, threads) = match (enc, k) {
                        (Q6_K, 256) => (c"window_q6_hc_up", 64),
                        (Q6_K, 2048) => (c"window_q6_head", 128),
                        (Q5_K, 2048) => (c"window_q5_attn", 128),
                        _ => continue,
                    };
                    y.clear()?;
                    g.launch(
                        fixed,
                        r / 4,
                        threads,
                        &mut [
                            w.into(),
                            q.into(),
                            y.into(),
                            u32::try_from(r)?.into(),
                            u32::try_from(rows)?.into(),
                        ],
                    )?;
                    y.read(&mut got)?;
                    assert_eq!(&got[..rows * r], &expected[..rows * r]);
                    assert!(got[rows * r..].iter().all(|&v| v == 0));
                }
            }
        }
        for rows in [1, n] {
            let layout = if rows == 1 || enc == Q8_K {
                0
            } else if matches!(enc, Q4_K | Q5_K) {
                2
            } else {
                1
            };
            let q = pack(&g, x, pitch, k, rows, layout, None)?;
            if rows == 1 {
                g.launch(
                    mv,
                    r / 4,
                    128,
                    &mut [
                        w.into(),
                        q.into(),
                        y.into(),
                        u32::try_from(k)?.into(),
                        u32::try_from(r)?.into(),
                        crate::resident::gpu::Argument::U64(0),
                        0u32.into(),
                    ],
                )?;
            } else {
                g.grid(
                    mm,
                    "mmq",
                    [
                        r.div_ceil(if enc == Q8_K { 4 } else { 64 }),
                        rows.div_ceil(width),
                    ],
                    128,
                    &mut [
                        w.into(),
                        q.into(),
                        y.into(),
                        u32::try_from(k)?.into(),
                        u32::try_from(r)?.into(),
                        u32::try_from(rows)?.into(),
                        u32::try_from(rows + 64)?.into(),
                        crate::resident::gpu::Argument::Buffer(0),
                    ],
                )?;
            }
            let mut got = vec![0.; rows * r];
            y.read(&mut got)?;
            for (t, row) in got.chunks_exact(r).enumerate() {
                let mut expected = [0.; 32];
                Scalar.gemv(enc, &raw, &input[t * pitch..t * pitch + k], &mut expected)?;
                if layout == 2 {
                    affine_mmq(enc, &raw, &input[t * pitch..t * pitch + k], &mut expected)?;
                }
                if enc == Q8_0 && rows > 1 {
                    let matched = q8_mmq(&raw, &input[t * pitch..t * pitch + k]);
                    assert_eq!(matched.to_bits(), row[0].to_bits(), "Q8_0 token {t}");
                }
                let err = crate::relative(&expected.repeat(r.div_ceil(32))[..r], row);
                assert!(err <= 1e-5, "{enc:?}, {rows} rows, token {t}: {err}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_adaptive_expert_tails() -> Result<()> {
    run_expert_fixture(
        [1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 80, 96, 129],
        false,
    )
}

#[test]
#[ignore = "native gfx1201 MMQ benchmark, no model required"]
fn device_mmq_costs() -> Result<()> {
    // One streamed group of 16 experts, with both full tiles and short tails.
    run_expert_fixture(
        [
            15, 32, 53, 65, 82, 111, 128, 133, 150, 176, 192, 201, 216, 231, 248, 256,
        ],
        true,
    )
}

fn run_expert_fixture<const N: usize>(counts: [usize; N], bench: bool) -> Result<()> {
    use crate::resident::profile::Profile;
    use std::time::Instant;
    let mut g = Gpu::open()?;
    g.policy.wide_experts = true;
    let mut pairs = Vec::new();
    for (id, count) in counts.into_iter().enumerate() {
        pairs.extend((0..count).map(|i| (((i * 19 + id) % 256) << 8 | id) as u32));
    }
    let n = pairs.len();
    g.quant = Some(g.alloc(token_bytes(n))?);
    let x = g.alloc(256 * 2048 * 4)?;
    x.upload(
        &(0..256 * 2048)
            .map(|i| ((i * 37 % 113) as f32 - 56.) / 31.)
            .collect::<Vec<_>>(),
    )?;
    let work = g.alloc(n * 1032 * 4)?;
    let tokens = g.alloc(token_bytes(256))?;
    let meta = super::super::prompt::descriptors(&pairs, 0, N, 256, 64)?;
    let buffer = g.alloc(meta.len() * 4)?;
    buffer.upload(&meta)?;
    let table = Table {
        tails: [0; 2],
        pairs: buffer.floats(0, n),
        tiles: buffer.floats(n, meta.len() - n),
    };
    #[cfg(feature = "replay")]
    let reuse_table = {
        let meta = super::super::prompt::descriptors(&pairs, 0, N, 256, 128)?;
        let span = g.alloc((meta.len() - n) * 4)?;
        span.upload(&meta[n..])?;
        Table {
            tiles: span,
            ..table
        }
    };
    let mut tiles = meta[n..].as_chunks::<3>().0.to_vec();
    tiles.sort_by_key(|t| match t[2] {
        1..=16 => 0,
        17..=32 => 1,
        _ => 2,
    });
    let sorted = g.alloc(tiles.len() * 12)?;
    sorted.upload(tiles.as_flattened())?;
    let split_table = Table {
        tiles: sorted,
        tails: [
            tiles.iter().filter(|t| t[2] <= 16).count(),
            tiles.iter().filter(|t| (17..=32).contains(&t[2])).count(),
        ],
        ..table
    };
    let out = g.alloc(4 * (n * 2048 + 1))?;
    for (gate, down) in [(IQ4_XS, Q4_K), (Q4_K, Q5_K), (Q4_K, Q6_K), (Q5_K, Q6_K)] {
        #[cfg(feature = "replay")]
        if gate == IQ4_XS {
            // The replay-only 128-column variant handles K-quants.
            continue;
        }
        let layout = ExpertLayout::new(gate, gate, down)?;
        let mut matrices = Vec::new();
        for (j, enc) in [gate, gate, down].into_iter().enumerate() {
            let mut data = vec![0u8; expert_bytes(enc) * counts.len()];
            for (i, block) in data.chunks_exact_mut(enc.block().1).enumerate() {
                for (k, b) in block.iter_mut().enumerate() {
                    *b = (i * 47 + i / 4096 + j * 23 + k * 31) as u8;
                }
                if enc == IQ4_XS {
                    // IQ4 also multiplies by signed 6-bit scales and the
                    // nonlinear codebook. Keep the synthetic SwiGLU output
                    // within the Q4_K operand's half-precision sum range.
                    block[1] = 0x02;
                } else if enc == Q6_K {
                    block[209] = 0x20;
                } else {
                    block[1] = 0x20;
                    block[3] = 0x28;
                }
            }
            let w = g.alloc(data.len())?;
            w.upload(&data)?;
            matrices.push(w);
        }
        let weights = [matrices[0], matrices[1], matrices[2]];
        let packed = pack_tokens(&g, layout, x, tokens)?;
        let run = |g: &Gpu| {
            #[cfg(feature = "replay")]
            let table = if g.policy.reuse_mmq {
                reuse_table
            } else {
                table
            };
            experts_packed(
                g,
                layout,
                weights,
                (x, packed),
                work,
                out,
                Routes::Prepared(if g.policy.split_mmq {
                    split_table
                } else {
                    table
                }),
            )
        };
        let mut reference = Vec::new();
        let variants = [
            "fixed",
            "adaptive",
            "paired",
            "split",
            "indexed",
            "split-indexed",
            #[cfg(feature = "replay")]
            "reuse128",
        ];
        let select = |g: &mut Gpu, variant: &str| {
            g.policy.adaptive_mmq = variant == "adaptive";
            g.policy.paired_mmq = matches!(variant, "paired" | "reuse128");
            #[cfg(feature = "replay")]
            {
                g.policy.reuse_mmq = variant == "reuse128";
            }
            g.policy.split_mmq = variant.starts_with("split");
            g.policy.indexed_mmq = variant.ends_with("indexed");
        };
        for variant in variants {
            select(&mut g, variant);
            let mut y = vec![f32::NAN; n * 2048 + 1];
            out.upload(&y)?;
            work.clear()?;
            run(&g)?;
            out.read(&mut y)?;
            assert!(y.pop().unwrap().is_nan());
            assert!(
                y.iter().all(|v| v.is_finite()) && y.iter().any(|v| *v != 0.),
                "{variant} {layout:?}"
            );
            let mut gu = vec![0u32; n * 1024];
            work.floats(0, n * 1024).read(&mut gu)?;
            gu.extend(y.into_iter().map(f32::to_bits));
            if variant != "fixed" {
                assert!(gu == reference, "{variant} MMQ changed {layout:?}");
            } else {
                reference = gu;
            }
        }
        if !bench {
            // Host-built descriptors have no width buckets and no token
            // pack. The indexed path must fall back to packed pair rows.
            for variant in ["adaptive", "split-indexed"] {
                select(&mut g, variant);
                let mut y = vec![f32::NAN; n * 2048 + 1];
                out.upload(&y)?;
                work.clear()?;
                experts_for(&g, layout, weights, x, work, out, Routes::Prompt(&pairs))?;
                out.read(&mut y)?;
                assert!(y.pop().unwrap().is_nan());
                let mut gu = vec![0u32; n * 1024];
                work.floats(0, n * 1024).read(&mut gu)?;
                gu.extend(y.into_iter().map(f32::to_bits));
                assert!(gu == reference, "fallback changed {layout:?}");
            }
            continue;
        }
        // Rotate the order to avoid measuring cold clocks for only one path.
        // Fence once per window. Collect per-symbol costs in a separate pass.
        const REPEATS: usize = 16;
        for round in 0..=variants.len() * 2 {
            for i in 0..variants.len() {
                let variant = variants[(i + round) % variants.len()];
                select(&mut g, variant);
                for _ in 0..4 {
                    run(&g)?;
                }
                g.sync()?;
                let profile = round == variants.len() * 2;
                if profile {
                    // Each kernel overwrites its outputs. Repeat it in place
                    // under one fence, amortizing the Windows stream wait.
                    g.diagnostics.mmq_repeats = REPEATS as u64;
                    g.diagnostics.profile = Some(Profile::new(true, None).into());
                }
                let start = Instant::now();
                for _ in 0..if profile { 2 } else { REPEATS } {
                    run(&g)?;
                }
                g.sync()?;
                let elapsed = start.elapsed().as_secs_f64() * 1e6;
                g.diagnostics.mmq_repeats = 1;
                let costs =
                    g.diagnostics.profile.take().map(|p| {
                        serde_json::json!(p.into_inner())["prefill"]["kernel_costs"].take()
                    });
                println!(
                    "MMQ {}",
                    serde_json::json!({"gate":format!("{gate:?}"),"down":format!("{down:?}"),
                    "variant":variant,"pairs":n,"repeat":if profile {REPEATS*2}else{REPEATS},"round":round,"window_us":elapsed,"costs":costs})
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_dense_widths() -> Result<()> {
    use std::time::Instant;
    let mut g = Gpu::open()?;
    let n = 2048usize;
    let x = g.alloc(8192 * n * 4)?;
    let w = g.alloc(2048 * 4096 * 2)?;
    let y = g.alloc(8192 * n * 4)?;
    let reference = g.alloc(y.size())?;
    g.quant = Some(g.alloc((n + 64) * 8192 / 32 * 36)?);
    let data = (0..8192 * n)
        .map(|i| ((i * 37 % 113) as f32 - 56.) / 31.)
        .collect::<Vec<_>>();
    x.upload(&data)?;
    for (enc, base, wide) in [
        (Q8_0, c"mmq_q8", c"mmq_dense_q8_128"),
        (Q5_K, c"mmq_q5", c"mmq_dense_q5_128"),
        (Q6_K, c"mmq_q6", c"mmq_dense_q6_128"),
        (Q4_K, c"mmq_q4_64", c"mmq_dense_q4_128"),
    ] {
        let (elements, bytes) = enc.block();
        let mut raw = vec![0u8; 2048 * 4096 / elements * bytes];
        for (i, b) in raw.chunks_exact_mut(bytes).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 83 + j * 41 + i / 256 * 47) as u8;
            }
            match enc {
                Q6_K => b[209] = 0x20,
                Q4_K | Q5_K => {
                    b[1] = 0x20;
                    b[3] = 0x28;
                }
                _ => b[1] = 0x24,
            }
        }
        w.upload(&raw)?;
        if enc != Q8_0 {
            let (k, r) = (2048, 512);
            let matrix = Matrix {
                label: "tail".into(),
                data: w,
                enc,
                kind: 0,
                blocks: Some(BlockKernel::Quant),
                cols: k,
                rows: r,
                stride: k * r / elements * bytes,
            };
            for count in [513usize, 575, 576, 639, 640] {
                let q = pack_reference(&g, x, (k, k), count, dense_layout(enc, false), enc, None)?;
                reference.clear()?;
                y.clear()?;
                g.grid(
                    base,
                    "reference",
                    [r / 64, count.div_ceil(64)],
                    128,
                    &mut [
                        w.into(),
                        q.into(),
                        reference.into(),
                        u32::try_from(k)?.into(),
                        u32::try_from(r)?.into(),
                        u32::try_from(count)?.into(),
                        u32::try_from(count + 64)?.into(),
                        crate::resident::gpu::Argument::Buffer(0),
                    ],
                )?;
                matrix.mmq(&g, q, y, count)?;
                let mut expected = vec![0u32; (count + 1) * r];
                let mut actual = expected.clone();
                reference.floats(0, expected.len()).read(&mut expected)?;
                y.floats(0, actual.len()).read(&mut actual)?;
                ensure!(
                    actual == expected && actual[count * r..].iter().all(|&v| v == 0),
                    "changed dense tail {enc:?} at {count} rows"
                );
            }
        }
        for (k, r) in [
            (2048usize, 4096usize),
            (8192, 256),
            (256, 8192),
            (2048, 512),
            (512, 2048),
        ] {
            let q = pack_reference(&g, x, (k, k), n, dense_layout(enc, false), enc, None)?;
            let run = |kernel, width: usize, out: Span| -> Result<()> {
                ensure!(out.size() >= r * n * 4);
                g.grid(
                    kernel,
                    "bench",
                    [r / width, n / width],
                    width * 2,
                    &mut [
                        w.into(),
                        q.into(),
                        out.into(),
                        u32::try_from(k)?.into(),
                        u32::try_from(r)?.into(),
                        u32::try_from(n)?.into(),
                        u32::try_from(n + 64)?.into(),
                        crate::resident::gpu::Argument::Buffer(0),
                    ],
                )
            };
            run(base, 64, reference)?;
            let mut expected = vec![0u32; n * r];
            reference.read(&mut expected)?;
            assert!(expected.iter().all(|v| f32::from_bits(*v).is_finite()));
            let mut candidates = vec![(base, 64), (wide, 128)];
            if enc == Q8_0 {
                candidates.push((c"mmq_q8_full", 64));
                candidates.push((c"mmq_tile_dense_q8_64", 64));
            } else if enc == Q5_K {
                candidates.push((c"mmq_tile_dense_q5_128", 128));
            } else if enc == Q6_K {
                candidates.push((c"mmq_tile_dense_q6_128", 128));
            }
            for &(kernel, width) in &candidates {
                y.clear()?;
                run(kernel, width, y)?;
                let mut actual = vec![0u32; n * r];
                y.read(&mut actual)?;
                ensure!(
                    expected == actual,
                    "changed dense result {kernel:?} {k} {r}"
                );
            }
            let mut times = vec![vec![]; candidates.len()];
            for i in 0..5 {
                for j in 0..candidates.len() {
                    let index = (i + j) % candidates.len();
                    let (kernel, width) = candidates[index];
                    g.sync()?;
                    let start = Instant::now();
                    for _ in 0..6 {
                        run(kernel, width, y)?;
                    }
                    g.sync()?;
                    times[index].push(start.elapsed().as_micros() / 6);
                }
            }
            eprintln!(
                "dense {enc:?} {k}x{r} us {:?}",
                times
                    .iter_mut()
                    .map(|v| {
                        v.sort();
                        v[2]
                    })
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}
