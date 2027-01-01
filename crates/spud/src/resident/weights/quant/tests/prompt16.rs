//! FP16 prompt products against FP64, with the Q8_1 kernels as the yardstick.
use super::*;
use spud_reference::quant::block;
use std::time::Instant;

struct Noise(u64);
impl Noise {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 24) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() & 0xffff) as f32 / 65536. - 0.5
    }
    /// Bell-shaped values with a few large columns, as in normed streams.
    fn activations(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = self.unit() + self.unit() + self.unit();
                v * if i % 499 == 0 { 12. } else { 1.5 }
            })
            .collect()
    }
    /// Random blocks with finite scales of a realistic size.
    fn blocks(&mut self, enc: Encoding, count: usize) -> Vec<u8> {
        let bytes = enc.block().1;
        let mut raw = vec![0u8; count * bytes];
        for b in raw.chunks_exact_mut(bytes) {
            b.fill_with(|| self.next() as u8);
            let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
            let d = 0.75 + self.unit() / 2.;
            match enc {
                Q8_0 => b[..2].copy_from_slice(&half(d * 1e-3)),
                Q4_K | Q5_K => {
                    b[..2].copy_from_slice(&half(d * 3e-4));
                    b[2..4].copy_from_slice(&half(d * 2e-3));
                }
                Q6_K => b[208..].copy_from_slice(&half(d * 5e-5)),
                _ => b[..2].copy_from_slice(&half(d * 4e-5)),
            }
        }
        raw
    }
}

fn row(enc: Encoding, raw: &[u8], cols: usize, row: usize) -> Result<Vec<f32>> {
    let (elements, bytes) = enc.block();
    let stride = cols / elements * bytes;
    let mut out = vec![0f32; cols];
    for (b, v) in raw[row * stride..][..stride]
        .chunks_exact(bytes)
        .zip(out.chunks_exact_mut(elements))
    {
        block(enc, b, v)?;
    }
    Ok(out)
}

fn dot(w: &[f32], x: &[f32]) -> f64 {
    w.iter()
        .zip(x)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

fn best(g: &Gpu, f: &dyn Fn() -> Result<()>) -> Result<f64> {
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        g.sync()?;
        let t = Instant::now();
        f()?;
        g.sync()?;
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(best)
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_prompt_hc_read_matches_materialized_gates() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.prompt16 = true;
    let rows = 768;
    let mut noise = Noise(0x5324_ede0_5619_1032);
    let quant = g.alloc(rows * 512)?;
    g.quant = Some(quant);
    let streams = g.alloc(rows * 8192 * 4)?;
    let scales = g.alloc(rows * 4 * 4)?;
    let gain = g.alloc(8192 * 4)?;
    let gates = g.alloc(rows * 8192 * 4)?;
    let code = g.alloc(rows * 260 * 4)?;
    let original = noise.activations(rows * 260);
    let out = g.alloc(rows * 2048 * 4)?;
    streams.upload(&noise.activations(rows * 8192))?;
    scales.upload(&noise.activations(rows * 4))?;
    gain.upload(&noise.activations(8192))?;
    let read = |span: Span| -> Result<Vec<u8>> {
        let mut result = vec![0; span.size()];
        span.read(&mut result)?;
        Ok(result)
    };
    for enc in [Q6_K, Q8_0] {
        let raw = noise.blocks(enc, 256 * 8192 / enc.block().0);
        let w = g.alloc(raw.len())?;
        w.upload(&raw)?;
        for (sub, n) in [(Hc::Output, 128), (Hc::Attention, 129), (Hc::Ffn, rows)] {
            let mut layer = Layer::default();
            let [norm, _, up] = sub.weights();
            for (key, data, enc, cols, height) in
                [(norm, gain, F32, 8192, 1), (up, w, enc, 256, 8192)]
            {
                layer.device.insert(
                    key.into(),
                    Matrix {
                        label: key.into(),
                        data,
                        enc,
                        kind: 0,
                        blocks: (enc != F32).then_some(BlockKernel::Quant),
                        cols,
                        rows: height,
                        stride: data.size(),
                    },
                );
            }
            let input = out.floats(0, n * 2048);
            let code = code.floats(0, n * if sub == Hc::Output { 256 } else { 260 });
            let source = &original[..code.size() / 4];
            code.upload(source)?;
            if !layer.prompt_hc_up(&g, sub, code, gates, n)? {
                hc_code(&g, code, sub != Hc::Output, None, n)?;
                layer.mm(&g, up, code, gates, n)?;
            }
            hc::read(
                &g,
                hc::Normed::Scaled {
                    streams,
                    gain,
                    scales,
                },
                gates,
                input,
                None,
                n,
            )?;
            let expected = read(input)?;
            let expected_code = read(code)?;
            input.clear()?;
            code.upload(source)?;
            ensure!(layer.prompt_hc_read(&g, sub, code, (streams, scales), input, n)?);
            ensure!(
                read(input)? == expected,
                "fused {enc:?} stream output at {n}"
            );
            ensure!(
                read(code)? == expected_code,
                "fused {enc:?} write gates at {n}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_packed_scan_matches_state_and_pack16() -> Result<()> {
    use crate::resident::gpu::Argument;
    let mut g = Gpu::open()?;
    let mut noise = Noise(0x6d51_3947_6d0f_68ac);
    let state = g.alloc(32 * 128 * 128 * 4)?;
    let initial = noise.activations(state.size() / 4);
    let gamma = g.alloc(128 * 4)?;
    gamma.upload(&noise.activations(128))?;
    for n in [137usize, 512] {
        let chunks = n.div_ceil(16);
        let x = g.alloc(n * 12288 * 4)?;
        let gate = g.alloc(n * 32 * 4)?;
        let beta = g.alloc(n * 32 * 4)?;
        let tp = g.alloc(chunks * 32 * 256 * 4)?;
        let y = g.alloc(n * 4096 * 4)?;
        let q = g.alloc(n * 4096 * 2 + 32)?;
        let vals: Vec<_> = (0..n * 12288).map(|_| noise.unit() * 0.1).collect();
        x.upload(&vals)?;
        gate.upload(&vec![-0.05f32; n * 32])?;
        beta.upload(&vec![0.7f32; n * 32])?;
        grid!(
            g,
            c"gdn_w12_prep_kernel",
            16,
            chunks,
            64,
            x,
            gate,
            beta,
            tp,
            Argument::U64(n as u64)
        );
        let run = |kernel, packed| -> Result<_> {
            state.upload(&initial)?;
            q.clear()?;
            launch!(
                g,
                kernel,
                32,
                256,
                state,
                x,
                gate,
                beta,
                x.floats(8192, 4096),
                gamma,
                tp,
                if packed { q } else { y },
                Argument::U64(n as u64)
            );
            if !packed {
                pack16(&g, y, 4096, 4096, n, q)?;
            }
            let mut words = vec![0u32; q.size() / 4];
            let mut after = vec![0u32; state.size() / 4];
            q.read(&mut words)?;
            state.read(&mut after)?;
            Ok((words, after))
        };
        let expected = run(c"gdn_w12_scan_kernel", false)?;
        let actual = run(c"gdn_w12_scan_packed", true)?;
        ensure!(
            actual == expected,
            "packed scan changed state or output at {n}"
        );
    }
    Ok(())
}

#[cfg(feature = "wmma-trial")]
#[test]
#[ignore = "requires native gfx1201"]
fn device_short_iq3_matches_full_stride() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut noise = Noise(0x4125_6789_abcd_9876);
    let (k, r, maximum) = (2048usize, 128usize, 1280usize);
    let raw = noise.blocks(IQ3_XXS, k * r / IQ3_XXS.block().0);
    let w = g.alloc(raw.len())?;
    w.upload(&raw)?;
    let x = g.alloc(maximum * k * 4)?;
    x.upload(&noise.activations(maximum * k))?;
    let packed = g.alloc(maximum * k * 2)?;
    let y = g.alloc((maximum + 1) * r * 4)?;
    for n in [128, 129, 255, 256, 257, 512, 513, 640, 768, 769, 1025, 1280] {
        let q = pack16(&g, x, k, k, n, packed)?;
        let mut expected = vec![0u32; (n + 1) * r];
        let mut actual = expected.clone();
        for (trial, out) in [(false, &mut expected), (true, &mut actual)] {
            g.policy.short_iq3 = trial;
            y.clear()?;
            whole16(&g, "trial", (IQ3_XXS, w), [k, r], q, y, n)?;
            y.read(out)?;
        }
        ensure!(actual == expected, "IQ3_XXS mismatch at {n}");
        ensure!(actual[n * r..].iter().all(|&v| v == 0), "extra row at {n}");
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_full_prompt_tiles_match_masked_products() -> Result<()> {
    let mut g = Gpu::open()?;
    let (k, r, n) = (2048usize, 128usize, 1024usize);
    let mut noise = Noise(0x2793_4713_ba73_0bd0);
    let x = g.alloc(n * k * 4)?;
    x.upload(&noise.activations(n * k))?;
    let q = g.alloc(n * k * 2)?;
    let q = pack16(&g, x, k, k, n, q)?;
    let y = g.alloc(n * r * 4)?;
    for (enc, masked) in [
        (Q4_K, c"p16_q4"),
        (IQ4_XS, c"p16_any_7"),
        (Q5_K, c"p16_q5"),
        (Q6_K, c"p16_q6"),
        (Q8_0, c"p16_q8"),
    ] {
        let raw = noise.blocks(enc, k * r / enc.block().0);
        let w = g.alloc(raw.len())?;
        w.upload(&raw)?;
        g.grid(
            masked,
            "reference",
            [r / 64, n / 512],
            256,
            &mut [
                w.into(),
                q.into(),
                y.into(),
                (r as u32).into(),
                (k as u32).into(),
                (n as u32).into(),
                0u32.into(),
            ],
        )?;
        let mut expected = vec![0u32; n * r];
        y.read(&mut expected)?;
        y.clear()?;
        whole16(&g, "full", (enc, w), [k, r], q, y, n)?;
        let mut actual = vec![0u32; n * r];
        y.read(&mut actual)?;
        ensure!(actual == expected, "full tiles changed {enc:?} products");
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_dense_fp16_products() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.prompt16 = true;
    let n = 8192usize;
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    let data = noise.activations(n * 8192);
    let x = g.alloc(data.len() * 4)?;
    x.upload(&data)?;
    let q = g.alloc(n * 8192 * 2)?;
    g.quant = Some(q);
    let y = g.alloc(n * 12288 * 4)?;
    let w = g.alloc(2048 * 12288 * 34 / 32)?;
    for enc in [Q8_0, Q4_K, Q5_K, Q6_K] {
        let raw = noise.blocks(enc, 2048 * 12288 / enc.block().0);
        w.upload(&raw)?;
        for (k, r) in [
            (2048usize, 12288usize),
            (4096, 2048),
            (8192, 260),
            (256, 8192),
            (2048, 512),
        ] {
            let mut line = format!("{enc:?} {k}->{r}:");
            for count in [n, 768, 37, 8191, 2874, 1037, 131] {
                let matrix = Matrix {
                    label: "p16".into(),
                    data: w.part(0, k * r / enc.block().0 * enc.block().1),
                    enc,
                    kind: 0,
                    blocks: Some(BlockKernel::Quant),
                    cols: k,
                    rows: r,
                    stride: k * r / enc.block().0 * enc.block().1,
                };
                let check = || -> Result<f64> {
                    let (mut num, mut den) = (0f64, 0f64);
                    let mut out = vec![0f32; r];
                    for i in (0..r).step_by(r / 9).chain([r - 1]) {
                        let weights = row(enc, &raw, k, i)?;
                        for t in [0, 17, count / 2, count - 1] {
                            y.floats(t * r, r).read(&mut out)?;
                            let want = dot(&weights, &data[t * k..][..k]);
                            num += (f64::from(out[i]) - want).powi(2);
                            den += want * want;
                        }
                    }
                    Ok((num / den).sqrt())
                };
                y.clear()?;
                matrix.prompt16(&g, x, y, count, k)?;
                let error = check()?;
                // One value of every token, from rows all over the matrix.
                let rows: Vec<_> = (0..15).map(|i| i * r / 15).chain([r - 1]).collect();
                let weights = rows
                    .iter()
                    .map(|&i| row(enc, &raw, k, i))
                    .collect::<Result<Vec<_>>>()?;
                let mut all = vec![0f32; if r <= 2048 { count * r } else { 0 }];
                if !all.is_empty() {
                    y.floats(0, count * r).read(&mut all)?;
                }
                for t in 0..count {
                    let i = rows[t % 16];
                    let got = if all.is_empty() {
                        let mut one = [0f32];
                        y.floats(t * r + i, 1).read(&mut one)?;
                        one[0]
                    } else {
                        all[t * r + i]
                    };
                    let source = &data[t * k..][..k];
                    let scale =
                        (dot(&weights[t % 16], &weights[t % 16]) * dot(source, source)).sqrt();
                    let miss = (f64::from(got) - dot(&weights[t % 16], source)).abs();
                    assert!(
                        miss < 1e-2 * scale,
                        "{enc:?} {k}->{r} of {count}: token {t} row {i} is off by {miss:e} of {scale:e}"
                    );
                }
                assert!(error < 3e-3, "{enc:?} {k}->{r} {count}: {error:e}");
                if count > 100 && (enc == Q8_0 || r.is_multiple_of(64)) {
                    let pack = best(&g, &|| pack16(&g, x, k, k, count, q).map(|_| ()))?;
                    let new = best(&g, &|| matrix.product16(&g, q, y, count))?;
                    let old_pack = best(&g, &|| {
                        matrix
                            .dense_input(&g, x, k, count, dense_layout(enc, false))
                            .map(|_| ())
                    })?;
                    let old = best(&g, &|| matrix.mmq(&g, q, y, count))?;
                    let old_error = check()?;
                    let t = |ms: f64| (k * r * count) as f64 / 1e9 / ms;
                    line += &format!(
                        " [{count}] {old:.2}+{old_pack:.2} ({:.0} T, {old_error:.0e}) -> {new:.2}+{pack:.2} ({:.0} T, {error:.0e})",
                        t(old),
                        t(new)
                    );
                }
            }
            eprintln!("{line}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_expert_fp16_products() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.prompt16 = true;
    let (tokens, experts) = (2048usize, 48usize);
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let data = noise.activations(tokens * 2048);
    let x = g.alloc(data.len() * 4)?;
    x.upload(&data)?;
    // Uneven expert loads between 1 and about 600 pairs.
    let mut pairs = Vec::new();
    for id in 0..experts {
        let share = 1 + (id * id * 600) / (experts * experts);
        pairs.extend(
            (0..tokens)
                .filter(|_| noise.next() as usize % tokens < share)
                .map(|t| (t << 8 | id) as u32),
        );
    }
    let n = pairs.len();
    let meta = super::super::prompt::descriptors(&pairs, 0, experts, tokens, 64)?;
    let table = g.alloc(meta.len() * 4)?;
    table.upload(&meta)?;
    let tiles = (meta.len() - n) / 3;
    let q = g.alloc(token_bytes(n).max(n * 4096))?;
    g.quant = Some(q);
    let packed = g.alloc(token_bytes(tokens))?;
    let x16 = g.alloc(tokens * 4096)?;
    pack_pairs16(&g, x, 2048, 2048, tokens, x16)?;
    let y = g.alloc(n * 2048 * 4)?;
    let live = meta[n..].chunks(3).map(|t| t[2] as usize).sum::<usize>();
    assert_eq!(live, n);
    for (enc, k, r) in [
        (Q4_K, 2048usize, 512usize),
        (IQ3_S, 2048, 512),
        (IQ2_S, 2048, 512),
        (IQ3_S, 512, 2048),
        (IQ2_S, 512, 2048),
        (Q5_K, 2048, 512),
        (IQ4_XS, 2048, 512),
        (Q4_K, 512, 2048),
        (Q5_K, 512, 2048),
        (Q6_K, 512, 2048),
    ] {
        let raw = noise.blocks(enc, experts * k * r / 256);
        let w = g.alloc(raw.len())?;
        w.upload(&raw)?;
        let down = k == 512;
        // The down projection reads its own pair rows.
        let source = if down {
            data.iter()
                .cycle()
                .take(n * 512)
                .copied()
                .collect::<Vec<_>>()
        } else {
            vec![]
        };
        let gathered = g.alloc(n * 512 * 4)?;
        if down {
            gathered.upload(&source)?;
        }
        let operand = if down {
            pack_pairs16(&g, gathered, 512, 512, n, q)?
        } else {
            x16
        };
        let new = || {
            expert16(
                &g,
                enc,
                w,
                operand,
                y,
                [k, r],
                (n, if down { n } else { tokens }),
                (table.floats(n, tiles * 3), (!down).then_some(table)),
            )
        };
        y.clear()?;
        new()?;
        let check = || -> Result<f64> {
            let (mut num, mut den) = (0f64, 0f64);
            let mut out = vec![0f32; r];
            for p in (0..n).step_by(n / 60).chain([n - 1]) {
                let (id, token) = ((pairs[p] & 255) as usize, (pairs[p] >> 8) as usize);
                y.floats(p * r, r).read(&mut out)?;
                let values = if down {
                    &source[p * k..][..k]
                } else {
                    &data[token * k..][..k]
                };
                for i in [0, 1, 15, 16, 40, r / 2 + 3, r - 1] {
                    let want = dot(&row(enc, &raw, k, id * r + i)?, values);
                    num += (f64::from(out[i]) - want).powi(2);
                    den += want * want;
                }
            }
            Ok((num / den).sqrt())
        };
        let error = check()?;
        assert!(error < 3e-3, "{enc:?} {k}->{r}: {error:e}");
        let ms = best(&g, &new)?;
        if matches!(enc, IQ2_S | IQ3_S) {
            // These use a grid decoder without a Q8_1 reference tile.
            eprintln!("{enc:?} {k}->{r}: {ms:.3} ms, relative error {error:e}");
            continue;
        }
        // The same work through the Q8_1 tiles.
        let layout = dense_layout(enc, false);
        let kernel = match enc {
            Q4_K => c"mmq_tile_q4_64",
            Q5_K => c"mmq_tile_q5_64",
            Q6_K => c"mmq_tile_q6_64",
            _ => c"mmq_tile_iq4_64",
        };
        if down {
            pack_reference(&g, gathered, (512, 512), n, layout, enc, None)?;
        } else {
            pack_with(
                c"pack_reference",
                &g,
                x,
                (2048, 2048),
                tokens,
                1,
                IQ4_XS,
                None,
                packed,
            )?;
            if layout == 1 {
                gather_tokens(&g, packed, tokens, table.floats(0, n), n)?;
            } else {
                pack_reference(
                    &g,
                    x,
                    (2048, 2048),
                    n,
                    layout,
                    enc,
                    Some(table.floats(0, n)),
                )?;
            }
        }
        let old = best(&g, &|| {
            g.grid(
                kernel,
                "old",
                [r / 64, tiles],
                128,
                &mut [
                    w.into(),
                    q.into(),
                    y.into(),
                    (k as u32).into(),
                    (r as u32).into(),
                    (n as u32).into(),
                    (n as u32 + 64).into(),
                    crate::resident::gpu::Argument::Buffer(u64::from(table.floats(n, tiles * 3))),
                    crate::resident::gpu::Argument::Buffer(0),
                    crate::resident::gpu::Argument::Buffer(0),
                ],
            )
        })?;
        let old_error = check()?;
        let t = |ms: f64| (k * r * n) as f64 / 1e9 / ms;
        eprintln!(
            "{enc:?} {k}->{r}, {n} pairs, {tiles} tiles: {old:.2} ms ({:.0} T, {old_error:.0e}) -> {ms:.2} ms ({:.0} T, {error:.0e})",
            t(old),
            t(ms)
        );
    }
    Ok(())
}

// The split tiles are a schedule of the Q8_1 kernels. FP16 tiles would ignore
// them and still report the narrower work.
#[test]
#[ignore = "requires native gfx1201"]
fn device_split_tiles_keep_their_three_widths() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.prompt16 = true;
    g.policy.wide_experts = true;
    g.policy.gpu_prompt_groups = true;
    let layout = ExpertLayout::new(Q4_K, Q4_K, Q4_K)?;
    let x = g.alloc(128 * 2048 * 4)?;
    x.clear()?;
    let buffer = g.alloc(128 * 4096)?;
    g.quant = Some(g.alloc(token_bytes(128))?);
    let pairs: Vec<_> = [4u32, 17, 33]
        .into_iter()
        .enumerate()
        .flat_map(|(id, len)| (0..len).map(move |t| (t << 8) | id as u32))
        .collect();
    let n = pairs.len();
    let meta = super::super::prompt::descriptors(&pairs, 0, 3, 128, 64)?;
    let data = g.alloc(meta.len() * 4)?;
    data.upload(&meta)?;
    let w = g.alloc(3 * expert_bytes(Q4_K))?;
    w.clear()?;
    let work = g.alloc(n * 1032 * 4)?;
    let out = g.alloc(n * 2048 * 4)?;
    for (split, launches) in [(true, 6), (false, 2)] {
        g.policy.split_mmq = split;
        let packed = pack_tokens(&g, layout, x, buffer)?;
        let table = Table {
            pairs: data.floats(0, n),
            tiles: data.floats(n, 9),
            tails: if split { [1, 1] } else { [0; 2] },
        };
        g.diagnostics.submissions = Some(Default::default());
        let routes = Routes::Prepared(table);
        experts_packed(&g, layout, [w; 3], (x, packed), work, out, routes)?;
        g.sync()?;
        let costs = serde_json::to_value(g.diagnostics.submissions.take().unwrap().take())?;
        assert_eq!(costs["quantized_matmul"]["launches"], launches, "{split}");
    }
    Ok(())
}

// Every weight of these matrices is the same finite value. A bias folded into
// the offset before scaling overflowed or drowned it in rounding.
#[test]
#[ignore = "requires native gfx1201"]
fn device_fp16_decoders_keep_extreme_scales() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.prompt16 = true;
    let (n, k, r) = (128usize, 2048usize, 512usize);
    let x = g.alloc(n * k * 4)?;
    x.upload(&vec![1f32; n * k])?;
    let q = g.alloc(token_bytes(n).max(n * 4096))?;
    g.quant = Some(q);
    let y = g.alloc(n * r * 4)?;
    let pairs: Vec<_> = (0..n as u32).map(|t| t << 8).collect();
    let meta = super::super::prompt::descriptors(&pairs, 0, 1, n, 64)?;
    let table = g.alloc(meta.len() * 4)?;
    table.upload(&meta)?;
    let tiles = (meta.len() - n) / 3;
    // Scales of 63 and mins of `min` for all eight groups of a K-quant block.
    let k_quant = |d: f32, m: f32, min: u32| {
        let u = [
            0xffff_ffffu32,
            (min & 63 | (min & 48) << 2) * 0x0101_0101,
            { (0x0f | (min & 15) << 4) * 0x0101_0101 },
        ];
        [d, m]
            .into_iter()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
            .chain(u.into_iter().flat_map(u32::to_le_bytes))
            .collect::<Vec<u8>>()
    };
    let iq4 = |head: [u8; 4], low: u8| [head.to_vec(), vec![low; 4]].concat();
    // The minimum of 255.9375 leaves the range of FP16, although every weight
    // is 0.06. The products must be NaN then, never a plausible number.
    let beyond = vec![
        0xa9, 0x36, 0x10, 0x44, 0xa9, 0xa9, 0xa9, 0xa9, 0xff, 0xff, 0xff, 0xff, 0xf9, 0xf9, 0xf9,
        0xf9,
    ];
    let mut failed = vec![];
    for (enc, head, code) in [
        (Q4_K, beyond.clone(), 0xff),
        (IQ4_XS, iq4([0x00, 0x14, 0xff, 0xff], 0x77), 0x88),
        (IQ4_XS, iq4([0x74, 0x07, 0xff, 0xff], 0x77), 0x88),
        (IQ4_XS, iq4([0x00, 0x28, 0x00, 0x00], 0x00), 0x88),
        (Q4_K, k_quant(0.26, 0., 0), 0x11),
        (Q4_K, k_quant(1.3e-3, 7.1e-4, 61), 0x11),
        (Q5_K, k_quant(0.13, 0., 0), 0x11),
        (Q5_K, k_quant(1.3e-3, 7.1e-4, 61), 0x11),
    ] {
        let mut b = vec![code; enc.block().1];
        b[..head.len()].copy_from_slice(&head);
        if enc == Q5_K {
            b[16..48].fill(0);
        }
        let raw = b.repeat(k / 256 * r);
        let w = g.alloc(raw.len())?;
        w.upload(&raw)?;
        let want = dot(&row(enc, &raw, k, 0)?, &vec![1f32; k]);
        let mut worst = |path: &str| -> Result<()> {
            let mut out = vec![0f32; n * r];
            y.read(&mut out)?;
            let miss = |v: f32| (f64::from(v) - want).abs() / want.abs();
            let wrong = |v: f32| v.is_nan() != (head == beyond) || miss(v) >= 3e-3;
            let bad = out.iter().filter(|v| wrong(**v));
            let bad = bad.count();
            eprintln!("{enc:?} {path}: {} for {want}, {bad} bad", out[0]);
            if bad > 0 {
                failed.push(format!("{enc:?} {path}"));
            }
            Ok(())
        };
        let operand = pack_pairs16(&g, x, k, k, n, q)?;
        let of = (table.floats(n, tiles * 3), Some(table));
        expert16(&g, enc, w, operand, y, [k, r], (n, n), of)?;
        worst("expert")?;
        // Dense IQ4_XS matrices keep the Q8_1 kernels.
        if enc == IQ4_XS {
            continue;
        }
        let matrix = Matrix {
            label: "p16".into(),
            data: w,
            enc,
            kind: 0,
            blocks: Some(BlockKernel::Quant),
            cols: k,
            rows: r,
            stride: raw.len(),
        };
        y.clear()?;
        matrix.prompt16(&g, x, y, n, k)?;
        worst("dense")?;
    }
    ensure!(failed.is_empty(), "wrong products: {failed:?}");
    Ok(())
}

// The default routed path as `experts_packed` and `mix_half` run it: gate and
// up with their SwiGLU, or both apart, then down and the mix, against FP64.
#[test]
#[ignore = "requires native gfx1201"]
fn device_routed_fp16_path() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.prompt16 = true;
    let (tokens, experts) = (300usize, 24usize);
    let mut noise = Noise(0x0bad_cafe_1234_5678);
    let data = noise.activations(tokens * 2048);
    let x = g.alloc(data.len() * 4)?;
    x.upload(&data)?;
    // Eight different experts per token, ordered by expert like the router.
    let mut pairs: Vec<u32> = (0..tokens)
        .flat_map(|t| (0..8).map(move |j| ((t << 8) | ((t * 5 + j * (1 + t % 3)) % 24)) as u32))
        .collect();
    pairs.sort_by_key(|p| (p & 255, p >> 8));
    pairs.dedup();
    let n = pairs.len();
    let meta = super::super::prompt::descriptors(&pairs, 0, experts, tokens, 64)?;
    let table = g.alloc(meta.len() * 4)?;
    table.upload(&meta)?;
    let list = (table.floats(n, meta.len() - n), table.floats(0, n));
    let q = g.alloc(n * 512 * 4)?;
    let x16 = g.alloc(tokens * 4096)?;
    let (gate_rows, up_rows) = (g.alloc(n * 2048)?, g.alloc(n * 2048)?);
    let rows16 = g.alloc(n * 4096)?;
    // Operands carry the factor 1/16.
    let value = |v: &[u32], i: usize| {
        let bits = (v[i / 2] >> (16 * (i % 2))) as u16;
        f64::from(half::f16::from_bits(bits).to_f32()) * 16.
    };
    // Mix weights and pair rows per token, and a shared expert with its gate.
    let mut weights = vec![0f32; tokens * 16];
    let mut filled = vec![0usize; tokens];
    for (p, pair) in pairs.iter().enumerate() {
        let t = (pair >> 8) as usize;
        if filled[t] < 8 {
            weights[t * 16 + filled[t]] = 0.05 + (noise.next() % 100) as f32 / 400.;
            weights[t * 16 + 8 + filled[t]] = p as f32;
            filled[t] += 1;
        }
    }
    let shared = noise.activations(tokens * 2048);
    let gates: Vec<f32> = (0..tokens).map(|t| t as f32 / tokens as f32).collect();
    let mut place = |v: &[f32]| -> Result<Span> {
        let s = g.alloc(v.len() * 4)?;
        s.upload(v)?;
        Ok(s)
    };
    let (mix_weights, shared_rows, gate) = (place(&weights)?, place(&shared)?, place(&gates)?);
    let out = place(&vec![0f32; tokens * 2048])?;
    let every = crate::ops::tests::formats::FORMATS;
    for (gu, de) in every.map(|e| (e, e)).into_iter().chain([(IQ4_XS, Q4_K)]) {
        // The shared fixtures have finite scales for every encoding.
        let mut seed = 0;
        let block = |e: Encoding, k, r| -> Result<Vec<u8>> {
            seed += 47;
            Ok(if matches!(e, Q4_K | Q5_K | Q6_K | IQ4_XS) {
                noise.blocks(e, k * r / 256)
            } else {
                crate::ops::tests::formats::seeded(e, k, r, seed)?.0
            })
        };
        let mut block = block;
        let raw = [
            block(gu, 2048, experts * 512)?,
            block(gu, 2048, experts * 512)?,
            block(de, 512, experts * 2048)?,
        ];
        // Equal matrices would hide a swap of gate and up.
        assert!(raw[0] != raw[1], "{gu:?}");
        let w = [&raw[0], &raw[1], &raw[2]].map(|r| -> Result<Span> {
            let s = g.alloc(r.len())?;
            s.upload(r)?;
            Ok(s)
        });
        let [wg, wu, wd] = w;
        let (wg, wu, wd) = (wg?, wu?, wd?);
        // Real matrices keep hidden values far from the FP16 limit. The
        // fixtures have large weights, so the input shrinks with them.
        let sample = row(gu, &raw[0], 2048, 0)?;
        let scale = (4. / dot(&sample, &sample).sqrt()) as f32;
        let data: Vec<f32> = data.iter().map(|v| v * scale).collect();
        x.upload(&data)?;
        pack_pairs16(&g, x, 2048, 2048, tokens, x16)?;
        // FP64 through the whole path for a few pairs of every tile size.
        let hidden = |p: usize| -> Result<Vec<f64>> {
            let (id, t) = ((pairs[p] & 255) as usize, (pairs[p] >> 8) as usize);
            let v = &data[t * 2048..][..2048];
            (0..512)
                .map(|i| {
                    let a = dot(&row(gu, &raw[0], 2048, id * 512 + i)?, v);
                    let b = dot(&row(gu, &raw[1], 2048, id * 512 + i)?, v);
                    Ok(a * b / (1. + (-a).exp()))
                })
                .collect()
        };
        let down = |p: usize, h: &[f64], i: usize| -> Result<f64> {
            let id = (pairs[p] & 255) as usize;
            let w = row(de, &raw[2], 512, id * 2048 + i)?;
            Ok(w.iter().zip(h).map(|(&a, b)| f64::from(a) * b).sum())
        };
        let picks: Vec<usize> = (0..n).step_by(n / 12).chain([n - 1]).collect();
        let truth = picks
            .iter()
            .map(|&p| hidden(p))
            .collect::<Result<Vec<_>>>()?;
        for fused in [true, false] {
            q.clear()?;
            if fused {
                gate_up16(&g, gu, [wg, wu], x16, q, (n, tokens), list)?;
            } else {
                for (w, y) in [(wg, gate_rows), (wu, up_rows)] {
                    let list = (list.0, Some(list.1));
                    expert16(&g, gu, w, x16, y, [2048, 512], (n, tokens), list)?;
                }
                swiglu16(&g, gate_rows, up_rows, n, q)?;
            }
            // Operands keep 64 columns of each pair together, times 1/16.
            let mut half = vec![0u32; n * 256];
            q.part(0, n * 1024).read(&mut half)?;
            let (mut num, mut den) = (0f64, 0f64);
            for (&p, want) in picks.iter().zip(&truth) {
                for (i, want) in want.iter().enumerate() {
                    let got = value(&half, (i / 64 * n + p) * 64 + i % 64);
                    num += (got - want).powi(2);
                    den += want * want;
                }
            }
            let hidden_error = (num / den).sqrt();
            assert!(
                hidden_error < 4e-3,
                "{gu:?} fused={fused}: {hidden_error:e}"
            );
            rows16.clear()?;
            expert16(&g, de, wd, q, rows16, [512, 2048], (n, n), (list.0, None))?;
            let mut half = vec![0u32; n * 1024];
            rows16.read(&mut half)?;
            let (mut num, mut den) = (0f64, 0f64);
            for (&p, h) in picks.iter().zip(&truth) {
                for i in [0, 1, 15, 16, 777, 1024, 2047] {
                    let got = value(&half, p * 2048 + i);
                    let want = down(p, h, i)?;
                    num += (got - want).powi(2);
                    den += want * want;
                }
            }
            let down_error = (num / den).sqrt();
            assert!(down_error < 6e-3, "{de:?} fused={fused}: {down_error:e}");
            // The mix takes the measured rows, so its own error is separate.
            g.grid(
                c"p16_mix",
                "mix",
                [tokens, 1],
                256,
                &mut [
                    shared_rows.into(),
                    rows16.into(),
                    gate.into(),
                    mix_weights.into(),
                    out.into(),
                ],
            )?;
            let mut mixed = vec![0f32; tokens * 2048];
            out.read(&mut mixed)?;
            for t in 0..tokens {
                for i in [0, 9, 1023, 2047] {
                    let mut want = f64::from(shared[t * 2048 + i]) * f64::from(gates[t]);
                    let mut size = want.abs();
                    for j in 0..8 {
                        let p = weights[t * 16 + 8 + j] as usize;
                        let v = f64::from(weights[t * 16 + j]) * value(&half, p * 2048 + i);
                        want += v;
                        size += v.abs();
                    }
                    let miss = (f64::from(mixed[t * 2048 + i]) - want).abs();
                    assert!(miss <= 1e-6 * size, "mix token {t} column {i}: {miss:e}");
                }
            }
            eprintln!(
                "{gu:?}/{de:?} fused={fused}: hidden {hidden_error:.1e}, down {down_error:.1e}"
            );
        }
    }
    Ok(())
}

// The router plane against FP64, and one bad token for every whole-matrix
// kernel. Its row has to come out nonfinite, and no other row may change.
#[test]
#[ignore = "requires native gfx1201"]
fn device_fp16_router_and_nonfinite_rows() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.prompt16 = true;
    let (n, k) = (1037usize, 2048usize);
    let mut noise = Noise(0x5eed_0123_4567_89ab);
    let mut data = noise.activations(n * k);
    let x = g.alloc(data.len() * 4)?;
    x.upload(&data)?;
    let q = g.alloc(n * k * 2)?;
    g.quant = Some(q);
    let plane: Vec<f32> = (0..256 * k)
        .map(|_| half::bf16::from_f32(noise.unit() * 0.1).to_f32())
        .collect();
    let w = g.alloc(plane.len() * 4)?;
    w.upload(&plane)?;
    let y = g.alloc(n * 512 * 4)?;
    let router = || -> Result<Vec<f32>> {
        pack16(&g, x, k, k, n, q)?;
        g.grid(
            c"p16_router",
            "router",
            [4, n.div_ceil(512)],
            256,
            &mut [
                w.into(),
                q.into(),
                y.into(),
                256u32.into(),
                (k as u32).into(),
                (n as u32).into(),
                0u32.into(),
            ],
        )?;
        let mut out = vec![0f32; n * 256];
        y.floats(0, n * 256).read(&mut out)?;
        Ok(out)
    };
    let clean = router()?;
    let (mut num, mut den) = (0f64, 0f64);
    for t in 0..n {
        for r in (t % 16..256).step_by(16) {
            let want = dot(&plane[r * k..][..k], &data[t * k..][..k]);
            num += (f64::from(clean[t * 256 + r]) - want).powi(2);
            den += want * want;
        }
    }
    let error = (num / den).sqrt();
    assert!(error < 1e-3, "router: {error:e}");
    const BAD: usize = 519;
    let same = |a: &[f32], b: &[f32], r: usize| {
        a.iter().zip(b).enumerate().all(|(i, (a, b))| {
            if i / r == BAD {
                !b.is_finite()
            } else {
                a.to_bits() == b.to_bits()
            }
        })
    };
    let enc = [Q8_0, Q4_K, Q5_K, Q6_K];
    let blocks: Vec<_> = enc
        .iter()
        .map(|&e| noise.blocks(e, 512 * k / e.block().0))
        .collect();
    let dense = |i: usize| -> Result<Vec<f32>> {
        let data = w.part(0, blocks[i].len());
        data.upload(&blocks[i])?;
        pack16(&g, x, k, k, n, q)?;
        let matrix = Matrix {
            label: "p16".into(),
            data,
            enc: enc[i],
            kind: 0,
            blocks: Some(BlockKernel::Quant),
            cols: k,
            rows: 512,
            stride: blocks[i].len(),
        };
        matrix.product16(&g, q, y, n)?;
        let mut out = vec![0f32; n * 512];
        y.read(&mut out)?;
        Ok(out)
    };
    let good = (0..4).map(dense).collect::<Result<Vec<_>>>()?;
    for bad in [f32::NAN, f32::INFINITY] {
        data[BAD * k + 77] = bad;
        x.upload(&data)?;
        for (i, clean) in good.iter().enumerate() {
            assert!(same(clean, &dense(i)?, 512), "{:?} and {bad}", enc[i]);
        }
        w.upload(&plane)?;
        assert!(same(&clean, &router()?, 256), "router and {bad}");
    }
    Ok(())
}
