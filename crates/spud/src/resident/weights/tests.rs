use super::*;
use spud_reference::{Gemv, Scalar};
use std::time::{Duration, Instant};

mod routed;

#[test]
fn promote_strict_frequency_improvements_only() {
    let counts = [9, 1, 1, 3, 9, 2, 3, 2];
    assert_eq!(promotions(&counts, 4), [(1, 4), (2, 6)]);
    assert!(promotions(&[1; 256], 82).is_empty());
    assert!(promotions(&counts, 0).is_empty());
    assert!(promotions(&counts, counts.len()).is_empty());
    for first in 0..=256 {
        let hits: Vec<u32> = (0..256).map(|id| (id * 29 + 3) % 41).collect();
        let mut actual = hits.clone();
        for (a, b) in promotions(&hits, first) {
            assert!(a < first && b >= first && hits[a] < hits[b]);
            actual.swap(a, b);
        }
        assert!(
            actual[..first]
                .iter()
                .all(|&n| actual[first..].iter().all(|&x| n >= x))
        );
    }
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_expert_promotion() -> Result<()> {
    for (mapped, first) in [(false, 7), (true, 7), (true, 128)] {
        for (gate, down) in [(IQ4_XS, Q4_K), (Q4_K, Q5_K), (Q4_K, Q6_K), (Q5_K, Q6_K)] {
            check_promotion(mapped, first, gate, down)?;
        }
    }
    Ok(())
}

fn check_promotion(mapped: bool, first: usize, gate: Encoding, down: Encoding) -> Result<()> {
    let mut layer = Layer::default();
    let mut gpu = Gpu::open()?;
    let mut originals = Vec::new();
    for (idx, (name, enc)) in [
        ("ffn_gate_exps.weight", gate),
        ("ffn_up_exps.weight", gate),
        ("ffn_down_exps.weight", down),
    ]
    .into_iter()
    .enumerate()
    {
        // Compact strides exercise several staging batches and the partial
        // last batch. Every byte is tied to the logical ID and matrix.
        let stride = 32 * enc.block().1;
        let bytes: Vec<u8> = (0..256 * stride)
            .map(|j| (j / stride + 71 * j + 101 * idx) as u8)
            .collect();
        let data = gpu.alloc(first * stride)?;
        data.upload(&bytes[..first * stride])?;
        let (cols, rows) = if idx == 2 { (512, 2048) } else { (2048, 512) };
        layer.device.insert(
            name.into(),
            Matrix {
                label: name.into(),
                enc,
                data,
                kind: 0,
                blocks: routed_kernel(enc, cols, rows),
                cols,
                rows,
                stride,
            },
        );
        let suffix = &bytes[first * stride..];
        let mut data = crate::resident::gpu::HostWeights::new(suffix.len(), mapped)?;
        data.copy_from_slice(suffix);
        layer.host.insert(
            name.into(),
            cpu::Matrix {
                overflow: None,
                data,
                first,
                encoding: enc,
            },
        );
        originals.push((name, bytes));
    }
    // Compact test tables exercise publication independently of the
    // full-size mapped matrix fixture.
    let slots = gpu.alloc(256)?;
    let dummy = [slots; 3];
    layer.decode = Some(quant::DeviceExperts {
        layout: quant::ExpertLayout::new(gate, gate, down)?,
        tables: None,
        window_cache: None,
        shared: dummy,
        shared_types: [Q8_0; 3],
        vram: dummy,
        mapped: dummy,
        first,
        slots,
    });
    let mut staging = vec![0u8; 3 * 32 * 210];
    let counts: Vec<_> = (0..256).collect();
    assert_eq!(layer.promote(&gpu, &counts, &mut staging)?, first);
    assert!(layer.promote(&gpu, &counts, &mut staging).is_err());
    let mut published = [0u8; 256];
    slots.read(&mut published)?;
    assert_eq!(
        published.as_slice(),
        &compact_map(layer.slots.as_deref().unwrap())?
    );
    // Changing the order within a tier must not transfer any bytes.
    let mut reorder = counts.clone();
    reorder[256 - first..].reverse();
    assert_eq!(layer.retarget(&gpu, &reorder, &mut staging)?, 0);
    let mut changed: Vec<_> = (0..256).map(|i| (i * 37 + 11) % 257).collect();
    changed[255] = 300; // Keep the old (0,255) pair in every split.
    let moved = layer.retarget(&gpu, &changed, &mut staging)?;
    let mut target: Vec<u8> = (0..=255).collect();
    for (a, b) in promotions(&changed, first) {
        target.swap(a, b);
    }
    let crossings = published
        .iter()
        .zip(target)
        .filter(|&(&now, want)| (now as usize) >= first && (want as usize) < first)
        .count();
    assert!(moved > 0);
    assert_eq!(moved, crossings);
    assert_eq!(layer.retarget(&gpu, &changed, &mut staging)?, 0);
    slots.read(&mut published)?;
    assert_eq!(
        published.as_slice(),
        &compact_map(layer.slots.as_deref().unwrap())?
    );
    let mut ranked = changed.clone();
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    for (id, &slot) in published.iter().enumerate() {
        assert_eq!((slot as usize) < first, changed[id] >= ranked[first - 1]);
        assert_eq!(published.iter().filter(|&&s| s == slot).count(), 1);
    }
    for (name, original) in originals.iter().cloned() {
        let m = &layer.device[name];
        let stride = m.stride;
        let mut bytes = vec![0u8; m.data.size()];
        m.data.read(&mut bytes)?;
        bytes.extend_from_slice(&layer.host[name].data);
        for (id, &slot) in layer.slots.as_ref().unwrap().iter().enumerate() {
            let start = slot as usize * stride;
            assert_eq!(
                &bytes[start..start + stride],
                &original[id * stride..(id + 1) * stride]
            );
        }
    }
    layer.undo_promotions(&gpu, &mut staging)?;
    assert!(layer.slots.is_none());
    slots.read(&mut published)?;
    assert!(published.into_iter().eq(0..=255));
    for (name, original) in originals {
        let m = &layer.device[name];
        let mut bytes = vec![0u8; m.data.size()];
        m.data.read(&mut bytes)?;
        bytes.extend_from_slice(&layer.host[name].data);
        assert_eq!(bytes, original);
    }
    Ok(())
}

#[test]
fn generic_kernel_for_other_shapes() {
    assert!(block_kernel(Q5_K, 2048, 248320).is_none()); // embedding
    assert!(block_kernel(Q5_K, 2048, 12287).is_none());
    assert!(block_kernel(Q8_0, 2048, 512).is_none());
    assert!(block_kernel(Q6_K, 256, 8192).is_none());
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_contiguous_projections() -> Result<()> {
    projections(false)
}

#[test]
#[ignore = "standalone release benchmark on native gfx1201"]
fn bench_resident_projections() -> Result<()> {
    projections(true)
}

// The wide prompt kernels must return project_tile's bytes, including
// partial row and token tiles, signed zeros, infinities and NaNs.
#[test]
#[ignore = "requires native gfx1201"]
fn device_wide_plane_projections() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 9) as f32 / 8388608.0 - 0.5) * 2f32.powi((seed % 7) as i32 - 3)
    };
    let mut input = (0..8192 * 2048).map(|_| next()).collect::<Vec<_>>();
    input[5] = -0.;
    input[2048 * 40 + 7] = f32::INFINITY;
    input[2048 * 41 + 9] = f32::NAN;
    input[2048 * 42 + 11] = 1e-40;
    let x = g.alloc(input.len() * 4)?;
    x.upload(&input)?;
    let w = g.alloc(8192 * 2048 * 4)?;
    let y = [g.alloc(8192 * 8192 * 4)?, g.alloc(8192 * 8192 * 4)?];
    let read = |s: Span, n: usize| -> Result<Vec<u8>> {
        let mut v = vec![0u8; n * 4];
        s.read(&mut v)?;
        Ok(v)
    };
    for (rows, cols, kind, count) in [
        (256usize, 2048usize, 0u32, 8192usize),
        (200, 2048, 0, 8191),
        (8192, 2048, 2, 8192),
        (2048, 2048, 2, 4097),
        (512, 2048, 2, 8192),
        (1000, 2048, 2, 100),
        (264, 1056, 1, 32),
    ] {
        let words = (0..rows * cols).map(|_| next()).collect::<Vec<_>>();
        if kind == 0 {
            w.upload(&words)?;
        } else {
            let half = words
                .iter()
                .flat_map(|v| {
                    match kind {
                        // Normal F16 values with exponents 2^-3 to 2^2.
                        1 => {
                            let b = v.to_bits();
                            ((b >> 16) & 0x8000) as u16
                                | ((12 + b % 6) << 10) as u16
                                | (b & 0x3ff) as u16
                        }
                        _ => (v.to_bits() >> 16) as u16,
                    }
                    .to_le_bytes()
                })
                .collect::<Vec<u8>>();
            w.upload(&half)?;
        }
        let (rows32, cols32, count32) = (rows as u32, cols as u32, count as u32);
        let tile = |dst: Span| {
            g.grid(
                c"project_tile",
                "tile",
                [rows.div_ceil(4), count.div_ceil(4)],
                128,
                &mut [
                    w.into(),
                    x.into(),
                    dst.into(),
                    rows32.into(),
                    cols32.into(),
                    kind.into(),
                    1u32.into(),
                    4u32.into(),
                    count32.into(),
                    cols32.into(),
                ],
            )
        };
        let kernel = [
            c"project_wide_f32",
            c"project_wide_f16",
            c"project_wide_bf16",
        ][kind as usize];
        let wide = |dst: Span| {
            g.grid(
                kernel,
                "wide",
                [rows.div_ceil(32), count.div_ceil(16)],
                256,
                &mut [
                    w.into(),
                    x.into(),
                    dst.into(),
                    rows32.into(),
                    cols32.into(),
                    count32.into(),
                    cols32.into(),
                ],
            )
        };
        let mut times = [0.; 2];
        for (i, run) in [&tile as &dyn Fn(Span) -> Result<()>, &wide]
            .into_iter()
            .enumerate()
        {
            y[i].clear()?;
            run(y[i])?;
            g.sync()?;
            let start = Instant::now();
            run(y[i])?;
            g.sync()?;
            times[i] = start.elapsed().as_secs_f64() * 1e3;
        }
        assert!(
            read(y[0], rows * count)? == read(y[1], rows * count)?,
            "{rows}x{cols} kind {kind}, {count} tokens"
        );
        eprintln!(
            "{rows}x{cols} kind {kind}, {count} tokens: {:.2} ms -> {:.2} ms",
            times[0], times[1]
        );
    }
    Ok(())
}

// The matrix units add in another order and with fewer bits than project_wide,
// so compare both with an FP64 product.
#[test]
#[ignore = "requires native gfx1201"]
fn device_wmma_plane_projections() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut seed = 0x51ed_270bu32;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 9) as f32 / 8388608.0 - 0.5) * 2f32.powi((seed % 13) as i32 - 6)
    };
    let mut input = (0..8192 * 2048).map(|_| next()).collect::<Vec<_>>();
    input[5] = -0.;
    input[2048 + 11] = 1e-40;
    let x = g.alloc(input.len() * 4)?;
    x.upload(&input)?;
    let w = g.alloc(8192 * 2048 * 4)?;
    let y = [g.alloc(8192 * 8192 * 4)?, g.alloc(8192 * 8192 * 4)?];
    for (rows, kind, count) in [
        (256usize, 0u32, 8192usize),
        (200, 0, 8191),
        (8192, 2, 8192),
        (2048, 2, 4097),
        (512, 2, 8192),
        (128, 2, 8192),
        (1000, 2, 100),
        (8192, 2, 32),
    ] {
        let cols = 2048;
        let words = (0..rows * cols)
            .map(|_| f32::from_bits(next().to_bits() & 0xffff_0000))
            .collect::<Vec<_>>();
        if kind == 0 {
            w.upload(&words)?;
        } else {
            let half = words
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect::<Vec<u8>>();
            w.upload(&half)?;
        }
        let run = |kernel, grid: [usize; 2], block, dst: Span| {
            g.grid(
                kernel,
                "plane",
                grid,
                block,
                &mut [
                    w.into(),
                    x.into(),
                    dst.into(),
                    (rows as u32).into(),
                    (cols as u32).into(),
                    (count as u32).into(),
                    (cols as u32).into(),
                ],
            )
        };
        let wide = [c"project_wide_f32", c"project_wide_bf16"][kind as usize / 2];
        let (wmma, [rn, tn]) = match (kind, rows) {
            (0, _) => (c"project_wmma_f32", [128, 32]),
            (_, ..=2048) => (c"project_wmma_bf16", [128, 32]),
            _ => (c"project_wmma_tall_bf16", [32, 128]),
        };
        let mut times = [f64::INFINITY; 2];
        for _ in 0..4 {
            for (i, best) in times.iter_mut().enumerate() {
                g.sync()?;
                let start = Instant::now();
                if i == 0 {
                    run(wide, [rows.div_ceil(32), count.div_ceil(16)], 256, y[0])?;
                } else {
                    run(wmma, [rows.div_ceil(rn), count.div_ceil(tn)], 128, y[1])?;
                }
                g.sync()?;
                *best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        let mut errors = [[0f64; 2]; 2];
        let tokens = [0, 1, 15, 16, 31, count / 2, count - 1];
        for &t in &tokens {
            let row = &input[t * cols..][..cols];
            let mut found = [vec![0f32; rows], vec![0f32; rows]];
            for i in 0..2 {
                y[i].part(t * rows * 4, rows * 4).read(&mut found[i])?;
            }
            for r in 0..rows {
                let (mut sum, mut scale) = (0f64, 0f64);
                for (a, b) in row.iter().zip(&words[r * cols..]) {
                    let v = f64::from(*a) * f64::from(*b);
                    sum += v;
                    scale += v * v;
                }
                for i in 0..2 {
                    let e = (f64::from(found[i][r]) - sum).abs() / scale.sqrt();
                    ensure!(e.is_finite(), "token {t}, row {r}");
                    errors[i][0] = errors[i][0].max(e);
                    errors[i][1] += e * e / (rows * tokens.len()) as f64;
                }
            }
        }
        eprintln!(
            "{rows}x{cols} kind {kind}, {count} tokens: {:.2} ms -> {:.2} ms, max error {:.2e} -> {:.2e}, rms {:.2e} -> {:.2e}",
            times[0],
            times[1],
            errors[0][0],
            errors[1][0],
            errors[0][1].sqrt(),
            errors[1][1].sqrt()
        );
        // About three times the FP32 chain, far below the error of Q8 activations.
        assert!(errors[1][1].sqrt() < 6e-7, "{rows} rows, {count} tokens");
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_short_projections_match_tile() -> Result<()> {
    let mut g = Gpu::open()?;
    let w = g.alloc(8192 * 2048 * 2)?;
    let x = g.alloc(768 * 8192 * 4)?;
    let y = [g.alloc(248 * 8192 * 4)?, g.alloc(248 * 8192 * 4)?];
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let values: Vec<_> = (0..768 * 8192)
        .map(|_| ((next() >> 40) as f32 / 8_388_608. - 1.) * 3.)
        .collect();
    x.upload(&values)?;
    let mut blocks = vec![0u8; 8192 * 260 / 256 * 176];
    for block in blocks.as_chunks_mut::<176>().0 {
        block.fill_with(|| next() as u8);
        // Keep both FP16 factors finite.
        for i in [1, 3] {
            block[i] = 0x14 + (next() % 8) as u8;
        }
    }
    let plane: Vec<u8> = (0..8192 * 2048)
        .flat_map(|_| {
            let exponent = 0x3b80 + (next() % 3) as u16 * 0x80;
            (exponent ^ (next() & 0x807f) as u16).to_le_bytes()
        })
        .collect();
    for (enc, kind, cols, rows, counts) in [
        (
            Q5_K,
            5u32,
            8192usize,
            260usize,
            &[32usize, 33, 39, 40, 768][..],
        ),
        (BF16, 2, 2048, 8192, &[2, 3, 4, 5, 8, 31]),
        (BF16, 2, 2048, 512, &[1, 2, 3, 5]),
        (BF16, 2, 2048, 128, &[1, 3]),
    ] {
        let (elements, bytes) = enc.block();
        w.upload(if enc == BF16 { &plane } else { &blocks })?;
        let matrix = Matrix {
            label: "short".into(),
            data: w.part(0, rows * cols / elements * bytes),
            enc,
            kind,
            blocks: None,
            cols,
            rows,
            stride: rows * cols / elements * bytes,
        };
        let layer = Layer {
            device: HashMap::from([("m".into(), matrix)]),
            ..Layer::default()
        };
        for &count in counts {
            y.iter().try_for_each(|s| s.clear())?;
            g.grid(
                c"project_tile",
                "tile",
                [rows.div_ceil(4), count.div_ceil(4)],
                128,
                &mut [
                    w.into(),
                    x.into(),
                    y[0].into(),
                    (rows as u32).into(),
                    (cols as u32).into(),
                    kind.into(),
                    (elements as u32).into(),
                    (bytes as u32).into(),
                    (count as u32).into(),
                    (cols as u32).into(),
                ],
            )?;
            layer.mm(&g, "m", x, y[1], count)?;
            // One extra row catches a write past the tail.
            let [mut a, mut b] = [(); 2].map(|()| vec![0u32; (count + 1) * rows]);
            y[0].part(0, a.len() * 4).read(&mut a)?;
            y[1].part(0, b.len() * 4).read(&mut b)?;
            assert!(a == b, "{enc:?} {cols}x{rows}, {count} tokens");
            assert!(a[..count * rows].iter().any(|&v| v != 0));
        }
    }
    Ok(())
}

fn projections(bench: bool) -> Result<()> {
    let mut gpu = Gpu::open()?;
    let buffer = gpu.alloc(417_177_600)?;
    let input = gpu.alloc(7 * 8192 * 4)?;
    let output = gpu.alloc(7 * 248_320 * 4)?;
    let mut staging = vec![0; 8 << 20];
    for (enc, kind, cols, rows) in [
        (IQ4_XS, 7, 2048, 512),
        (Q4_K, 4, 512, 2048),
        (Q5_K, 5, 2048, 12288),
        (Q5_K, 5, 8192, 260),
        (Q6_K, 6, 256, 8192),
        (Q6_K, 6, 2048, 248320),
        (Q8_0, 3, 8192, 260),
        (Q8_0, 3, 4096, 2048),
        (Q8_0, 3, 2048, 8192),
    ] {
        let kernel = block_kernel(enc, cols, rows);
        let (elements, bytes) = enc.block();
        let stride = rows * cols / elements * bytes;
        let copies = if bench {
            (256usize << 20).div_ceil(stride)
        } else {
            1
        };
        let mut matrix = Matrix {
            label: format!("{enc:?}"),
            data: buffer.part(0, copies * stride),
            enc,
            kind,
            cols,
            rows,
            stride,
            blocks: None,
        };
        // Repeat 32 deterministic rows across disjoint addresses. Scales
        // have nonzero mantissas to exercise affine rounding in Q5_K.
        let mut raw = vec![0u8; 32 * cols / elements * bytes];
        for (i, block) in raw.chunks_exact_mut(bytes).enumerate() {
            for (j, v) in block.iter_mut().enumerate() {
                *v = (i * 83 + j * 41 + 31) as u8;
            }
            match enc {
                Q6_K => block[209] = 0x20,
                Q4_K | Q5_K => {
                    block[1] = 0x20;
                    block[3] = 0x28;
                }
                _ => block[1] = 0x24,
            }
        }
        let x: Vec<_> = (0..cols)
            .map(|j| ((j * 19 % 41) as f32 - 20.) / 31.)
            .collect();
        let mut expected = [0.; 32];
        Scalar.gemv(enc, &raw, &x, &mut expected)?;
        input.upload(&x)?;
        let fixture = raw.repeat(matrix.data.size().div_ceil(raw.len()));
        let mut reference = vec![0f32; rows];
        for blocks in std::iter::once(None).chain(kernel.map(Some)) {
            matrix.blocks = blocks.map(BlockKernel::Dense);
            matrix.upload(&mut fixture.as_slice(), &mut staging)?;
            output.clear()?;
            gpu.sync()?;
            // Cycle through at least 256 MiB per sweep. Amortize the single
            // completion fence across at least 1 GiB of encoded reads.
            let sweeps = if bench { 4 } else { 1 };
            let group = || -> Result<()> {
                for _ in 0..sweeps {
                    for i in 0..copies {
                        matrix.project(&gpu, input, output, i)?;
                    }
                }
                gpu.sync()
            };
            // Warm up by time to reduce sensitivity to clock ramp-up.
            let warm = Instant::now();
            let mut warmups = 0;
            while bench && (warmups < 3 || warm.elapsed() < Duration::from_millis(750)) {
                group()?;
                warmups += 1;
            }
            let mut samples = Vec::new();
            for _ in 0..if bench { 11 } else { 1 } {
                let start = Instant::now();
                group()?;
                samples.push(start.elapsed().as_nanos());
            }
            let mut got = vec![0f32; rows];
            output.read(&mut got)?;
            let shift = (copies - 1) * rows % 32;
            let oracle: Vec<_> = (0..rows).map(|i| expected[(i + shift) % 32]).collect();
            ensure!(crate::relative(&oracle, &got) < 1e-5, "{enc:?} regression");
            if blocks.is_some() {
                assert!(
                    got.iter()
                        .zip(&reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{enc:?} changed"
                );
            } else {
                reference = got;
            }
            if bench {
                let mut sorted = samples.clone();
                sorted.sort_unstable();
                let median = sorted[sorted.len() / 2] as f64;
                eprintln!(
                    "{enc:?} {cols}x{rows} {blocks:?} {copies} copies x {sweeps}, {warmups} warmups, {:.2} GB/s {:.2} us per launch, group ns {samples:?}",
                    (matrix.data.size() * sweeps) as f64 / median,
                    median / (copies * sweeps) as f64 / 1000.
                );
            }
        }
        if !bench {
            // Seven inputs exercise both a full four-row tile and an
            // uneven tail. Powers of two keep the expected bits exact.
            let tile: Vec<_> = (0..7)
                .flat_map(|t| x.iter().map(move |v| v * (1u32 << t) as f32))
                .collect();
            input.upload(&tile)?;
            let mut layer = Layer::default();
            layer.device.insert("fixture".into(), matrix);
            layer.mm(&gpu, "fixture", input, output, 7)?;
            let mut got = vec![0f32; 7 * rows];
            output.read(&mut got)?;
            for (t, values) in got.chunks_exact(rows).enumerate() {
                ensure!(
                    reference
                        .iter()
                        .zip(values)
                        .all(|(a, b)| (a * (1u32 << t) as f32).to_bits() == b.to_bits()),
                    "{enc:?} tiled row {t} changed"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn xl_layout_validation() -> Result<()> {
    use quant::ExpertLayout;
    for (gate, down, pages) in [
        (IQ4_XS, Q4_K, 416),
        (IQ3_S, Q4_K, 364),
        (Q4_K, Q5_K, 464),
        (Q4_K, Q6_K, 498),
        (Q5_K, Q6_K, 562),
        (Q5_K, Q5_K, 528),
        (Q6_K, Q6_K, 630),
        (Q8_0, Q8_0, 816),
        (Q8_K, Q8_K, 876),
    ] {
        let layout = ExpertLayout::new(gate, gate, down)?;
        assert_eq!(layout.strides().iter().sum::<usize>(), pages * 4096);
    }
    for (triple, pages) in [
        ([IQ3_XXS, IQ3_XXS, IQ3_S], [98, 98, 110]),
        ([IQ3_S, IQ3_S, IQ4_XS], [110, 110, 136]),
        ([Q4_K, Q5_K, Q6_K], [144, 176, 210]),
        ([IQ1_S, BF16, NVFP4], [50, 512, 144]),
    ] {
        let [gate, up, down] = triple;
        let strides = ExpertLayout::new(gate, up, down)?.strides();
        assert_eq!(strides, pages.map(|n| n * 4096), "{triple:?}");
    }
    assert_eq!(
        ExpertLayout::new(TQ1_0, IQ3_S, Q6_K).is_ok(),
        cfg!(feature = "matrix-trial")
    );
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_embeddings() -> Result<()> {
    use crate::resident::operators::tests::formats::{FORMATS, fixture};
    assert!(Tokens::inline(&[]).is_err() && Tokens::inline(&[0; 5]).is_err());
    let mut gpu = Gpu::open()?;
    for enc in FORMATS {
        let (raw, reference) = fixture(enc, 2048, 4)?;
        let table = gpu.alloc(raw.len())?;
        let name = "token_embd.weight";
        let dims = vec![2048, 4];
        let tensor = Tensor {
            name: name.into(),
            stored_bytes: enc.bytes(&dims)?,
            dims,
            role: Role::Decoder,
            encoding: enc,
            layout: spud_format::layout::Layout::BlockLe,
            source: 0,
            offset: 0,
            sha256: String::new(),
        };
        let mut layer = Layer::default();
        let matrix = Matrix::view(&tensor, name, kind(&tensor)?, table, true);
        assert!(matrix.blocks.is_none());
        matrix.upload(&mut raw.as_slice(), &mut vec![0; 65536])?;
        layer.device.insert(name.into(), matrix);
        let ids = gpu.alloc(8)?;
        ids.upload(&[2u32, 1])?;
        let out = gpu.alloc(2 * 8192 * 4)?;
        layer.embed(&gpu, Tokens::Rows(ids, 2), out)?;
        let mut result = vec![0f32; 2 * 8192];
        out.read(&mut result)?;
        for (i, row) in result.as_chunks::<8192>().0.iter().enumerate() {
            assert!(
                row.as_slice() == reference[(2 - i) * 2048..(3 - i) * 2048].repeat(4),
                "{enc:?}"
            );
        }
        layer.embed(&gpu, Tokens::One(0), out)?;
        out.read(&mut result[..8192])?;
        assert!(result[..8192] == reference[..2048].repeat(4));
        let window = gpu.alloc(4 * 8192 * 4)?;
        let mut rows = vec![0f32; 4 * 8192];
        for n in 2..=4 {
            let ids = &[2u32, 1, 3, 0][..n];
            layer.embed(&gpu, Tokens::inline(ids)?, window)?;
            window.read(&mut rows[..n * 8192])?;
            for (i, &id) in ids.iter().enumerate() {
                let start = id as usize * 2048;
                assert!(
                    rows[i * 8192..(i + 1) * 8192] == reference[start..start + 2048].repeat(4),
                    "{enc:?} inline row {i}/{n}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn host_weight_ranges_seek_and_reject_truncation() -> Result<()> {
    let mut file = std::io::Cursor::new(b"abcDEFxyz");
    let mut dst = [0; 3];
    read_weight_range(&mut file, 3, &mut dst)?;
    assert_eq!(&dst, b"DEF");
    read_weight_range(&mut file, 0, &mut dst)?;
    assert_eq!(&dst, b"abc");
    assert!(read_weight_range(&mut file, 7, &mut dst).is_err());
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn mapped_weight_reader_initializes_only_complete_ranges() -> Result<()> {
    let _gpu = Gpu::open()?;
    let mut file = std::fs::File::open("Cargo.toml")?;
    let expected = std::fs::read("Cargo.toml")?;
    let mut slot = super::super::gpu::WeightBuffer::new(16, true)?;
    slot.read(&mut file, 3)?;
    assert_eq!(&*slot.finish()?, &expected[3..19]);
    let mut short = super::super::gpu::WeightBuffer::new(16, true)?;
    assert!(short.read(&mut file, expected.len() as u64 - 1).is_err());
    assert!(short.finish().is_err());
    Ok(())
}
