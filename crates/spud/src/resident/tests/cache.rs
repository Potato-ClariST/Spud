//! Quantized cache and sparse attention oracle checks.
use super::*;

#[test]
#[ignore = "requires native gfx1201"]
fn device_parallel_index_pages() -> Result<()> {
    let mut g = Gpu::open()?;
    let input = (0..8192 * 128)
        .map(|i| ((i * 29 % 109) as f32 - 57.) / 19.)
        .collect::<Vec<_>>();
    let raw = g.alloc(input.len() * 4)?;
    raw.upload(&input)?;
    let pending = g.alloc(128 * 4)?;
    let blocks = g.alloc(2052 * 128 * 4)?;
    for pos in 4usize..8 {
        for count in [5usize, 8, 9, 13, 1027, 8192] {
            let complete = (pos + count) / 4 - pos / 4;
            let run = |ctas: usize| -> Result<Vec<u32>> {
                pending.upload(&input[..128])?;
                blocks.clear()?;
                g.launch(
                    c"compress",
                    ctas,
                    128,
                    &mut [
                        raw.into(),
                        pending.into(),
                        blocks.into(),
                        u32::try_from(pos)?.into(),
                        u32::try_from(count)?.into(),
                        crate::resident::gpu::Argument::Buffer(0),
                        crate::resident::gpu::Argument::Buffer(0),
                        crate::resident::gpu::Argument::Buffer(0),
                        crate::resident::gpu::Argument::Buffer(0),
                        crate::resident::gpu::Argument::Buffer(0),
                        crate::resident::gpu::Argument::Buffer(0),
                        crate::resident::gpu::Argument::Buffer(0),
                        crate::resident::gpu::Argument::Buffer(0),
                    ],
                )?;
                let mut result = vec![0u32; (complete + 4) * 128];
                pending.read(&mut result[..128])?;
                blocks.read(&mut result[128..])?;
                Ok(result)
            };
            ensure!(
                run(1)? == run(complete.max(1))?,
                "page mismatch at {pos}+{count}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_q4_values() -> Result<()> {
    check_4bit_cache(false)
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_nvfp4_cache() -> Result<()> {
    check_4bit_cache(true)
}

fn check_4bit_cache(nv: bool) -> Result<()> {
    let mut g = Gpu::open()?;
    let (stride, store, loads) = if nv {
        (
            plan::KvValue::Nvfp4.row_bytes(),
            c"store_kv_nvfp4",
            [c"gqa8_nvfp4", c"gqa8_nvfp4_packed"],
        )
    } else {
        (
            plan::KvValue::Q4.row_bytes(),
            c"store_kv_q4",
            [c"gqa8_v4", c"gqa8_v4_packed"],
        )
    };
    let mut tile = vec![0f32; 17 * 1024];
    let mut samples = Vec::new();
    let mut values = Vec::new();
    for i in 0..17 {
        let mut row: Vec<_> = (0..1024)
            .map(|j| (((j * 17 + i * 23) % 113) as f32 - 56.) / 32.)
            .collect();
        row[512..544].fill(0.);
        row[544..549].copy_from_slice(&[7., -1.5, 2.5, -3.5, 0.5]);
        if nv {
            row[16..24].copy_from_slice(&[0.25, -0.75, 1.25, 1.75, 2.5, -3.5, 5., 6.]);
            row[32..48].fill(0.001);
            row[48..64].fill(0.01171875);
        }
        for side in 0..2 {
            let offset = (side * 17 + i) * 512;
            tile[offset..offset + 512].copy_from_slice(&row[side * 512..(side + 1) * 512]);
        }
        if nv {
            let mut encoded = Vec::new();
            for head in row.as_chunks_mut::<256>().0 {
                encoded.extend(spud_reference::quant::roundtrip_nvfp4(head)?);
            }
            values.push(encoded);
        } else {
            roundtrip_q8(&mut row[..512])?;
            values.push(spud_reference::quant::roundtrip_q4(&mut row[512..])?);
        }
        samples.push(row);
    }
    let input = g.alloc(tile.len() * 4)?;
    input.upload(&tile)?;
    let cache = g.alloc(2055 * stride)?;
    let control = g.alloc(17 * 1088)?;
    cache.clear()?;
    grid!(g, store, 32, 17, 32, input, cache, 1u32);
    store_q8(&g, input, control, 0, 17)?;
    let mut raw = vec![0u8; 19 * stride];
    let mut q8 = vec![0u8; 17 * 1088];
    cache.read(&mut raw)?;
    control.read(&mut q8)?;
    assert!(
        raw[..stride]
            .iter()
            .chain(&raw[18 * stride..])
            .all(|&v| v == 0)
    );
    for (i, v) in values.iter().enumerate() {
        let row = &raw[(i + 1) * stride..(i + 2) * stride];
        if nv {
            assert_eq!(row, v);
        } else {
            assert_eq!(&row[..544], &q8[i * 1088..i * 1088 + 544]);
            assert_eq!(&row[544..], v);
        }
    }
    cache.upload(&raw[stride..18 * stride].repeat(121)[..2055 * stride])?;
    let q: Vec<_> = (0..8192)
        .map(|j| ((j * 23 % 101) as f32 - 50.) / 128.)
        .collect();
    let query = g.alloc(q.len() * 4)?;
    query.upload(&q)?;
    let positions = g.alloc(2052 * 4)?;
    let mut ids: Vec<u32> = (0..2048).chain(2052..2055).collect();
    ids.push(0);
    positions.upload(&ids)?;
    let partials = g.alloc(16 * 32 * 264 * 4)?;
    let out = g.alloc(4096 * 4)?;
    let run = |tokens: u32, splits: usize| -> Result<Vec<f32>> {
        let mut scalar = vec![0f32; 4096];
        let mut packed = vec![0f32; 4096];
        for (kernel, dst) in [(loads[0], &mut scalar), (loads[1], &mut packed)] {
            partials.clear()?;
            out.clear()?;
            grid!(
                g,
                kernel,
                2 * splits,
                1,
                32,
                query,
                cache,
                positions,
                tokens,
                u32::from(tokens <= 2051),
                partials
            );
            crate::resident::gqa::merge(&g, query, partials, splits, out, 1)?;
            out.read(dst)?;
        }
        ensure!(
            scalar
                .iter()
                .zip(&packed)
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
        );
        Ok(packed)
    };
    for n in [1, 7, 16, 17, 2055] {
        let expected = attention_oracle(&q, &samples, &ids[..n.min(2051)]);
        for splits in [1, 8, 32] {
            let got = run(n as u32, splits)?;
            ensure!(got.iter().all(|x| x.is_finite()) && relative(&expected, &got) < 1e-3);
        }
    }
    for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX] {
        let mut row = samples[0].clone();
        row[512] = invalid;
        input.upload(&row)?;
        cache.upload(&raw[stride..2 * stride])?;
        launch!(g, store, 32, 32, input, cache, 0u32);
        let got = run(1, 1)?;
        let group = if nv { 16 } else { 32 };
        if nv && invalid.is_finite() {
            // The largest value of the format: scale 448 times six.
            let largest = 448. * 6. / (1. + (-q[256]).exp());
            ensure!(got.iter().all(|x| x.is_finite()) && (got[0] - largest).abs() < 0.1);
        } else {
            ensure!(
                got[..group].iter().all(|x| x.is_nan())
                    && got[2048..].iter().all(|x| x.is_finite())
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_sparse_and_cache() -> Result<()> {
    let mut gpu = Gpu::open()?;
    // Make the 513th block the only positive score, with a second head
    // contributing a negative dot product. ReLU must precede summation.
    let mut keys = vec![0f32; 513 * 128];
    keys[512 * 128] = 4.;
    let mut q = [0f32; 512];
    q[0] = 2.;
    q[128] = -3.;
    let k = gpu.alloc(keys.len() * 4)?;
    let query = gpu.alloc(8192 * 4)?;
    let scores = gpu.alloc(513 * 4)?;
    k.upload(&keys)?;
    query.upload(&q)?;
    launch!(gpu, c"index_scores", 129, 128, k, query, scores, 513u32);
    let mut result = [0f32; 513];
    scores.read(&mut result)?;
    assert_eq!(result[512], 8.);
    assert_eq!(&result[..512], &[0.; 512]);
    let keep = selected(&result, 2055);
    let indices = gpu.alloc(2052 * 4)?;
    select_whole(&gpu, scores, 513, indices, 2055, 1)?;
    let mut actual = vec![0u32; 2052];
    indices.read(&mut actual)?;
    assert_eq!(&actual[..2051], &keep);
    assert_eq!(actual[2051], 0);

    // Distinct K/V patterns, two heads, repeated and zero groups. Compare
    // actual stored bytes after dequantization with the scalar Q8 oracle.
    let kv = gpu.alloc(1024 * 4)?;
    let cache = gpu.alloc(2055 * 1088)?;
    let mut samples = Vec::new();
    for i in 0..17 {
        let mut row: Vec<_> = (0..1024)
            .map(|j| (((j * 17 + i * 23) % 113) as f32 - 56.) / 32.)
            .collect();
        row[..32].fill(0.);
        row[32..37].copy_from_slice(&[127., -1.5, 2.5, -3.5, 0.5]);
        kv.upload(&row)?;
        store_q8(&gpu, kv, cache, i, 1)?;
        roundtrip_q8(&mut row)?;
        samples.push(row);
    }
    let mut encoded = vec![0u8; 17 * 1088];
    cache.read(&mut encoded)?;
    let mut expanded = [0.; 32];
    for (i, b) in encoded.as_chunks::<34>().0.iter().enumerate() {
        quant::block(Encoding::Q8_0, b, &mut expanded)?;
        assert_eq!(
            &expanded,
            samples[i / 32].as_chunks::<32>().0.get(i % 32).unwrap()
        );
    }
    cache.upload(&encoded.repeat(121)[..2055 * 1088])?;
    let q: Vec<_> = (0..8192)
        .map(|j| ((j * 23 % 101) as f32 - 50.) / 128.)
        .collect();
    query.upload(&q)?;
    let y = gpu.alloc(4096 * 4)?;
    let mut got = vec![0f32; 4096];
    assert!(attend(&gpu, query, cache, indices, [0, 1], false, y).is_err());
    assert!(attend(&gpu, query, cache, indices, [2051, 2], false, y).is_err());
    assert!(attend(&gpu, query, cache, indices, [2048, 2], true, y).is_err());
    let partials = gpu.alloc(16 * 32 * 264 * 4)?;
    let compare_gqa8 = |n: usize, splits: usize| -> Result<Vec<f32>> {
        let mut expected = vec![0f32; 4096];
        let mut packed = vec![0f32; 4096];
        let mut tile = vec![0f32; 4096];
        for (kernel, values) in [
            (c"gqa8", &mut expected),
            (c"gqa8_packed", &mut packed),
            (c"gqa8_tile", &mut tile),
        ] {
            partials.clear()?;
            y.clear()?;
            grid!(
                gpu,
                kernel,
                2 * splits,
                1,
                32,
                query,
                cache,
                indices,
                if n == keep.len() { 2055u32 } else { n as u32 },
                u32::from(n != keep.len()),
                partials
            );
            crate::resident::gqa::merge(&gpu, query, partials, splits, y, 1)?;
            y.read(values)?;
        }
        for got in [&packed, &tile] {
            assert!(
                got.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
            );
        }
        Ok(packed)
    };
    for n in (1..=7).chain([keep.len()]) {
        y.clear()?;
        attend(&gpu, query, cache, indices, [n, 1], n == keep.len(), y)?;
        y.read(&mut got)?;
        let expected = attention_oracle(&q, &samples, &keep[..n]);
        let e = relative(&expected, &got);
        assert!(e < 1e-5, "attention {n} positions: {e}");
        for splits in [1, 8, 32] {
            let got = compare_gqa8(n, splits)?;
            assert!(got.iter().all(|v| v.is_finite()));
            // Diagnostic only across FP16 and FP32. Verify both KV heads
            // affect their own groups using the Q8 oracle's direction.
            eprintln!(
                "GQA8 {n} positions, {splits} splits, relative L2 {}",
                relative(&expected, &got)
            );
            for (a, b) in expected
                .as_chunks::<2048>()
                .0
                .iter()
                .zip(got.as_chunks::<2048>().0.iter())
            {
                assert!(a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() > 0.);
            }
        }
    }
    for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        cache.upload(&encoded)?;
        for channel in [32, 256] {
            let mut bad = q.clone();
            bad[channel] = invalid;
            query.upload(&bad)?;
            compare_gqa8(2, 1)?;
            y.clear()?;
            attend(&gpu, query, cache, indices, [2, 1], false, y)?;
            y.read(&mut got)?;
            assert!(got[..256].iter().any(|x| x.is_nan()));
            assert!(got[256..].iter().all(|x| x.is_finite()));
        }
        query.upload(&q)?;
        for offset in [0, 512] {
            let mut bad = samples[0].clone();
            bad[offset] = invalid;
            kv.upload(&bad)?;
            cache.upload(&encoded)?;
            store_q8(&gpu, kv, cache, 0, 1)?;
            compare_gqa8(2, 1)?;
            y.clear()?;
            attend(&gpu, query, cache, indices, [2, 1], false, y)?;
            y.read(&mut got)?;
            assert!(got[..32].iter().all(|x| x.is_nan()));
            assert!(got[2048..].iter().all(|x| x.is_finite()));
        }
    }
    Ok(())
}

fn attention_oracle(q: &[f32], samples: &[Vec<f32>], keep: &[u32]) -> Vec<f32> {
    let mut expected = Vec::new();
    for (h, pair) in q.as_chunks::<512>().0.iter().enumerate() {
        let base = h / 8 * 256;
        let mut sums = [0.; 256];
        let mut mass = 0.;
        for &p in keep {
            let row = &samples[p as usize % samples.len()];
            let score: f64 = (0..256)
                .map(|j| pair[j] as f64 * row[base + j] as f64)
                .sum();
            let w = (score / 16.).exp();
            mass += w;
            for j in 0..256 {
                sums[j] += w * row[512 + base + j] as f64;
            }
        }
        for j in 0..256 {
            expected.push((sums[j] / mass / (1. + (-pair[256 + j] as f64).exp())) as f32);
        }
    }
    expected
}
