use super::*;

#[test]
fn packed_tile_threshold_and_verifier_reduction_order() {
    for (rows, splits) in [
        (1, 32),
        (2, 32),
        (3, 32),
        (7, 19),
        (8, 16),
        (4096, 1),
        (8192, 1),
    ] {
        let q = Gqa8 {
            format: KvValue::Q8,
            first: 2052,
            rows,
            dense_rows: 0,
        };
        assert_eq!(q.splits(false), splits);
        if rows <= 8 {
            assert_eq!(q.splits(true), 32);
        }
        assert_eq!(q.kernel(false), c"gqa8");
        assert_eq!(
            q.kernel(true),
            if rows < 8 {
                c"gqa8_packed"
            } else {
                c"gqa8_tile_half"
            }
        );
        for (format, plain, packed) in [
            (KvValue::Q4, c"gqa8_v4", c"gqa8_v4_packed"),
            (KvValue::Nvfp4, c"gqa8_nvfp4", c"gqa8_nvfp4_packed"),
        ] {
            let other = Gqa8 { format, ..q };
            assert_eq!(other.kernel(false), plain);
            assert_eq!(other.kernel(true), packed);
        }
    }
}

#[test]
fn dense_prefix_consumes_no_selection_rows() {
    let q = Gqa8 {
        format: KvValue::Q8,
        first: 2051,
        rows: 1,
        dense_rows: 1,
    };
    assert_eq!(q.position_words(), 0);
    let mixed = Gqa8 { rows: 4, ..q };
    assert_eq!(mixed.position_words(), 3 * 2052);
    let sparse = Gqa8 {
        first: 2052,
        dense_rows: 0,
        ..q
    };
    assert_eq!(sparse.position_words(), 2052);
    let short = Gqa8 { first: 16, ..q };
    assert_eq!(short.splits(false), 1);
    let crossed = Gqa8 {
        rows: 2,
        dense_rows: 2,
        ..short
    };
    assert_eq!(crossed.splits(false), 2);
    assert_eq!(crossed.splits(true), 2);
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_gqa8_octet() -> Result<()> {
    use std::time::Instant;
    const N: usize = 1024;
    let mut g = Gpu::open()?;
    let q = g.alloc(8192 * 4 * N)?;
    let cache = g.alloc(1088 * 65536)?;
    let ids = g.alloc(N * 2052 * 4)?;
    let dst = g.alloc(N * 16 * 264 * 4)?;
    let input: Vec<_> = (0..8192 * N)
        .map(|i| ((i * 23 % 101) as f32 - 50.) / 128.)
        .collect();
    q.upload(&input)?;
    let mut bytes = vec![0u8; cache.size()];
    for (i, block) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        let scale = (i * 877 % 0x2400) as u16;
        block[..2].copy_from_slice(&scale.to_le_bytes());
        for (j, v) in block[2..].iter_mut().enumerate() {
            *v = (i * 71 + i / 313 + j * 17) as u8;
        }
    }
    cache.upload(&bytes)?;
    let mut pos = vec![0u32; N * 2052];
    for (r, row) in pos.as_chunks_mut::<2052>().0.iter_mut().enumerate() {
        for (j, p) in row[..2048 + r % 4].iter_mut().enumerate() {
            *p = ((j / 4 * 433 + r * 151) % 16000 * 4 + j % 4) as u32;
        }
    }
    ids.upload(&pos)?;
    let kernels = [c"gqa8_tile", c"gqa8_tile_half"];
    let run = |kernel| -> Result<()> {
        grid!(g, kernel, 2, N, 32, q, cache, ids, 64000u32, 0u32, dst);
        Ok(())
    };
    let mut expected = vec![0u32; dst.size() / 4];
    let mut actual = expected.clone();
    dst.clear()?;
    run(kernels[0])?;
    dst.read(&mut expected)?;
    dst.clear()?;
    run(kernels[1])?;
    dst.read(&mut actual)?;
    ensure!(expected == actual, "different GQA8 partials");
    // The prompt variant adds in another order.
    dst.clear()?;
    run(c"gqa8_tile_fast")?;
    dst.read(&mut actual)?;
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in expected.iter().zip(&actual) {
        let [a, b] = [a, b].map(|&v| f64::from(f32::from_bits(v)));
        num += (a - b).powi(2);
        den += a * a;
    }
    ensure!(
        (num / den).sqrt() < 1e-4,
        "GQA8 error {:e}",
        (num / den).sqrt()
    );
    eprintln!("GQA8 fast error {:.1e}", (num / den).sqrt());
    let kernels = [c"gqa8_tile_half", c"gqa8_tile_fast"];
    let mut times = [vec![], vec![]];
    for i in 0..7 {
        for j in 0..2 {
            let idx = (i + j) % 2;
            g.sync()?;
            let start = Instant::now();
            for _ in 0..4 {
                run(kernels[idx])?;
            }
            g.sync()?;
            times[idx].push(start.elapsed().as_micros() / 4);
        }
    }
    eprintln!(
        "GQA8 us {:?}",
        times.map(|mut t| {
            t.sort();
            t[3]
        })
    );
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_gqa8_dispatch_matches_legacy() -> Result<()> {
    const FIRST: u32 = 2049;
    const DENSE: usize = 3;
    let mut g = Gpu::open()?;
    g.policy.packed_kv = true;
    let query = g.alloc(8 * 8192 * 4)?;
    let cache = g.alloc(2056 * 1088)?;
    let positions = g.alloc((8 - DENSE) * 2052 * 4)?;
    let partials = g.alloc(8 * 16 * 32 * 264 * 4)?;
    let y = g.alloc(8 * 4096 * 4)?;
    // GQA only inspects window presence. Keep its nine views disjoint.
    let versions = g.alloc(9 * 4)?;
    let window = (
        versions.floats(0, 1),
        std::array::from_fn(|i| versions.floats(i + 1, 1)),
    );

    let q: Vec<_> = (0..8 * 8192)
        .map(|j| ((j * 23 % 101) as f32 - 50.) / 128.)
        .collect();
    query.upload(&q)?;
    let mut bytes = vec![0u8; cache.size()];
    for (i, block) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        block[..2].copy_from_slice(&(0x2000 + (i % 512) as u16).to_le_bytes());
        for (j, v) in block[2..].iter_mut().enumerate() {
            *v = (i * 71 + i / 313 + j * 17) as u8;
        }
    }
    cache.upload(&bytes)?;
    drop(bytes);
    // The first sparse query sees 2052 tokens. Select the last 512
    // complete groups of four, followed by each row's causal tail.
    let mut ids = vec![0u32; (8 - DENSE) * 2052];
    for (r, row) in ids.as_chunks_mut::<2052>().0.iter_mut().enumerate() {
        let tokens = FIRST as usize + DENSE + r;
        let count = 2048 + tokens % 4;
        for (i, id) in row[..count].iter_mut().enumerate() {
            *id = (tokens - count + i) as u32;
        }
    }
    positions.upload(&ids)?;
    // Freeze the original grids independently of kernel() and splits().
    for (rows, verify, kernel, splits, flagged) in [
        (3, true, c"gqa8_tile", 32usize, false),
        (4, true, c"gqa8_tile", 32, false),
        (7, false, c"gqa8_tile", 19, false),
        (7, true, c"gqa8_tile", 32, true),
        (8, false, c"gqa8_tile", 16, false),
        (8, true, c"gqa8_tile", 32, false),
        (8, false, c"gqa8_tile", 16, true),
    ] {
        g.window = verify.then_some(window);
        // Toggle the second sparse row only.
        positions
            .part((2052 + 2051) * 4, 4)
            .upload(&[u32::from(flagged)])?;
        let mut expected = vec![0f32; rows * 4096];
        let mut actual = expected.clone();
        grid!(
            g,
            kernel,
            splits * 2,
            rows,
            32,
            query,
            cache,
            positions,
            FIRST,
            DENSE as u32,
            partials
        );
        merge(&g, query, partials, splits, y, rows)?;
        y.read(&mut expected)?;
        partials.clear()?;
        y.clear()?;
        Gqa8 {
            format: KvValue::Q8,
            first: FIRST,
            rows,
            dense_rows: DENSE,
        }
        .launch(
            &g,
            query,
            cache,
            positions,
            partials,
            super::Output::Rows(y),
        )?;
        y.read(&mut actual)?;
        assert!(expected.iter().any(|x| x.is_finite() && *x != 0.));
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            let valid = if flagged && i / 4096 == DENSE + 1 {
                a.is_nan() && b.is_nan()
            } else {
                a.is_finite() && a.to_bits() == b.to_bits()
            };
            assert!(
                valid,
                "rows={rows} verify={verify} flagged={flagged} i={i} got={a} expected={b}"
            );
        }
    }
    Ok(())
}
