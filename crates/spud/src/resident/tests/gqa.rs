//! Grouped-query attention benchmarks.
use super::*;

// Use one causal, chronological selection for both benchmarks.
// Sample a different complete block in each of 512 equal ranges.
fn gqa_positions(positions: Span, first: usize, rows: usize) -> Result<()> {
    let mut ids = vec![0u32; rows * 2052];
    for (t, row) in ids.as_chunks_mut::<2052>().0.iter_mut().enumerate() {
        let tokens = first + t;
        let span = tokens / 4 / 512;
        for (b, group) in row[..2048].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let block = b * span + (t * 71 + b * 23) % span;
            for (i, pos) in group.iter_mut().enumerate() {
                *pos = (4 * block + i) as u32;
            }
        }
        for i in 0..tokens % 4 {
            row[2048 + i] = (tokens / 4 * 4 + i) as u32;
        }
    }
    positions.upload(&ids)
}

fn gqa_launch(
    g: &Gpu,
    kernel: &'static std::ffi::CStr,
    [query, cache, positions, partials, output]: [Span; 5],
    first: usize,
    rows: usize,
    splits: usize,
) -> Result<()> {
    grid!(
        g,
        kernel,
        2 * splits,
        rows,
        32,
        query,
        cache,
        positions,
        first as u32,
        0u32,
        partials
    );
    crate::resident::gqa::merge(g, query, partials, splits, output, rows)?;
    Ok(())
}

#[test]
#[ignore = "native gfx1201 grouped attention benchmark"]
fn measure_gqa8_groups() -> Result<()> {
    use std::time::Instant;
    let mut g = Gpu::open()?;
    const N: usize = 4096;
    let query = g.alloc(N * 8192 * 4)?;
    let cache = g.alloc(262144 * 1088)?;
    let positions = g.alloc(N * 2052 * 4)?;
    let partials = g.alloc(N * 16 * 4 * 264 * 4)?;
    let y = g.alloc(N * 4096 * 4)?;
    let q: Vec<_> = (0..N * 8192)
        .map(|j| ((j * 23 % 101) as f32 - 50.) / 128.)
        .collect();
    query.upload(&q)?;
    let mut bytes = vec![0u8; cache.size()];
    for (i, block) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        block[..2].copy_from_slice(&(0x2000 + (i % 2048) as u16).to_le_bytes());
        for (j, v) in block[2..].iter_mut().enumerate() {
            *v = (i * 71 + i / 313 + j * 17) as u8;
        }
    }
    cache.upload(&bytes)?;
    for depth in [32768usize, 261632] {
        let first = depth - N + 1;
        gqa_positions(positions, first, N)?;
        for splits in [1usize, 2, 4] {
            let mut samples = [vec![], vec![], vec![]];
            let mut expected = vec![0f32; N * 4096];
            let mut got = expected.clone();
            g.sync()?;
            for round in 0..6 {
                // Round 0 runs gqa8 first and compares the others against it.
                for index in [round % 3, (round + 1) % 3, (round + 2) % 3] {
                    let kernel = [c"gqa8", c"gqa8_packed", c"gqa8_tile"][index];
                    if round == 0 {
                        // The merge turns empty partial rows into NaN.
                        partials.clear()?;
                        y.clear()?;
                        g.sync()?;
                    }
                    let start = Instant::now();
                    gqa_launch(
                        &g,
                        kernel,
                        [query, cache, positions, partials, y],
                        first,
                        N,
                        splits,
                    )?;
                    g.sync()?;
                    if round != 0 {
                        samples[index].push(start.elapsed().as_micros());
                    } else if index == 0 {
                        y.read(&mut expected)?;
                    } else {
                        y.read(&mut got)?;
                        assert!(
                            got.iter()
                                .zip(&expected)
                                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
                        );
                    }
                }
            }
            eprintln!("depth={depth} splits={splits} scalar/packed/tile us={samples:?}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "native gfx1201 cache format comparison"]
fn measure_gqa8_formats() -> Result<()> {
    // Fixed operands, no allocator, selection or host uploads in the timer.
    // Rotate format order and fence each group once using the host clock.
    let mut g = Gpu::open()?;
    const N: usize = 4096;
    const DEPTH: usize = 261632;
    let q = g.alloc(N * 8192 * 4)?;
    let input = g.alloc(N * 1024 * 4)?;
    let positions = g.alloc(N * 2052 * 4)?;
    let partials = g.alloc(N * 16 * 264 * 4)?;
    let out = g.alloc(N * 4096 * 4)?;
    for span in [q, input] {
        let samples: Vec<f32> = (0..span.size() / 4)
            .map(|i| ((i * 37 % 509) as f32 - 254.) / 256.)
            .collect();
        span.upload(&samples)?;
    }
    let mut cases = Vec::new();
    for (format, store, load) in [
        (plan::KvValue::Q8, None, c"gqa8_packed"),
        (plan::KvValue::Q4, Some(c"store_kv_q4"), c"gqa8_v4_packed"),
        (
            plan::KvValue::Nvfp4,
            Some(c"store_kv_nvfp4"),
            c"gqa8_nvfp4_packed",
        ),
    ] {
        let cache = g.alloc(262144 * format.row_bytes())?;
        for start in (0..262144).step_by(N) {
            match store {
                Some(store) => grid!(g, store, 32, N, 32, input, cache, start as u32),
                None => store_q8(&g, input, cache, start, N)?,
            }
        }
        cases.push((format, cache, load));
    }
    for (rows, splits, repeat) in [(1, 32, 128), (3, 32, 128), (N, 1, 1)] {
        let first = DEPTH - rows + 1;
        gqa_positions(positions, first, rows)?;
        g.sync()?;
        let mut times = [vec![], vec![], vec![]];
        for pass in 0..7 {
            for i in 0..3 {
                let index = (i + pass) % 3;
                let (_, cache, kernel) = cases[index];
                if pass == 0 {
                    partials.clear()?;
                    out.clear()?;
                    g.sync()?;
                }
                let start = std::time::Instant::now();
                for _ in 0..repeat {
                    gqa_launch(
                        &g,
                        kernel,
                        [q, cache, positions, partials, out],
                        first,
                        rows,
                        splits,
                    )?;
                }
                g.sync()?;
                let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(repeat);
                if pass > 0 {
                    times[index].push(us);
                } else {
                    let mut values = vec![0f32; rows * 4096];
                    out.read(&mut values)?;
                    ensure!(values.as_chunks::<4096>().0.iter().all(|row| {
                        row.iter().all(|v| v.is_finite()) && row.iter().any(|&v| v != 0.)
                    }));
                }
            }
        }
        for (samples, (format, _, _)) in times.iter().zip(&cases) {
            eprintln!(
                "attention {}",
                serde_json::json!({"format":format,"rows":rows,
                "splits":splits,"repeat":repeat,"us":samples})
            );
        }
    }
    Ok(())
}
