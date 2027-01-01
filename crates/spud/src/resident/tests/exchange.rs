//! Decode exchange and sparse score tiles.
use super::*;
use crate::resident::operators::mix::{Mix, Order, Sink};

#[test]
#[ignore = "requires native gfx1201"]
fn device_decode_exchange() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut exchange = Exchange::new(1, true)?;
    let mailbox = exchange.address().unwrap();
    let input = g.alloc(2304 * 4)?;
    let routed = g.alloc(8 * 2048 * 4)?;
    let shared = g.alloc(2048 * 4)?;
    let gate = g.alloc(4)?;
    let weights = g.alloc(16 * 4)?;
    let output = g.alloc(8192 * 4)?;
    let code = g.alloc(260 * 4)?;
    let control = g.alloc(2048 * 4)?;
    let values = (0..2048 * 8)
        .map(|i| (i as f32 - 6500.) / 2200.)
        .collect::<Vec<_>>();
    shared.upload(&values[..2048])?;
    gate.upload(&[0.685f32])?;
    let mut w = [0f32; 16];
    for i in 0..8 {
        w[i] = (i + 1) as f32 / 36.;
        w[8 + i] = ((i * 5 + 3) % 8) as f32;
    }
    weights.upload(&w)?;
    routed.upload(&values)?;
    let mix = Mix {
        rows: routed,
        far: None,
        order: Order::Placed,
        weights: (weights, 16),
        shared: Some((shared, 2048, gate)),
        n: 2048,
        top: 8,
    };
    mix.run(&g, 1, Sink::Rows(control))?;
    let mut baseline = [0f32; 2048];
    control.read(&mut baseline)?;
    // The same rows without the shared expert, and in router order.
    let plain = Mix {
        shared: None,
        ..mix
    };
    let ranked = g.alloc(8 * 2048 * 4)?;
    for j in 0..8 {
        let row = w[8 + j] as usize * 2048;
        ranked
            .floats(j * 2048, 2048)
            .upload(&values[row..row + 2048])?;
    }
    let mut rows = [[0f32; 2048]; 2];
    plain.run(&g, 1, Sink::Rows(output))?;
    output.read(&mut rows[0])?;
    output.clear()?;
    Mix {
        rows: ranked,
        order: Order::Router { pitch: 8 },
        ..plain
    }
    .run(&g, 1, Sink::Rows(output))?;
    output.read(&mut rows[1])?;
    for i in 0..2048 {
        let row = |j: usize| values[w[8 + j] as usize * 2048 + i];
        let sum = |start: f32, from: usize| (from..8).fold(start, |v, j| w[j].mul_add(row(j), v));
        let first = w[0] * row(0);
        assert_eq!(rows[0][i].to_bits(), sum(first, 1).to_bits());
        assert_eq!(rows[1][i].to_bits(), rows[0][i].to_bits());
        let first = values[i].mul_add(0.685, first);
        assert_eq!(baseline[i].to_bits(), sum(first, 1).to_bits());
    }
    for split in [1usize, 4, 7] {
        let second = g.alloc((8 - split) * 2048 * 4)?;
        second.upload(&values[split * 2048..])?;
        // Each row is in one buffer only.
        routed.clear()?;
        routed.upload(&values[..split * 2048])?;
        output.clear()?;
        Mix {
            far: Some((split, second)),
            ..mix
        }
        .run(&g, 1, Sink::Rows(output))?;
        let mut actual = [0f32; 2048];
        output.read(&mut actual)?;
        assert_eq!(actual.map(f32::to_bits), baseline.map(f32::to_bits));
    }
    code.floats(256, 4)
        .upload(&[0.625f32, 1.375, 1.712, 0.231])?;
    output.upload(&values[..8192])?;
    operators::hc::inject(&g, output, code, control, 1)?;
    let mut expected = [0f32; 8192];
    output.read(&mut expected)?;
    for device in 0..=8 {
        output.upload(&values[..8192])?;
        input.upload(&values[device..device + 2304])?;
        let host = exchange.receive(&g, input, None)?;
        assert_eq!(host[..2304], values[device..device + 2304]);
        let n = (8 - device) * 2048;
        host[2304..2304 + n].copy_from_slice(&values[device * 2048..]);
        host[2304 + n..2304 + n + 16].copy_from_slice(&w);
        routed.clear()?;
        if device > 0 {
            routed.upload(&values[..device * 2048])?;
        }
        Mix {
            far: Some((device, mailbox.floats(2304, n))),
            weights: (mailbox.floats(2304 + n, 16), 16),
            ..mix
        }
        .run(&g, 1, Sink::Streams(output, (code.floats(256, 4), 260)))?;
        let mut got = [0f32; 8192];
        output.read(&mut got)?;
        assert!(
            got.iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "split {device}"
        );
    }
    let router = g.alloc(256 * 2048 * 4)?;
    router.upload(
        &(0..256 * 2048)
            .map(|i| ((i * 71 % 503) as f32 - 251.) / 311.)
            .collect::<Vec<_>>(),
    )?;
    launch!(
        g,
        c"project",
        64,
        128,
        router,
        input,
        input.floats(2048, 256),
        256u32,
        2048u32,
        0u32,
        1u32,
        4u32
    );
    let host = exchange.receive(&g, input, None)?;
    let baseline = host[..2304].to_vec();
    host.fill(0.);
    let fused = exchange.receive(&g, input, Some(router))?;
    assert!(
        baseline
            .iter()
            .zip(fused)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // The fused device-only scores and shared gate use the same order.
    launch!(g, c"shared_gate", 1, 256, input, router, gate);
    let mut expected_gate = [0u32];
    gate.read(&mut expected_gate)?;
    gate.clear()?;
    launch!(
        g,
        c"routed_gate",
        33,
        256,
        input,
        router,
        control,
        router,
        gate
    );
    let mut got_gate = [0u32];
    let mut scores = [0u32; 256];
    gate.read(&mut got_gate)?;
    control.read(&mut scores)?;
    assert_eq!(got_gate, expected_gate);
    assert!(
        scores
            .iter()
            .copied()
            .eq(baseline[2048..].iter().map(|v| v.to_bits()))
    );
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_score_tile_tails() -> Result<()> {
    let mut g = Gpu::open()?;
    let count = 539usize;
    let rows = 7usize;
    let keys = g.alloc(count * 128 * 4)?;
    let query = g.alloc(rows * 512 * 4)?;
    let out = g.alloc((rows * count + 1) * 4)?;
    let values = |n: usize| {
        (0..n)
            .map(|i| ((i * 997 % 113) as f32 - 56.) / 57.)
            .collect::<Vec<_>>()
    };
    let mut k = values(count * 128);
    k[128 + 7] = f32::INFINITY;
    keys.upload(&k)?;
    // A NaN query lane must reach every score of its row through the butterfly.
    let mut q = values(rows * 512);
    q[5 * 512 + 2 * 128 + 37] = f32::NAN;
    query.upload(&q)?;
    let mut expected = vec![0f32; count * rows];
    grid!(
        g,
        c"index_scores",
        count.div_ceil(4),
        rows,
        128,
        keys,
        query,
        out,
        count as u32
    );
    out.read(&mut expected)?;
    let mut actual = vec![-1f32; count * rows + 1];
    out.upload(&actual)?;
    grid!(
        g,
        c"index_scores_tile",
        count.div_ceil(32),
        rows.div_ceil(4),
        256,
        keys,
        query,
        out,
        count as u32,
        rows as u32
    );
    out.read(&mut actual)?;
    assert_eq!(actual.pop(), Some(-1.));
    let mut single = vec![-1f32; count + 1];
    out.upload(&single)?;
    grid!(
        g,
        c"index_scores_single",
        count.div_ceil(32),
        1,
        256,
        keys,
        query,
        out,
        count as u32,
        1u32
    );
    out.read(&mut single)?;
    assert_eq!(single.pop(), Some(-1.));
    for (&a, &b) in single.iter().zip(&expected) {
        assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
    }
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        if i % count == 1 || i / count == 5 {
            assert!(a.is_nan() && b.is_nan());
        } else {
            assert!(a.is_finite() && a.to_bits() == b.to_bits(), "score {i}");
        }
    }
    Ok(())
}

// FP16 operands change rounding but not the score semantics. Bound each
// score by the operand rounding of its 512 products, propagate nonfinite
// keys and queries, and leave memory past the tile untouched.
#[test]
#[ignore = "requires native gfx1201"]
fn device_wmma_scores() -> Result<()> {
    let mut g = Gpu::open()?;
    let count = 1043usize;
    let rows = 77usize;
    let keys = g.alloc(count * 128 * 4)?;
    let query = g.alloc(rows * 512 * 4)?;
    let out = g.alloc((rows * count + 1) * 4)?;
    let mut seed = 977u32;
    let mut values = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / 8388608. - 1.) * 4.
            })
            .collect::<Vec<_>>()
    };
    let mut k = values(count * 128);
    let mut q = values(rows * 512);
    k[3 * 128 + 9] = f32::INFINITY;
    q[70 * 512 + 300] = f32::NAN;
    keys.upload(&k)?;
    query.upload(&q)?;
    let run =
        |name: &'static std::ffi::CStr, x: usize, y: usize, threads: usize| -> Result<Vec<f32>> {
            let mut scores = vec![-1f32; rows * count + 1];
            out.upload(&scores)?;
            grid!(
                g,
                name,
                x,
                y,
                threads,
                keys,
                query,
                out,
                count as u32,
                rows as u32
            );
            out.read(&mut scores)?;
            assert_eq!(scores.pop(), Some(-1.));
            Ok(scores)
        };
    let exact = run(
        c"index_scores_tile",
        count.div_ceil(32),
        rows.div_ceil(4),
        256,
    )?;
    let fp16 = run(
        c"index_scores_wmma",
        count.div_ceil(1024),
        rows.div_ceil(64),
        128,
    )?;
    let mut changed = 0;
    for r in 0..rows {
        for b in 0..count {
            let (a, e) = (fp16[r * count + b], exact[r * count + b]);
            if r == 70 || b == 3 {
                assert!(a.is_nan() && e.is_nan(), "row {r} block {b}");
                continue;
            }
            let bound = (0..512)
                .map(|i| (q[r * 512 + i] * k[b * 128 + i % 128]).abs())
                .sum::<f32>()
                * 2f32.powi(-10)
                + 1e-5;
            assert!(
                a.is_finite() && (a - e).abs() <= bound,
                "row {r} block {b}: {a} vs {e}, bound {bound}"
            );
            changed += usize::from(a.to_bits() != e.to_bits());
        }
    }
    assert!(changed > 0, "FP16 operands should round some scores");
    Ok(())
}

// Isolate the context-dependent part of prefill without loading a model.
// Synthetic keys and queries exercise the full score width and causal masks.
#[test]
#[ignore = "requires native gfx1201"]
fn measure_sparse_tile() -> Result<()> {
    let mut g = Gpu::open()?;
    const N: usize = 512;
    let keys = g.alloc(65536 * 128 * 4)?;
    let query = g.alloc(N * 512 * 4)?;
    let scores = g.alloc(N * 65536 * 4)?;
    let positions = g.alloc(N * 2052 * 4)?;
    let mut seed = 40571u32;
    for span in [keys, query] {
        let values = (0..span.size() / 4)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 - 8388608.) / 8388608.
            })
            .collect::<Vec<_>>();
        span.upload(&values)?;
    }
    let tiled = g.alloc(scores.size())?;
    let wide = g.alloc(scores.size())?;
    for count in [8192usize, 32768, 65536] {
        let start = 4 * count + 1 - N;
        let mut times = [vec![], vec![], vec![], vec![]];
        for _ in 0..6 {
            g.sync()?;
            let timer = std::time::Instant::now();
            grid!(
                g,
                c"index_scores",
                count.div_ceil(4),
                N,
                128,
                keys,
                query,
                scores,
                count as u32
            );
            g.sync()?;
            times[0].push(timer.elapsed().as_secs_f64() * 1000.);
            let timer = std::time::Instant::now();
            grid!(
                g,
                c"index_scores_tile",
                count.div_ceil(32),
                N.div_ceil(4),
                256,
                keys,
                query,
                tiled,
                count as u32,
                N as u32
            );
            g.sync()?;
            times[2].push(timer.elapsed().as_secs_f64() * 1000.);
            let timer = std::time::Instant::now();
            grid!(
                g,
                c"index_scores_wmma",
                count.div_ceil(1024),
                N.div_ceil(64),
                128,
                keys,
                query,
                wide,
                count as u32,
                N as u32
            );
            g.sync()?;
            times[3].push(timer.elapsed().as_secs_f64() * 1000.);
            let timer = std::time::Instant::now();
            select_whole(&g, scores, count, positions, start, N)?;
            g.sync()?;
            times[1].push(timer.elapsed().as_secs_f64() * 1000.);
        }
        eprintln!(
            "groups={count} score_ms={:?} select_ms={:?} tiled_ms={:?} wmma_ms={:?}",
            times[0], times[1], times[2], times[3]
        );
        // Uniform synthetic scores crowd the cutoff, so this overlap is a
        // pessimistic diagnostic rather than an acceptance threshold.
        let mut kept = 0;
        let mut total = 0;
        for row in [0, N / 2, N - 1] {
            let tokens = start + row;
            let mut exact = vec![0f32; tokens / 4];
            scores.floats(row * count, exact.len()).read(&mut exact)?;
            let mut fp16 = vec![0f32; exact.len()];
            wide.floats(row * count, fp16.len()).read(&mut fp16)?;
            let want: std::collections::HashSet<u32> =
                selected(&exact, tokens).into_iter().collect();
            let got = selected(&fp16, tokens);
            kept += got.iter().filter(|p| want.contains(p)).count();
            total += got.len();
        }
        eprintln!(
            "groups={count} wmma_selection_overlap={:.4}",
            kept as f64 / total as f64
        );
        for row in [0, 1, 2, 3, N - 1] {
            let tokens = start + row;
            let mut values = vec![0f32; tokens / 4];
            scores.floats(row * count, values.len()).read(&mut values)?;
            let mut other = vec![0f32; values.len()];
            tiled.floats(row * count, values.len()).read(&mut other)?;
            assert!(
                values
                    .iter()
                    .zip(other)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
            let mut got = vec![0u32; 2052];
            positions.floats(row * 2052, 2052).read(&mut got)?;
            assert!(values.iter().all(|s| s.is_finite()));
            assert_eq!(got[2051], 0);
            assert_eq!(selected(&values, tokens), got[..2048 + tokens % 4]);
        }
    }
    Ok(())
}

// Context-dependent work of one decode or verify step at one sparse layer:
// score every completed group, then select 512 of them. Microseconds per
// queued launch. Keys are reused across launches and stay in the last-level
// cache, so real decode reads them more slowly.
#[test]
#[ignore = "requires native gfx1201"]
fn measure_verify_selection() -> Result<()> {
    let mut g = Gpu::open()?;
    g.quant = Some(g.alloc(RADIX_ROWS * 4096)?);
    let keys = g.alloc(65536 * 128 * 4)?;
    let query = g.alloc(4 * 512 * 4)?;
    let scores = g.alloc(4 * 65536 * 4)?;
    let positions = g.alloc(4 * 2052 * 4)?;
    let mut seed = 40571u32;
    for span in [keys, query] {
        let values = (0..span.size() / 4)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 - 8388608.) / 8388608.
            })
            .collect::<Vec<_>>();
        span.upload(&values)?;
    }
    let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
        let mut t = vec![];
        for _ in 0..5 {
            g.sync()?;
            let timer = std::time::Instant::now();
            for _ in 0..64 {
                f()?;
            }
            g.sync()?;
            t.push(timer.elapsed().as_secs_f64() * 1e6 / 64.);
        }
        t.sort_by(f64::total_cmp);
        Ok(t[2])
    };
    for count in [4096usize, 8192, 32768, 65536] {
        let tokens = 4 * count + 1 - 3;
        for rows in [1usize, 2, 3] {
            let short = time(&|| {
                grid!(
                    g,
                    c"index_scores",
                    count.div_ceil(4),
                    rows,
                    128,
                    keys,
                    query,
                    scores,
                    count as u32
                );
                Ok(())
            })?;
            let tile = time(&|| {
                grid!(
                    g,
                    c"index_scores_tile",
                    count.div_ceil(32),
                    rows.div_ceil(4),
                    256,
                    keys,
                    query,
                    scores,
                    count as u32,
                    rows as u32
                );
                Ok(())
            })?;
            let pages = time(&|| select_whole(&g, scores, count, positions, tokens, rows))?;
            let radix = time(&|| select_rows(&g, scores, count, positions, tokens, rows))?;
            eprintln!(
                "groups={count} rows={rows} scores short={short:.1} tile={tile:.1} select pages={pages:.1} radix={radix:.1}"
            );
        }
    }
    Ok(())
}
