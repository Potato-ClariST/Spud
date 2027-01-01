//! Parallel prompt convolution against the serial kernel.
use super::*;
use std::time::Instant;

// Each case starts from the same tile, ring and streams. Both kernels must
// leave identical bytes in all three, for full and partial tiles, positions
// that wrap the ring and runs shorter than the ring.
#[test]
#[ignore = "requires native gfx1201"]
fn device_conv_runs() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut seed = 0x2545_f491u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 9) as f32 / 8388608.0 - 0.5) * 2f32.powi((seed % 9) as i32 - 4)
    };
    let mut tile = (0..8192 * 12288).map(|_| next()).collect::<Vec<_>>();
    let mut ring = (0..9 * 8192).map(|_| next()).collect::<Vec<_>>();
    let mut coeff = (0..4 * 8192).map(|_| next()).collect::<Vec<_>>();
    // Channel zero starts with four negative zero products. The serial
    // accumulator's initial +0 determines the sign of the GDN result.
    tile[0] = 0.;
    for row in ring.as_chunks_mut::<8192>().0 {
        row[0] = 0.;
    }
    coeff[..4].fill(-1.);
    let half = coeff
        .iter()
        .flat_map(|v| {
            // Normal F16 values with exponents 2^-4 to 2^1.
            let b = v.to_bits();
            (((b >> 16) & 0x8000) as u16 | ((11 + b % 6) << 10) as u16 | (b & 0x3ff) as u16)
                .to_le_bytes()
        })
        .collect::<Vec<u8>>();
    let weights = [g.alloc(coeff.len() * 4)?, g.alloc(half.len())?];
    weights[0].upload(&coeff)?;
    weights[1].upload(&half)?;
    let mut buffers = || -> Result<[Span; 3]> {
        Ok([
            g.alloc(tile.len() * 4)?,
            g.alloc(ring.len() * 4)?,
            g.alloc(8192 * 8192 * 4)?,
        ])
    };
    let [x0, r0, s0] = buffers()?;
    let [x1, r1, s1] = buffers()?;
    let bytes = |s: Span| -> Result<Vec<u8>> {
        let mut v = vec![0u8; s.size()];
        s.read(&mut v)?;
        Ok(v)
    };
    for (dilation, count, pos) in [
        (1u32, 8192usize, 0u32),
        (1, 8192, 7),
        (1, 4097, 131071),
        (1, 100, 5),
        (1, 32, 0),
        (1, 2, 4),
        (1, 1, 8),
        (3, 8192, 0),
        (3, 8191, 262139),
        (3, 37, 11),
        (3, 5, 2),
    ] {
        let mut times = [0.; 2];
        for (i, [x, r, s]) in [[x0, r0, s0], [x1, r1, s1]].into_iter().enumerate() {
            x.upload(&tile)?;
            r.upload(&ring)?;
            s.upload(&tile[..8192 * 8192])?;
            let w = weights[usize::from(dilation != 1)];
            g.sync()?;
            let start = Instant::now();
            if i == 0 {
                g.grid(
                    c"conv",
                    "conv",
                    [32, 1],
                    256,
                    &mut [
                        x.into(),
                        w.into(),
                        r.into(),
                        pos.into(),
                        dilation.into(),
                        s.into(),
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
                if dilation == 1 {
                    g.grid(
                        c"unit_heads",
                        "unit_heads",
                        [32, count],
                        128,
                        &mut [x.into()],
                    )?;
                }
            } else if dilation == 1 {
                g.launch(
                    c"conv_tile_unit",
                    64,
                    1024,
                    &mut [
                        x.into(),
                        w.into(),
                        r.into(),
                        pos.into(),
                        u32::try_from(count)?.into(),
                    ],
                )?;
            } else {
                g.grid(
                    c"conv_tile_ple",
                    "conv_tile_ple",
                    [256, 1],
                    1024,
                    &mut [
                        x.into(),
                        w.into(),
                        r.into(),
                        pos.into(),
                        s.into(),
                        u32::try_from(count)?.into(),
                    ],
                )?;
            }
            g.sync()?;
            times[i] = start.elapsed().as_secs_f64() * 1e3;
        }
        for (a, b, what) in [(x0, x1, "tile"), (r0, r1, "ring"), (s0, s1, "streams")] {
            assert!(
                bytes(a)? == bytes(b)?,
                "{what}: dilation {dilation}, {count} rows at {pos}"
            );
        }
        eprintln!(
            "dilation {dilation}, {count} rows: {:.2} ms -> {:.2} ms",
            times[0], times[1]
        );
    }
    Ok(())
}

// Window convolution must preserve the live ring, the raw Z projection,
// and every candidate prefix, including on wraparound.
#[test]
#[ignore = "requires native gfx1201"]
fn device_window_conv_unit() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut input = |len: usize, seed: usize| -> Result<Span> {
        let s = g.alloc(len * 4)?;
        let data: Vec<_> = (0..len)
            .map(|i| {
                if i % 128 == 0 {
                    0.0f32
                } else {
                    ((i * seed % 293) as f32 - 149.) / 103.
                }
            })
            .collect();
        s.upload(&data)?;
        Ok(s)
    };
    let ring = input(3 * 8192, 37)?;
    let coeff = input(4 * 8192, 43)?;
    let tile = input(8 * 12288, 17)?;
    let mut original = vec![0u32; tile.size() / 4];
    tile.read(&mut original)?;
    let mut live = vec![0u32; ring.size() / 4];
    ring.read(&mut live)?;
    let images = g.alloc(8 * ring.size())?;
    let ptrs: [Span; 8] = std::array::from_fn(|t| images.part(t * ring.size(), ring.size()));
    for n in 2usize..=8 {
        let pos = (n + 13) as u32;
        let run = |fused: bool| -> Result<()> {
            let [a, b, c, d, e, f, h, i] = ptrs;
            if fused {
                g.launch(
                    c"window_conv_unit",
                    64,
                    128,
                    &mut [
                        tile.into(),
                        coeff.into(),
                        ring.into(),
                        pos.into(),
                        u32::try_from(n)?.into(),
                        a.into(),
                        b.into(),
                        c.into(),
                        d.into(),
                        e.into(),
                        f.into(),
                        h.into(),
                        i.into(),
                    ],
                )
            } else {
                g.launch(
                    c"conv",
                    32,
                    256,
                    &mut [
                        tile.into(),
                        coeff.into(),
                        ring.into(),
                        pos.into(),
                        1u32.into(),
                        crate::resident::gpu::Argument::Buffer(0),
                        u32::try_from(n)?.into(),
                        a.into(),
                        b.into(),
                        c.into(),
                        d.into(),
                        e.into(),
                        f.into(),
                        h.into(),
                        i.into(),
                    ],
                )?;
                g.grid(
                    c"unit_heads",
                    "unit_heads",
                    [32, n],
                    128,
                    &mut [tile.into()],
                )
            }
        };
        let read = |fused| -> Result<_> {
            tile.upload(&original)?;
            images.clear()?;
            run(fused)?;
            let mut out = vec![0u32; original.len()];
            let mut states = vec![0u32; images.size() / 4];
            let mut after = vec![0u32; live.len()];
            tile.read(&mut out)?;
            images.read(&mut states)?;
            ring.read(&mut after)?;
            ensure!(after == live, "live ring modified at width {n}");
            Ok((out, states))
        };
        let (expected, rings) = read(false)?;
        let (actual, prefixes) = read(true)?;
        ensure!(
            actual == expected,
            "window convolution mismatch at width {n}"
        );
        ensure!(prefixes == rings, "window ring mismatch at width {n}");
        let mut samples = [vec![], vec![]];
        for trial in 0..=8 {
            for turn in 0..2 {
                let which = (turn + trial) % 2;
                tile.upload(&original)?;
                g.sync()?;
                let start = Instant::now();
                for _ in 0..128 {
                    run(which == 1)?;
                }
                g.sync()?;
                samples[which].push(start.elapsed().as_nanos() / 128);
            }
        }
        eprintln!(
            "conv_unit {n} ns {:?}",
            samples.map(|mut v| {
                v.sort();
                v[4]
            })
        );
    }
    Ok(())
}
