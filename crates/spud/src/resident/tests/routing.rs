//! Fused gates and prompt router ordering.
use super::*;

#[test]
#[ignore = "requires native gfx1201"]
fn device_fused_head_order_and_gates() -> Result<()> {
    let mut gpu = Gpu::open()?;
    let x = gpu.alloc(12288 * 4)?;
    let mem = gpu.alloc(1 << 21)?;
    let args = gpu.alloc(64 * 4)?;
    let out = gpu.alloc(8192 * 4)?;
    // A single nonzero Q/K channel for each head, distinct per-head Q,
    // V and beta=1/2. Initially empty memory removes decay dependence.
    let mut qkv = [0f32; 12288];
    let mut expected = [0f32; 4096];
    for h in 0..32 {
        let j = h % 16;
        qkv[j * 128] = 1. + j as f32;
        qkv[2048 + j * 128] = 1.;
        qkv[4096 + h * 128 + 7] = 1. + h as f32;
        expected[h * 128 + 7] = (1. + j as f32) * (1. + h as f32) * 0.5 / 128f32.sqrt();
    }
    x.upload(&qkv)?;
    mem.clear()?;
    args.clear()?;
    launch!(
        gpu,
        c"delta",
        1024,
        128,
        mem,
        x,
        args,
        args,
        args,
        out,
        1u32,
        crate::resident::gpu::Argument::Buffer(0),
        crate::resident::gpu::Argument::Buffer(0),
        crate::resident::gpu::Argument::Buffer(0),
        crate::resident::gpu::Argument::Buffer(0),
        crate::resident::gpu::Argument::Buffer(0),
        crate::resident::gpu::Argument::Buffer(0),
        crate::resident::gpu::Argument::Buffer(0),
        crate::resident::gpu::Argument::Buffer(0)
    );
    let mut got = [0f32; 4096];
    out.read(&mut got)?;
    assert!(relative(&expected, &got) < 1e-5);

    // Low-rank SiLU and four independent write gates. Log odds of
    // 1:3, 1:1 and 3:1 distinguish the scaling and fused row split.
    let mut code = [0f32; 260];
    code[0] = 4. * 3f32.ln();
    code[256..].copy_from_slice(&[-4. * 3f32.ln(), 0., 4. * 3f32.ln(), 0.]);
    x.upload(&code)?;
    crate::resident::weights::quant::hc_code(&gpu, x, true, None, 1)?;
    x.read(&mut code)?;
    assert!((code[0] - 0.75 * 3f32.ln()).abs() < 1e-6);
    assert!(relative(&[0.5, 1., 1.5, 1.], &code[256..]) < 1e-6);
    let q = gpu.alloc(8192 * 4)?;
    let k = gpu.alloc(8192 * 4)?;
    let mut keys = [0f32; 8192];
    for (i, v) in [-4., -1., 1., 4.].iter().enumerate() {
        keys[i * 2048] = v * 2048f32.sqrt();
    }
    q.upload(&[1f32; 8192])?;
    k.upload(&keys)?;
    x.clear()?;
    launch!(gpu, c"ple_gate", 4, 256, x, q, k, q, out);
    let mut values = [0f32; 8192];
    out.read(&mut values)?;
    for (i, v) in [-2f32, -1., 1., 2.].iter().enumerate() {
        assert!((values[i * 2048] - 1. / (1. + (-v).exp())).abs() < 1e-6);
    }
    for (i, v) in [-1e-8, 0., 1e-9, 1e-6].iter().enumerate() {
        keys[i * 2048] = v * 2048f32.sqrt();
    }
    k.upload(&keys)?;
    out.clear()?;
    launch!(gpu, c"ple_gate", 4, 256, x, q, k, q, out);
    out.read(&mut values)?;
    for (i, expected) in [0.49975, 0.5, 0.50025, 0.50025].iter().enumerate() {
        assert!((values[i * 2048] - expected).abs() < 1e-6);
    }
    // A failed projection must not look like a gate.
    for v in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        k.upload(&[v; 8192])?;
        out.clear()?;
        launch!(gpu, c"ple_gate", 4, 256, x, q, k, q, out);
        out.read(&mut values)?;
        assert!(values.iter().all(|g| g.is_nan()), "{v}: {}", values[0]);
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_compact_prompt_routes() -> Result<()> {
    let mut g = Gpu::open()?;
    let slots: Vec<spud_format::ExpertId> = (0..=255).rev().collect();
    for n in [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 129, 4096] {
        let scores = g.alloc(n * 256 * 4)?;
        let pairs = g.alloc(n * 16 * 4)?;
        let mut values: Vec<f32> = (0..n * 256)
            .map(|i| ((i * 1711 + i / 17) % 73) as f32 / 7.)
            .collect();
        values[..256].fill(-0.);
        values[255] = 0.;
        if n > 1 {
            // All eight winners belong to one lane and have identical
            // scores. The smallest original ID must win each tie.
            values[256..512].fill(-1.);
            for id in (31..256).step_by(32) {
                values[256 + id] = 1.;
            }
        }
        let mut compact = vec![0.; n * 16];
        scores.upload(&values)?;
        launch!(g, c"prompt_top8", n, 32, scores, pairs);
        pairs.read(&mut compact)?;
        for first in [0, 93, 256] {
            for map in [None, Some(slots.as_slice())] {
                let compare = |device: bool| -> Result<_> {
                    let mut routes = Vec::new();
                    let mut mix = vec![0.; n * 16];
                    let mut counts = [0; 256];
                    let split = if device {
                        moe::compact_routes(
                            &compact,
                            first,
                            &mut routes,
                            &mut mix,
                            Some(&mut counts),
                            map,
                        )?
                    } else {
                        group_routes(
                            &values,
                            first,
                            &mut routes,
                            &mut mix,
                            Some(&mut counts),
                            map,
                        )?
                    };
                    Ok((
                        split,
                        routes,
                        mix.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                        counts,
                    ))
                };
                assert_eq!(compare(true)?, compare(false)?);
            }
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values[n * 256 - 19] = invalid;
            scores.upload(&values)?;
            launch!(g, c"prompt_top8", n, 32, scores, pairs);
            pairs.read(&mut compact)?;
            assert!(
                moe::compact_routes(
                    &compact,
                    128,
                    &mut vec![],
                    &mut vec![0.; n * 16],
                    None,
                    None
                )
                .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn prompt_slots_restore_router_order() -> Result<()> {
    let mut scores = [0.; 3 * 256];
    scores[255] = 3.;
    scores[256 + 11] = 2.;
    scores[512 + 255] = 1.;
    for first in [0, 4, 256] {
        let mut routes = Vec::new();
        let mut weights = [0.; 3 * 16];
        let device = group_routes(&scores, first, &mut routes, &mut weights, None, None)?;
        assert_eq!(routes.len(), 24);
        assert!(routes.windows(2).all(|pair| pair[0] & 255 <= pair[1] & 255));
        assert_eq!(
            device,
            routes.iter().filter(|&&r| (r & 255) < first as u32).count()
        );
        for (t, w) in weights.as_chunks::<16>().0.iter().enumerate() {
            assert!((w[..8].iter().sum::<f32>() - 1.).abs() < 1e-6);
            for (j, &slot) in w[8..].iter().enumerate() {
                let id = if j == 0 { [255, 11, 255][t] } else { j - 1 };
                assert_eq!(routes[slot as usize] as usize, t * 256 + id);
            }
        }
    }
    let slots: Vec<spud_format::ExpertId> = (0..=255).rev().collect();
    let mut counts = [0; 256];
    let mut weights = [0.; 48];
    let mut routes = Vec::new();
    let device = group_routes(
        &scores,
        128,
        &mut routes,
        &mut weights,
        Some(&mut counts),
        Some(&slots),
    )?;
    assert_eq!(device, 2);
    assert_eq!((counts[255], counts[11], counts[0]), (2, 1, 3));
    assert_eq!(counts.iter().sum::<u32>(), 24);
    for (t, w) in weights.as_chunks::<16>().0.iter().enumerate() {
        for (j, &slot) in w[8..].iter().enumerate() {
            let id = if j == 0 { [255, 11, 255][t] } else { j - 1 };
            assert_eq!(routes[slot as usize] as usize, t * 256 + slots[id] as usize);
        }
    }
    scores[400] = f32::NAN;
    assert!(group_routes(&scores, 128, &mut Vec::new(), &mut [0.; 48], None, None).is_err());
    Ok(())
}

#[test]
fn compact_and_grouped_routes_reject_wide_physical_ids() {
    for map in [vec![256; 256], vec![511; 256], vec![0; 512], vec![0; 7]] {
        let mut routes = vec![];
        assert!(
            moe::compact_routes(&[0.; 16], 0, &mut routes, &mut [0.; 16], None, Some(&map))
                .is_err()
        );
        assert!(routes.is_empty());
        assert!(
            moe::group_routes(&[0.; 256], 0, &mut routes, &mut [0.; 16], None, Some(&map)).is_err()
        );
        assert!(routes.is_empty());
    }
}
