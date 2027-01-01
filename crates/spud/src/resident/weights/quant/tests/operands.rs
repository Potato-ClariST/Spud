use super::*;

// Independent operand oracle. Each group peaks at a different power of
// two, so a wave-only reduction fails this case for Q6_K. The last four
// entries are injection coefficients and must never enter a scale.
#[test]
#[ignore = "requires native gfx1201"]
fn device_hc_block_scales() -> Result<()> {
    let mut g = Gpu::open()?;
    let q = g.alloc(1 << 20)?;
    g.quant = Some(q);
    let x = g.alloc(3 * 260 * 4)?;
    let mut data = [0f32; 3 * 260];
    for t in 0..3 {
        let row = &mut data[260 * t..260 * (t + 1)];
        row[256..].fill(1e9);
        if t == 0 {
            continue;
        }
        for j in 0..8 {
            let d = 2f32.powi(j as i32 - 7);
            row[j * 32] = if t == 1 { -127. * d } else { 127. * d };
            row[j * 32 + 1..j * 32 + 5].copy_from_slice(&[0.5 * d, 1.5 * d, -2.5 * d, -3.5 * d]);
        }
    }
    x.upload(&data)?;
    for enc in [Q6_K, Q8_0] {
        for layout in [0, 1] {
            pack_reference(&g, x, (260, 256), 3, layout, enc, None)?;
            let mut buf = vec![0u8; 2 * 67 * 144];
            q.read(&mut buf)?;
            for t in 0..3 {
                for j in 0..8 {
                    let start = t * 260 + 32 * j;
                    let values = &data[start..start + 32];
                    let block = if enc == Q6_K {
                        &data[260 * t..260 * t + 256]
                    } else {
                        values
                    };
                    let peak = block.iter().map(|x| x.abs()).fold(0f32, f32::max);
                    let d = peak / 127.;
                    let base = if layout == 0 {
                        let i = (t * 8 + j) * 36;
                        let bits = u16::from_le_bytes([buf[i], buf[i + 1]]);
                        let expected = if d == 0. {
                            0
                        } else {
                            ((d.to_bits() >> 23) - 112) << 10
                        };
                        assert_eq!(u32::from(bits), expected);
                        i + 4
                    } else {
                        let i = (j / 4 * 67 + t) * 144;
                        let offset = i + j % 4 * 4;
                        assert_eq!(&buf[offset..offset + 4], &d.to_le_bytes());
                        i + 16 + j % 4 * 32
                    };
                    for (i, &v) in values.iter().enumerate() {
                        let code = if d == 0. {
                            0
                        } else {
                            (v / d).round_ties_even() as i8
                        };
                        assert_eq!(buf[base + i] as i8, code);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_reference_routed_tiles() -> Result<()> {
    let mut g = Gpu::open()?;
    let n = 65536;
    g.quant = Some(g.alloc((n + 64) * 8 * 36)?);
    let x = g.alloc(2 * 256 * 4)?;
    let routes = g.alloc(n * 4)?;
    x.upload(
        &(0..512)
            .map(|i| ((i * 11) % 197) as f32 - 80.)
            .collect::<Vec<_>>(),
    )?;
    routes.upload(
        &(0..n)
            .map(|i| (((i % 2) << 8) | 17) as u32)
            .collect::<Vec<_>>(),
    )?;
    for (layout, enc) in [(1, IQ4_XS), (2, Q4_K)] {
        let q = pack_reference(&g, x, (256, 256), 2, layout, enc, None)?;
        let mut expected = vec![0u8; 2 * 66 * 144];
        q.read(&mut expected)?;
        q.clear()?;
        let q = pack_reference(&g, x, (256, 256), n, layout, enc, Some(routes))?;
        let mut actual = vec![0u8; 2 * (n + 64) * 144];
        q.read(&mut actual)?;
        for j in 0..2 {
            for i in 0..n {
                let src = (j * 66 + i % 2) * 144;
                let dst = (j * (n + 64) + i) * 144;
                assert_eq!(&expected[src..src + 144], &actual[dst..dst + 144]);
            }
        }
    }
    Ok(())
}

// The wide packer must write the same bytes as the one-lane oracle,
// including nonfinite and subnormal inputs, routed rows and both launches.
#[test]
#[ignore = "requires native gfx1201"]
fn device_pack_matches_lanes() -> Result<()> {
    let mut g = Gpu::open()?;
    let (k, pitch, tokens, routed) = (512, 520, 300, 40000);
    let size = (routed + 64) * (k / 32) * 36;
    let q = g.alloc(size)?;
    g.quant = Some(q);
    let x = g.alloc(tokens * pitch * 4)?;
    let routes = g.alloc(routed * 4)?;
    let mut seed = 0x9e37_79b9_u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let data = (0..tokens * pitch)
        .map(|i| {
            let (block, lane) = (i / 32, i % 32);
            let r = next();
            let v = (r >> 8) as f32 / 8388608. - 1.;
            match block % 11 {
                0 => 0.,
                1 if lane == 5 => f32::NAN,
                2 if lane == 31 => f32::INFINITY,
                3 if lane == 0 => f32::NEG_INFINITY,
                4 => v * 1e-40,
                5 => v * 3e38,
                6 => -0.,
                7 => v * 2f32.powi((block % 23) as i32 - 11),
                _ => v * (1 + (r & 7)) as f32,
            }
        })
        .collect::<Vec<_>>();
    x.upload(&data)?;
    routes.upload(
        &(0..routed)
            .map(|i| ((((i * 7919) % tokens) << 8) | (i % 8)) as u32)
            .collect::<Vec<_>>(),
    )?;
    let run = |kernel, n, layout, enc, routes| -> Result<Vec<u8>> {
        q.clear()?;
        pack_with(kernel, &g, x, (pitch, k), n, layout, enc, routes, q)?;
        let mut bytes = vec![0u8; size];
        q.read(&mut bytes)?;
        Ok(bytes)
    };
    for layout in [0, 1, 2] {
        for enc in [Q8_0, Q4_K] {
            for (n, r) in [(tokens, None), (routed, Some(routes))] {
                let expected = run(c"pack_lanes", n, layout, enc, r)?;
                let actual = run(c"pack_reference", n, layout, enc, r)?;
                assert!(expected.iter().any(|&b| b != 0));
                assert!(expected == actual, "layout {layout}, {enc:?}, {n} rows");
            }
        }
    }
    Ok(())
}

// Gathering the blocks of tokens packed once must give the routed pairs
// exactly the bytes `pack_reference` packs for each pair, including the
// untouched guard rows. More than 32,768 pairs cross a pack launch split.
#[test]
#[ignore = "requires native gfx1201"]
fn device_gather_tokens() -> Result<()> {
    let mut g = Gpu::open()?;
    let (tokens, pairs) = (300usize, 40_000usize);
    let size = token_bytes(pairs);
    let q = g.alloc(size)?;
    g.quant = Some(q);
    let x = g.alloc(tokens * 2048 * 4)?;
    let routes = g.alloc(pairs * 4)?;
    let packed = g.alloc(token_bytes(tokens))?;
    let mut seed = 0x2545_f491_u32;
    let data = (0..tokens * 2048)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let v = (seed >> 8) as f32 / 8388608. - 1.;
            match (i / 32) % 9 {
                0 => 0.,
                1 if i % 32 == 7 => f32::NAN,
                2 if i % 32 == 3 => f32::INFINITY,
                3 => v * 1e-40,
                4 => v * 3e38,
                _ => v * (1 + (seed & 7)) as f32,
            }
        })
        .collect::<Vec<_>>();
    x.upload(&data)?;
    routes.upload(
        &(0..pairs)
            .map(|i| ((((i * 7919) % tokens) << 8) | (i % 8)) as u32)
            .collect::<Vec<_>>(),
    )?;
    let read = || -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; size];
        q.read(&mut bytes)?;
        Ok(bytes)
    };
    q.clear()?;
    pack_reference(&g, x, (2048, 2048), pairs, 1, IQ4_XS, Some(routes))?;
    let expected = read()?;
    q.clear()?;
    let reference =
        pack_tokens(&g, ExpertLayout::REFERENCE, x, packed)?.context("reference layout")?;
    gather_tokens(&g, reference, tokens, routes, pairs)?;
    assert!(expected.iter().any(|&b| b != 0));
    assert!(read()? == expected);
    drop(expected);
    for (gate, down) in [
        (Q4_K, Q5_K),
        (Q5_K, Q6_K),
        (Q6_K, Q6_K),
        (Q8_0, Q8_0),
        (IQ3_S, Q4_K),
    ] {
        let layout = ExpertLayout::new(gate, gate, down)?;
        q.clear()?;
        pack(
            &g,
            x,
            2048,
            2048,
            pairs,
            dense_layout(gate, false),
            Some(routes),
        )?;
        let expected = read()?;
        q.clear()?;
        let operand = pack_tokens(&g, layout, x, packed)?.context("missing token blocks")?;
        gather_tokens(&g, operand, tokens, routes, pairs)?;
        assert!(read()? == expected, "routed input changed for {gate:?}");
    }
    let linear = ExpertLayout::new(Q8_K, Q8_K, Q8_K)?;
    assert!(pack_tokens(&g, linear, x, packed)?.is_none());
    Ok(())
}

// The fused SwiGLU packer must leave the same down projection input as
// `swiglu` followed by `pack_reference`, for every layout and scale kind.
#[test]
#[ignore = "requires native gfx1201"]
fn device_swiglu_pack() -> Result<()> {
    let mut g = Gpu::open()?;
    let (k, n) = (512, 1029);
    let size = (n + 64) * (k / 32) * 36;
    let q = g.alloc(size)?;
    g.quant = Some(q);
    let (gate, up, scratch) = (
        g.alloc(n * k * 4)?,
        g.alloc(n * k * 4)?,
        g.alloc(n * k * 4)?,
    );
    let mut seed = 0x51ed_270b_u32;
    let mut values = |scale: f32| {
        (0..n * k)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let v = ((seed >> 8) as f32 / 8388608. - 1.) * scale;
                match (i / 32) % 13 {
                    0 => 0.,
                    1 if i % 32 == 9 => f32::NAN,
                    2 if i % 32 == 3 => f32::INFINITY,
                    3 => v * 1e-30,
                    4 => v * 1e3,
                    _ => v,
                }
            })
            .collect::<Vec<f32>>()
    };
    let (g_values, u_values) = (values(12.), values(4.));
    gate.upload(&g_values)?;
    up.upload(&u_values)?;
    let read = |q: Span| -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; size];
        q.read(&mut bytes)?;
        Ok(bytes)
    };
    for layout in [0, 1, 2] {
        q.clear()?;
        scratch.upload(&g_values)?;
        g.launch(c"swiglu", n * 2, 256, &mut [scratch.into(), up.into()])?;
        pack(&g, scratch, k, k, n, layout, None)?;
        let expected = read(q)?;
        q.clear()?;
        pack_swiglu_q8(&g, gate, up, n, layout)?;
        assert!(expected.iter().any(|&b| b != 0));
        assert!(read(q)? == expected, "pack_q8 layout {layout}");
        for enc in [Q8_0, Q4_K] {
            q.clear()?;
            scratch.upload(&g_values)?;
            g.launch(c"swiglu", n * 2, 256, &mut [scratch.into(), up.into()])?;
            pack_reference(&g, scratch, (k, k), n, layout, enc, None)?;
            let expected = read(q)?;
            q.clear()?;
            pack_swiglu(&g, gate, up, n, layout, enc)?;
            assert!(expected.iter().any(|&b| b != 0));
            assert!(read(q)? == expected, "layout {layout}, {enc:?}");
        }
    }
    Ok(())
}

// With and without injection, `norm_pack` and a scaled `hc::read` must match
// `hc::inject`, `norm`, `pack_reference` and `hc::read` bit for bit: the updated
// streams, the Q8_0 blocks for a prompt projection of 8,192 values and the
// sublayer input read through the gates.
#[test]
#[ignore = "requires native gfx1201"]
fn device_norm_pack() -> Result<()> {
    let mut g = Gpu::open()?;
    let n = 37;
    let mut seed = 0x6c07_8965_u32;
    let mut values = |len: usize, scale: f32| {
        (0..len)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = ((seed >> 8) as f32 / 8388608. - 1.) * scale;
                match (i / 2048) % 7 {
                    0 => v * 1e-20,
                    1 => v * 1e15,
                    2 if i % 97 == 0 => 0.,
                    _ => v,
                }
            })
            .collect::<Vec<f32>>()
    };
    let initial = values(n * 8192, 3.);
    let gain_values = values(8192, 2.);
    let output_values = values(n * 2048, 40.);
    let code_values = values(n * 260, 1.5);
    let gate_values = values(n * 8192, 6.);
    let mut reference_scales = Vec::new();
    for (layout, inject) in [(0u32, false), (1, false), (0, true), (1, true)] {
        let size = (n + 64) * 256 * 36;
        let q = g.alloc(size)?;
        g.quant = Some(q);
        let (streams, fused_streams) = (g.alloc(n * 8192 * 4)?, g.alloc(n * 8192 * 4)?);
        let (gain, normed, scales) = (g.alloc(8192 * 4)?, g.alloc(n * 8192 * 4)?, g.alloc(n * 16)?);
        let (code, output, gates) = (
            g.alloc(n * 260 * 4)?,
            g.alloc(n * 2048 * 4)?,
            g.alloc(n * 8192 * 4)?,
        );
        let (input, fused_input) = (g.alloc(n * 2048 * 4)?, g.alloc(n * 2048 * 4)?);
        streams.upload(&initial)?;
        fused_streams.upload(&initial)?;
        gain.upload(&gain_values)?;
        output.upload(&output_values)?;
        code.upload(&code_values)?;
        gates.upload(&gate_values)?;
        let read = |s: Span, len| -> Result<Vec<u8>> {
            let mut bytes = vec![0u8; len];
            s.read(&mut bytes)?;
            Ok(bytes)
        };
        q.clear()?;
        if inject {
            hc::inject(&g, streams, code, output, n)?;
        }
        crate::resident::operators::norm::fp32(&g, streams, gain, normed, n * 4, [2048; 3])?;
        pack_reference(&g, normed, (8192, 8192), n, layout, Q8_0, None)?;
        hc::read(&g, hc::Normed::Rows(normed), gates, input, None, n)?;
        let expected = read(q, size)?;
        q.clear()?;
        let added = inject.then_some((code, output));
        super::super::hc::norm_pack(&g, (fused_streams, gain, scales), added, q, layout, n)?;
        let scaled = hc::Normed::Scaled {
            streams: fused_streams,
            gain,
            scales,
        };
        hc::read(&g, scaled, gates, fused_input, None, n)?;
        let label = format!("layout {layout}, inject {inject}");
        // A one-ULP mismatch in the reduction can survive quantization.
        // Compare the prompt RMS scales directly against the decode kernel.
        let actual_scales = read(scales, n * 4 * 4)?;
        if layout == 0 {
            reference_scales = actual_scales;
        } else {
            assert!(actual_scales == reference_scales, "{label} scales");
        }
        assert!(
            read(fused_streams, n * 8192 * 4)? == read(streams, n * 8192 * 4)?,
            "{label}"
        );
        assert!(read(q, size)? == expected, "{label}");
        let expected = read(input, n * 2048 * 4)?;
        assert!(expected.iter().any(|&b| b != 0), "{label}");
        assert!(read(fused_input, n * 2048 * 4)? == expected, "{label}");
        let before: Vec<u8> = initial.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(read(streams, n * 8192 * 4)? != before, inject, "{label}");
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_hc_code_prompt() -> Result<()> {
    let mut g = Gpu::open()?;
    let n = 37;
    let q = g.alloc((n + 64) * 8 * 36)?;
    g.quant = Some(q);
    let code = g.alloc(n * 260 * 4)?;
    let data: Vec<_> = (0..n * 260)
        .map(|i| ((i * 3253 % 997) as f32 - 498.) / 23.)
        .collect();
    let bytes = |s: Span| -> Result<Vec<u8>> {
        let mut buf = vec![0; s.size()];
        s.read(&mut buf)?;
        Ok(buf)
    };
    let sentinel = vec![0xa5u8; q.size()];
    for (write, pitch) in [(false, 256), (true, 260)] {
        code.upload(&data)?;
        q.upload(&sentinel)?;
        hc_code(&g, code, write, None, n)?;
        pack_reference(&g, code, (pitch, 256), n, 1, Q8_0, None)?;
        let expected = bytes(q)?;
        let mut after = data.clone();
        code.read(&mut after)?;
        let mut reference = data.clone();
        if write {
            for row in 0..n {
                let gates = row * pitch + 256..(row + 1) * pitch;
                reference[gates.clone()].copy_from_slice(&after[gates]);
            }
        }
        code.upload(&data)?;
        q.upload(&sentinel)?;
        super::super::hc::hc_code_prompt(&g, code, write, n)?;
        assert!(
            bytes(q)? == expected,
            "packed blocks and guard, write={write}"
        );
        code.read(&mut after)?;
        assert!(
            after == reference,
            "only injection gates change, write={write}"
        );
    }
    Ok(())
}

// One 8K tile of routed expert inputs: 65,536 pairs from 8,192 tokens.
#[test]
#[ignore = "requires native gfx1201"]
fn measure_pack() -> Result<()> {
    let mut g = Gpu::open()?;
    let (tokens, n) = (8192, 65536);
    for (k, layout, enc, routed) in [(2048, 1, IQ4_XS, true), (512, 2, Q4_K, false)] {
        g.quant = Some(g.alloc((n + 64) * (k / 32) * 36)?);
        let x = g.alloc(if routed { tokens } else { n } * k * 4)?;
        x.upload(
            &(0..x.size() / 4)
                .map(|i| ((i * 2654435761) % 1999) as f32 - 999.)
                .collect::<Vec<_>>(),
        )?;
        let routes = g.alloc(n * 4)?;
        routes.upload(
            &(0..n)
                .map(|i| ((((i * 7919) % tokens) << 8) | (i % 8)) as u32)
                .collect::<Vec<_>>(),
        )?;
        let r = routed.then_some(routes);
        for kernel in [c"pack_lanes", c"pack_reference"] {
            let mut ms = vec![];
            for _ in 0..5 {
                g.sync()?;
                let t = std::time::Instant::now();
                pack_with(kernel, &g, x, (k, k), n, layout, enc, r, g.quant.unwrap())?;
                g.sync()?;
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            let bytes = n * k * 4 + n * k / 32 * 36;
            println!(
                "{kernel:?} k={k} {:.3} ms, {:.0} GB/s",
                ms[2],
                bytes as f64 / ms[2] / 1e6
            );
        }
    }
    Ok(())
}
