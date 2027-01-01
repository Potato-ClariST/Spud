use super::*;

#[test]
#[ignore = "requires native gfx1201"]
fn device_routed_experts() -> Result<()> {
    exercise(false, None)?;
    exercise(false, Some(Q5_K))?;
    for enc in [Q4_K, Q6_K, Q8_0, Q8_K] {
        exercise(false, Some(enc))?;
    }
    Ok(())
}

#[test]
#[ignore = "standalone release benchmark on native gfx1201"]
fn bench_routed_experts() -> Result<()> {
    exercise(true, None)
}

fn exercise(bench: bool, draft: Option<Encoding>) -> Result<()> {
    let mut gpu = Gpu::open()?;
    let count = 256;
    let input = gpu.alloc(2048 * 4)?;
    let gu = gpu.alloc(2 * 8 * 512 * 4)?;
    let gate = gu.floats(0, 4096);
    let up = gu.floats(4096, 4096);
    let routes = gpu.alloc(8 * 4)?;
    let out = gpu.alloc(8 * 2048 * 4)?;
    let mut staging = vec![0; 8 << 20];
    let x: Vec<_> = (0..2048)
        .map(|i| ((i * 19 % 41) as f32 - 20.) / 31.)
        .collect();
    input.upload(&x)?;
    let mut matrices = Vec::new();
    for (enc, cols, rows, kind) in [
        (IQ4_XS, 2048, 512, 7),
        (IQ4_XS, 2048, 512, 7),
        (Q4_K, 512, 2048, 4),
    ] {
        let (enc, kind) = draft.map_or((enc, kind), |e| {
            (e, crate::hip::projection_kind(e).unwrap())
        });
        let stride = quant::expert_bytes(enc);
        matrices.push(Matrix {
            label: format!("{enc:?}"),
            enc,
            cols,
            rows,
            kind,
            stride,
            data: gpu.alloc(count * stride)?,
            blocks: None,
        });
    }
    let mut reference = Vec::new();
    let order = [255, 5, 0, 127, 5, 42, 201, 3];
    for grouped in [false, true] {
        for (index, m) in matrices.iter_mut().enumerate() {
            let size = m.enc.block().1;
            let mut raw = vec![0; m.stride];
            m.blocks = if grouped {
                Some(routed_kernel(m.enc, m.cols, m.rows).unwrap())
            } else {
                None
            };
            let mut fixture = Vec::with_capacity(m.data.size());
            for id in 0..count {
                for (i, b) in raw.chunks_exact_mut(size).enumerate() {
                    for (j, v) in b.iter_mut().enumerate() {
                        *v = (i * 83 + j * 41 + id * 17 + index * 31) as u8;
                    }
                    b[1] = 0x10;
                    if m.enc == Q6_K {
                        b[209] = 0x10;
                    }
                    if m.enc == Q8_K {
                        b[..4].copy_from_slice(&0.001f32.to_le_bytes());
                    }
                    if matches!(m.enc, Q4_K | Q5_K) {
                        b[3] = 0x14;
                    }
                }
                fixture.extend_from_slice(&raw);
            }
            m.upload(&mut fixture.as_slice(), &mut staging)?;
            if grouped && matches!(draft, None | Some(Q5_K)) {
                // Check each projection independently, including the first
                // and last addressable expert. Use a different x per down slot.
                let activations: Vec<_> = (0..8 * 512)
                    .map(|i| ((i * 17 % 97) as f32 - 48.) / 53.)
                    .collect();
                gate.upload(&activations)?;
                let down = m.cols == 512;
                m.routed(&gpu, if down { gate } else { input }, out, &order)?;
                let mut got = vec![0.; order.len() * m.rows];
                out.read(&mut got)?;
                for (p, &id) in order.iter().enumerate() {
                    let a = if down {
                        &activations[p * 512..(p + 1) * 512]
                    } else {
                        &x[..]
                    };
                    let mut expected = vec![0.; m.rows];
                    let start = id * m.stride;
                    Scalar.gemv(m.enc, &fixture[start..start + m.stride], a, &mut expected)?;
                    assert!(crate::relative(&expected, &got[p * m.rows..(p + 1) * m.rows]) < 1e-5);
                }
            }
        }
        let run = |ids: &[usize]| -> Result<()> {
            if grouped {
                matrices[0].routed(&gpu, input, gate, ids)?;
                matrices[1].routed(&gpu, input, up, ids)?;
                gpu.launch(c"swiglu", ids.len() * 2, 256, &mut [gate.into(), up.into()])?;
                matrices[2].routed(&gpu, gate, out, ids)?;
            } else {
                for (p, &id) in ids.iter().enumerate() {
                    let a = gate.floats(p * 512, 512);
                    let b = up.floats(p * 512, 512);
                    matrices[0].project(&gpu, input, a, id)?;
                    matrices[1].project(&gpu, input, b, id)?;
                    gpu.launch(c"swiglu", 2, 256, &mut [a.into(), b.into()])?;
                    matrices[2].project(&gpu, a, out.floats(p * 2048, 2048), id)?;
                }
            }
            Ok(())
        };
        for n in 1..=8 {
            // Additional draft formats are device-routed only. Use the eight-way check below.
            if grouped && !matches!(draft, None | Some(Q5_K)) {
                break;
            }
            out.clear()?;
            run(&order[..n])?;
            let mut got = vec![0f32; 8 * 2048];
            out.read(&mut got)?;
            assert!(got.iter().all(|a| a.is_finite()));
            assert!(got[..n * 2048].iter().any(|&a| a != 0.));
            assert!(got[n * 2048..].iter().all(|&a| a == 0.));
            let bits: Vec<_> = got.iter().map(|a| a.to_bits()).collect();
            if grouped {
                assert!(
                    bits == reference[n - 1],
                    "routed output changed at {n} routes"
                );
            } else {
                reference.push(bits);
            }
        }
        if grouped {
            if let Some(encoding) = draft {
                routes.upload(&order.map(|id| id as u32))?;
                out.clear()?;
                quant::draft_experts(
                    &gpu,
                    std::array::from_fn(|i| matrices[i].data),
                    quant::ExpertLayout::new(encoding, encoding, encoding)?
                        .draft_kernels()
                        .context("no draft kernels")?,
                    input,
                    routes,
                    gu,
                    out,
                )?;
                let mut bits = vec![0u32; 8 * 2048];
                out.read(&mut bits)?;
                ensure!(
                    bits == reference[7],
                    "device-selected {encoding:?} expert output changed"
                );
            }
            for ids in [&[][..], &[256], &[0; 9]] {
                assert!(matrices[0].routed(&gpu, input, gate, ids).is_err());
            }
        }
        if bench {
            let ids: Vec<_> = (0..count).map(|i| (i * 197) % count).collect();
            for n in [1, 3, 8] {
                let sweep = || -> Result<()> {
                    for group in ids.chunks(n) {
                        run(group)?;
                    }
                    gpu.sync()
                };
                for _ in 0..5 {
                    sweep()?;
                }
                let mut samples = Vec::new();
                for _ in 0..11 {
                    let start = Instant::now();
                    sweep()?;
                    samples.push(start.elapsed().as_nanos());
                }
                let mut sorted = samples.clone();
                sorted.sort_unstable();
                eprintln!(
                    "grouped={grouped} n={n} {:.2} GB/s ns {samples:?}",
                    (count * 1_703_936) as f64 / sorted[5] as f64
                );
            }
        }
    }
    if draft.is_some() {
        // Draft catch-up ends before FFN. Only proposals use these matrices.
        return Ok(());
    }
    // Repeat an expert across tokens and include both ends of the
    // resident ID range. Compare the sorted slots with decode dispatch.
    let mut layer = Layer::default();
    for (name, m) in [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ]
    .into_iter()
    .zip(matrices)
    {
        layer.device.insert(name.into(), m);
    }
    let work = gpu.alloc((8 * 1025) * 4)?;
    let pair_input = gpu.alloc(2 * 2048 * 4)?;
    let mut inputs = x.clone();
    inputs.extend(x.iter().rev());
    pair_input.upload(&inputs)?;
    let pairs = [0, 256, 5, 261, 298, 255, 511];
    layer.prompt_routes(&gpu, &pairs, pair_input, work, out)?;
    let mut got = vec![0f32; pairs.len() * 2048];
    out.read(&mut got)?;
    for (pair, values) in pairs.iter().zip(got.as_chunks::<2048>().0) {
        let a = pair_input.floats((pair >> 8) as usize * 2048, 2048);
        layer.routed(&gpu, &[(pair & 255) as usize], a, work, out)?;
        let mut expected = [0f32; 2048];
        out.read(&mut expected)?;
        assert!(
            expected
                .iter()
                .zip(values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    assert!(
        layer
            .prompt_routes(&gpu, &[512], pair_input, work, out)
            .is_err()
    );
    Ok(())
}
