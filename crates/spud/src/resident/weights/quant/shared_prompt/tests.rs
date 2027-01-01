use super::*;
#[test]
fn prompt_group_eligibility() {
    assert!(eligible(65, false, false, 3));
    assert!(eligible(2, false, false, 2));
    assert!(!eligible(0, false, false, 3));
    assert!(!eligible(1, false, false, 2));
    assert!(!eligible(3, true, false, 2));
    assert!(!eligible(127, false, true, 2));
    assert!(eligible(128, false, true, 2));
    assert!(!eligible(
        crate::plan::MAX_TILE as usize + 1,
        false,
        false,
        3
    ));
    assert!(!eligible(128, false, false, 1));
    assert!(!eligible(128, false, false, 4));
    let quant = Some(BlockKernel::Quant);
    assert!(compatible(Q8_0, quant, 2048, 512));
    assert!(compatible(Q8_0, quant, 2048, 8192));
    assert!(!compatible(Q8_0, Some(BlockKernel::DraftRows), 2048, 512));
    assert!(!compatible(Q8_0, quant, 256, 8192));
    for enc in [Q6_K, Q5_K, Q8_K, BF16] {
        assert!(!compatible(enc, quant, 2048, 512));
    }
}

#[test]
fn prompt_regions_use_only_live_bytes() {
    assert!(disjoint(&[(16, 96, 32), (48, 32, 32), (80, 16, 16)]));
    assert!(!disjoint(&[(16, 96, 64), (48, 32, 32)]));
    assert!(!disjoint(&[(48, 32, 32), (16, 96, 64)]));
    assert!(!disjoint(&[(16, 64, 64), (80, 32, 32), (80, 32, 32)]));
    assert!(!disjoint(&[(16, 31, 32)]));
    assert!(!disjoint(&[(17, 32, 32)]));
    assert!(!disjoint(&[(u64::MAX - 15, 32, 32)]));
}

// Synthetic addresses only. Size Q8_0 weights and guarded Q8_1 scratch
// independently of the implementation; adjacent outputs have no padding.
#[cfg(test)]
fn fixture(n: usize) -> (Prompt, [Projection<usize>; 3]) {
    let prompt = Prompt {
        n,
        window: false,
        short: false,
        input: (0x1000_0000, n * 2048 * 4),
        scratch: (0x2000_0000, (n + 64) * 64 * 36),
        operand: token_bytes(n),
    };
    let group = std::array::from_fn(|i| {
        let rows = [512, 512, 8192][i];
        Projection {
            consumer: i,
            enc: Q8_0,
            kernel: Some(BlockKernel::Quant),
            cols: 2048,
            rows,
            stride: rows * 64 * 34,
            weights: (0x3000_0000 + i as u64 * 0x0200_0000, rows * 64 * 34),
            output: (0x4000_0000 + (i * n * 512 * 4) as u64, n * rows * 4),
        }
    });
    (prompt, group)
}

#[test]
fn prompt_mixed_or_short_group_never_writes() -> Result<()> {
    let (prompt, [k, v, q]) = fixture(65);
    let reject = |p, last| -> Result<()> {
        let group = [Some(k), Some(v), last];
        assert_eq!(
            submit::<_, ()>(
                p,
                group.into_iter(),
                || panic!("packed before completing preflight"),
                |_, _| panic!("submitted a partial group"),
                |_| panic!("submitted independent projection before completing preflight"),
            )?,
            0
        );
        Ok(())
    };
    reject(prompt, None)?;
    let mut bad = q;
    bad.weights.1 -= 1;
    reject(prompt, Some(bad))?;
    bad = q;
    bad.output.1 -= 1;
    reject(prompt, Some(bad))?;
    // Changing only the tag leaves the wrong weight stride.
    reject(prompt, Some(Projection { enc: Q8_K, ..q }))?;
    reject(prompt, Some(Projection { kernel: None, ..q }))?;
    reject(prompt, Some(Projection { rows: 256, ..q }))?;
    reject(
        prompt,
        Some(Projection {
            cols: COLS / 2,
            ..q
        }),
    )?;
    reject(
        prompt,
        Some(Projection {
            kernel: Some(BlockKernel::DraftRows),
            ..q
        }),
    )?;
    let mut fallback = independent(q, Q6_K);
    fallback.weights.1 -= 1;
    reject(prompt, Some(fallback))?;
    fallback = independent(q, BF16);
    fallback.output.0 = v.output.0;
    reject(prompt, Some(fallback))?;
    fallback = independent(q, Q5_K);
    fallback.weights.0 = prompt.scratch.0;
    reject(prompt, Some(fallback))?;
    for (address, _) in [prompt.input, prompt.scratch, v.output, q.weights] {
        bad = q;
        bad.output.0 = address;
        reject(prompt, Some(bad))?;
    }
    let mut short = prompt;
    short.input.1 -= 1;
    reject(short, Some(q))?;
    short = prompt;
    short.scratch.1 -= 1;
    reject(short, Some(q))?;
    reject(
        Prompt {
            window: true,
            ..prompt
        },
        Some(q),
    )?;
    reject(
        Prompt {
            short: true,
            ..prompt
        },
        Some(q),
    )
}

#[cfg(test)]
fn independent(mut m: Projection<usize>, enc: Encoding) -> Projection<usize> {
    m.enc = enc;
    m.kernel = matches!(enc, Q4_K | Q5_K | Q6_K | Q8_K).then_some(BlockKernel::Quant);
    m.stride = enc.bytes(&[m.cols as u64, m.rows as u64]).unwrap() as usize;
    m.weights.1 = m.stride;
    m
}

#[test]
fn prompt_pair_finishes_before_independent_projection() -> Result<()> {
    use std::cell::RefCell;

    assert_eq!(dense_layout(Q8_0, false), dense_layout(Q6_K, false));
    for enc in [Q6_K, Q5_K, Q4_K, Q8_K, BF16, F16, F32, IQ4_XS, IQ4_NL] {
        for third in 0..3 {
            let (prompt, mut group) = fixture(65);
            group[third] = independent(group[third], enc);
            let calls = RefCell::new(Vec::new());
            let shared = submit(
                prompt,
                group.into_iter().map(Some),
                || {
                    calls.borrow_mut().push(3);
                    Ok(())
                },
                |id, _| {
                    assert_ne!(id, third);
                    calls.borrow_mut().push(id);
                    Ok(())
                },
                |id| {
                    assert_eq!(id, third);
                    calls.borrow_mut().push(id);
                    Ok(())
                },
            )?;
            assert_eq!(shared, 2);
            let mut expected = vec![3]; // pack, two readers, then the fallback
            expected.extend((0..3).filter(|&i| i != third));
            expected.push(third);
            assert_eq!(calls.into_inner(), expected);
            // With only one compatible projection keep the original dispatch.
            let second = (third + 1) % 3;
            group[second] = independent(group[second], Q4_K);
            assert_eq!(
                submit::<_, ()>(
                    prompt,
                    group.into_iter().map(Some),
                    || panic!("packed for a single consumer"),
                    |_, _| panic!("submitted a single consumer"),
                    |_| panic!("submitted independent projection"),
                )?,
                0
            );
        }
    }
    Ok(())
}

#[test]
fn prompt_failure_invalidates_the_submission() -> Result<()> {
    let (prompt, [k, v, q]) = fixture(128);
    let group = [k, independent(v, Q6_K), q];
    let mut packs = 0;
    for fail_at in 0..=3 {
        let result = submit(
            prompt,
            group.into_iter().map(Some),
            || {
                packs += 1;
                ensure!(fail_at != 0, "pack failed");
                Ok(packs)
            },
            |id, &version| {
                assert_eq!(version, fail_at + 1);
                ensure!(fail_at != 1 || id != 0, "first MMQ failed");
                ensure!(fail_at != 2 || id != 2, "second MMQ failed");
                Ok(())
            },
            |_| {
                assert_eq!(fail_at, 3, "fell through after a failed shared submission");
                Ok(())
            },
        );
        if fail_at < 3 {
            assert!(result.is_err());
        } else {
            assert_eq!(result?, 2);
        }
    }
    assert_eq!(packs, 4);
    Ok(())
}

#[test]
fn prompt_tail_repacked_after_overwrite() -> Result<()> {
    use std::cell::Cell;

    for n in [
        2,
        63,
        64,
        65,
        127,
        128,
        129,
        155,
        crate::plan::MAX_TILE as usize,
    ] {
        let (prompt, group) = fixture(n);
        for count in [2, 3] {
            let scratch = Cell::new(0);
            let mut packs = 0;
            for version in [1, 2] {
                // Same input, scratch and output addresses on each call.
                // Another projection overwrote scratch between groups.
                scratch.set(0);
                let mut seen = Vec::new();
                assert_eq!(
                    submit(
                        prompt,
                        group[..count].iter().copied().map(Some),
                        || {
                            packs += 1;
                            scratch.set(version);
                            Ok(&scratch)
                        },
                        |id, packed| {
                            assert_eq!(packed.get(), version);
                            seen.push(id);
                            Ok(())
                        },
                        |_| panic!("unexpected fallback"),
                    )?,
                    count
                );
                assert_eq!(packs, version);
                assert_eq!(seen, [0, 1, 2][..count]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_shared_q8_prompt_matches_independent_mm() -> Result<()> {
    fn bits(s: Span) -> Result<Vec<u32>> {
        let mut words = vec![0u32; s.size() / 4];
        s.read(&mut words)?;
        Ok(words)
    }

    let mut g = Gpu::open()?;
    let mut layer = Layer::default();
    let n = 65; // partial final MMQ tile
    let start = |g: &mut Gpu| {
        let mut profile = crate::resident::profile::Profile::new(false, None);
        profile.begin(false, n);
        g.diagnostics.profile = Some(profile.into());
        g.diagnostics.q8_cost = Some(Default::default());
    };
    let check = |g: &mut Gpu, packs: usize, consumers: usize, q6: usize| -> Result<()> {
        let profile = g.diagnostics.profile.take().unwrap().into_inner();
        // The independent Q6_K call has its own reference pack and MMQ.
        assert_eq!(profile.launches, (packs + consumers + 2 * q6) as u64);
        let data = serde_json::to_value(profile)?;
        let phase = &data["prefill"];
        let mut report = serde_json::to_value(g.diagnostics.q8_cost.take().unwrap().into_inner())?;
        assert_eq!(report["saved_packs"], consumers - packs);
        report["rows"] = n.into();
        assert_eq!(phase["q8_tiles"][0], report);
        let calls = &phase["operators"]["input"]["pack_reference"]["calls"];
        assert_eq!(calls.as_u64().unwrap_or(0), (packs + q6) as u64);
        let costs = &phase["kernel_costs"];
        assert_eq!(
            costs["activation_pack"]["launches"].as_u64().unwrap_or(0),
            (packs + q6) as u64
        );
        assert_eq!(
            costs["quantized_matmul"]["launches"].as_u64().unwrap_or(0),
            (consumers + q6) as u64
        );
        assert_eq!(
            phase["q8_prompt"],
            serde_json::json!({
                "packs": packs, "consumers": consumers,
                "input_elements": packs * n * 2048, "input_bytes": packs * n * 2048 * 4,
                "packed_bytes": packs * n * 64 * 36,
                "max_scratch_bytes": if packs == 0 { 0 } else { (n + 64) * 64 * 36 }
            })
        );
        Ok(())
    };
    let x = g.alloc(n * (COLS + 256) * 4)?;
    let q = g.alloc(token_bytes(n))?;
    g.quant = Some(q);
    let y = g.alloc(n * (512 + 512 + 8192) * 4)?;
    let group = [
        ("k", y.floats(0, 512 * n)),
        ("v", y.floats(512 * n, 512 * n)),
        ("q", y.floats(1024 * n, 8192 * n)),
    ];
    for (id, &(name, dst)) in group.iter().enumerate() {
        let rows = dst.size() / (4 * n);
        let stride = rows * COLS / 32 * 34;
        let mut raw = vec![0u8; stride];
        for (i, block) in raw.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&0x3400u16.to_le_bytes()); // FP16 0.25
            for (j, code) in block[2..].iter_mut().enumerate() {
                *code = ((i * 23 + j * 17 + id * 61) % 251) as u8;
            }
        }
        let data = g.alloc(stride)?;
        data.upload(&raw)?;
        layer.device.insert(
            name.into(),
            Matrix {
                label: name.into(),
                data,
                enc: Q8_0,
                kind: 0,
                blocks: Some(BlockKernel::Quant),
                cols: COLS,
                rows,
                stride,
            },
        );
    }

    // Disabled sharing, a malformed final stride and aliased outputs
    // must not even enqueue the first projection.
    q.upload(&vec![0xa5u8; q.size()])?;
    y.upload(&vec![0xa5u8; y.size()])?;
    x.clear()?;
    g.policy.shared_q8_prompt = false;
    start(&mut g);
    assert!(!layer.try_shared_q8_prompt(&g, x, n, &group)?);
    g.policy.shared_q8_prompt = true;
    layer.device.get_mut("q").unwrap().enc = Q6_K;
    assert!(!layer.try_shared_q8_prompt(&g, x, n, &group)?);
    layer.device.get_mut("q").unwrap().enc = Q8_0;
    assert!(!layer.try_shared_q8_prompt(&g, x, n, &[group[0], ("v", group[0].1)])?);
    check(&mut g, 0, 0, 0)?;
    assert!(bits(q)?.iter().chain(&bits(y)?).all(|&v| v == 0xa5a5_a5a5));

    // Reuse the same x address for different values. The router suffix
    // must not affect the contiguous 2048-column projection pitch.
    for count in [2, 3] {
        let mut values = vec![1e9f32; x.size() / 4];
        for (i, v) in values[..n * COLS].iter_mut().enumerate() {
            *v = ((i * 53 + count * 11) % 255) as f32 / 128. - 1.;
        }
        values[..4].copy_from_slice(&[-0., 0., f32::NAN, f32::INFINITY]);
        x.upload(&values)?;
        let projections = &group[..count];
        q.clear()?;
        y.clear()?;
        start(&mut g);
        for &(name, dst) in projections {
            layer.mm(&g, name, x, dst, n)?;
        }
        check(&mut g, count, count, 0)?;
        let expected = bits(y)?;
        let packed = bits(q)?;
        assert!(expected[..512 * n] != expected[512 * n..1024 * n]);
        q.clear()?;
        y.clear()?;
        start(&mut g);
        assert!(layer.try_shared_q8_prompt(&g, x, n, projections)?);
        check(&mut g, 1, count, 0)?;
        assert!(bits(q)? == packed);
        assert!(bits(y)? == expected);
    }

    // One ordinary Q6_K reader uses the same layout number as Q8_0 but
    // scales over 256 values. It overwrites scratch after both Q8_0 MMQs.
    let stride = 512 * (COLS / 256) * 210;
    let mut raw = vec![0u8; stride];
    for (i, block) in raw.as_chunks_mut::<210>().0.iter_mut().enumerate() {
        for (j, code) in block[..192].iter_mut().enumerate() {
            *code = (i * 11 + j * 7) as u8;
        }
        block[192..208].fill(1);
        block[208..].copy_from_slice(&0x2c00u16.to_le_bytes());
    }
    let data = g.alloc(stride)?;
    data.upload(&raw)?;
    layer.device.insert(
        "k6".into(),
        Matrix {
            label: "k6".into(),
            data,
            enc: Q6_K,
            kind: 6,
            blocks: Some(BlockKernel::Quant),
            cols: COLS,
            rows: 512,
            stride,
        },
    );
    let mut mixed = [("k6", group[0].1), group[1], group[2]];
    for version in 0..3 {
        let mut values = vec![0f32; n * COLS];
        for (i, v) in values.iter_mut().enumerate() {
            *v = ((i * 53 + version * 41) % 255) as f32 / 128. - 1.;
        }
        for (j, block) in values.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            block[0] = (1 << (j % 8)) as f32;
        }
        values[1..4].copy_from_slice(&[-0., f32::NAN, f32::INFINITY]);
        x.upload(&values)?;
        y.clear()?;
        start(&mut g);
        for &(name, dst) in &mixed {
            layer.mm(&g, name, x, dst, n)?;
        }
        check(&mut g, 2, 2, 1)?;
        let expected = bits(y)?;
        q.upload(&vec![0xa5u8; q.size()])?;
        y.clear()?;
        start(&mut g);
        assert!(layer.try_shared_q8_prompt(&g, x, n, &mixed)?);
        check(&mut g, 1, 2, 1)?;
        assert!(
            bits(y)? == expected,
            "mixed prompt mismatch at version {version}"
        );
        mixed.rotate_left(1);
    }
    Ok(())
}
