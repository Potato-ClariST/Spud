use super::*;

fn kv_bytes(first: usize, rows: usize) -> Vec<u8> {
    let mut data = vec![0; rows * 544];
    for (r, row) in data.as_chunks_mut::<544>().0.iter_mut().enumerate() {
        for (i, group) in row.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            group[1] = 0x24; // 1/64, exactly representable in binary16
            for (j, v) in group[2..].iter_mut().enumerate() {
                *v = ((first + r) * 53 + i * 37 + j * 19) as u8;
            }
        }
    }
    data
}

#[test]
#[ignore = "requires gfx1201; exercise both sides of the global KV cut"]
fn global_kv_segments() -> Result<()> {
    let l = TransformerLayer {
        dim: 128,
        kv: 2,
        heads: 32,
        rotary: 128,
        base: 8192.,
        scale: 0.125,
        frequencies: false,
        tied_kv: false,
    };
    for ctx in [8192, 262144] {
        let mut g = Gpu::open_dense()?;
        g.policy.decode.commit = true;
        g.policy.decode.merge = true;
        let layout = [(544, 2048), (544, 0)];
        let size = (ctx + 2048) * 544;
        let cut = ctx / 4 * 3;
        let tables = [g.alloc(48)?, g.alloc(48)?];
        let mut owners = [
            kv::Store::allocate(&mut g, &layout, tables[0], ctx, 1024, false)?,
            kv::Store::allocate(&mut g, &layout, tables[1], ctx, 1024, true)?,
        ];
        assert_eq!(owners[1].layer(1).0.live.size(), cut * 544);
        assert!(owners[1].layer(0).1.is_none());
        let initial = kv_bytes(0, ctx + 2048);
        let mut journal = vec![0u8; size];
        let work = g.alloc(128 * 32 * 130 * 4)?;
        let full = 32 * 128 * 8;
        let q = upload(
            &mut g,
            &(0..full)
                .map(|i| (i % 7) as f32 * 0.03125)
                .collect::<Vec<_>>(),
        )?;
        let gate = upload(&mut g, &vec![0.5; full])?;
        let out = g.alloc(full * 4)?;
        for store in &owners {
            store.visit(ctx, true, |span, range| span.upload(&initial[range]))?;
        }
        let mut expected = vec![0; size];
        let mut actual = vec![0; size];
        for (first, n) in [
            (cut - 1, 1),
            (cut - 2, 5),
            (cut, 1),
            (cut + 1, 1),
            (cut + 1, 3),
            (cut + 2, 8),
            (ctx - 1, 1),
            (2047, 4),
            (cut - 1, 4),
            (cut + 3, 1),
            (0, 1),
        ] {
            let len = n * 32 * 128;
            let mut reference = vec![];
            for (side, store) in owners.iter_mut().enumerate() {
                for i in 0..2 {
                    let (cache, suffix) = store.layer(i);
                    cache.pending.upload(&kv_bytes(first + 137 + i, n))?;
                    attn::Attention {
                        layer: l,
                        cap: 0.,
                        cache,
                        first,
                        rows: n,
                    }
                    .run_cached(&g, q, Some(gate), work, out, false, suffix)?;
                    let mut bits = vec![0u32; len];
                    out.read(&mut bits)?;
                    assert!(bits.iter().all(|&v| f32::from_bits(v).is_finite()));
                    if side == 0 {
                        reference.push(bits);
                    } else {
                        assert!(
                            reference[i] == bits,
                            "attention ctx={ctx} pos={first} n={n} layer={i}"
                        );
                    }
                }
                store.commit(&g, tables[side], first, n)?;
                g.sync_compute()?;
                let dst = if side == 0 {
                    &mut expected
                } else {
                    &mut actual
                };
                store.visit(ctx, true, |span, range| span.read(&mut dst[range]))?;
            }
            assert!(expected == actual, "commit ctx={ctx} pos={first} n={n}");
        }
        // A failed request can restore all layers. A completed request only
        // needs the sliding rings. Verify the suffix and journal offsets too.
        for include_global in [false, true] {
            owners[1].visit(ctx, include_global, |span, range| {
                span.upload(&initial[range])
            })?;
            owners[1].visit(ctx, true, |span, range| span.read(&mut journal[range]))?;
            assert_eq!(journal[..2048 * 544], initial[..2048 * 544]);
            let source = if include_global { &initial } else { &expected };
            assert!(journal[2048 * 544..] == source[2048 * 544..]);
        }
        assert!(owners[1].commit(&g, tables[1], ctx - 1, 2).is_err());
        assert!(owners[1].commit(&g, tables[1], cut - 1, 1025).is_err());
        eprintln!("KV-CHECK ctx={ctx} cut={cut} iterations=11");
    }
    Ok(())
}
