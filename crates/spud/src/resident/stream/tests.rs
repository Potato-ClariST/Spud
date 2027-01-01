use super::*;
use spud_format::layout::Encoding::{IQ4_XS, Q4_K};

// Prepare every route table before the first copy. Uploading tables
// between batches could synchronize the device and hide slot reuse bugs.
fn device_table(g: &mut Gpu, ids: &[usize]) -> Result<quant::Table> {
    let pairs: Vec<_> = ids
        .iter()
        .enumerate()
        .flat_map(|(slot, &id)| (0..=id).map(move |t| ((t << 8) | slot) as u32))
        .collect();
    let meta = quant::descriptors(&pairs, 0, ids.len(), 128, g.expert_kernels(128).width)?;
    let buf = g.alloc(meta.len() * 4)?;
    buf.upload(&meta)?;
    Ok(quant::Table {
        tails: [0; 2],
        pairs: buf.floats(0, pairs.len()),
        tiles: buf.floats(pairs.len(), meta.len() - pairs.len()),
    })
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_streamed_groups() -> Result<()> {
    const EXPERTS: usize = 109;
    let mut g = Gpu::open()?;
    let mut cpu = vec![];
    let mut pinned = vec![];
    let mut gpu = vec![];
    for (i, encoding) in [IQ4_XS, IQ4_XS, Q4_K].into_iter().enumerate() {
        let block = encoding.block().1;
        let mut data = vec![0u8; EXPERTS * 4096 * block];
        for (j, b) in data.chunks_exact_mut(block).enumerate() {
            for (k, v) in b.iter_mut().enumerate() {
                *v = (13 * i + 71 * j + 47 * k + 23 * (j / 4096)) as u8;
            }
            b[1] = 0x0c;
            if encoding == Q4_K {
                b[3] = 0x10;
            }
        }
        let w = g.alloc(data.len())?;
        w.upload(&data)?;
        gpu.push(w);
        let mut mapped = super::super::gpu::HostWeights::new(data.len(), true)?;
        mapped.copy_from_slice(&data);
        pinned.push(cpu::Matrix {
            overflow: None,
            first: 123,
            encoding,
            data: mapped,
        });
        cpu.push(cpu::Matrix {
            overflow: None,
            first: 123,
            encoding,
            data: data.into(),
        });
    }
    let mut routes = vec![];
    // 73 sparse IDs give 10 or 5 batches, including a short tail.
    // Each local expert i receives tokens 0 through i, as in device_table.
    let ids: Vec<usize> = (0..EXPERTS).filter(|i| i % 3 != 2).collect();
    for &i in &ids {
        for t in 0..=i {
            routes.push(((t << 8) | i) as u32);
        }
    }
    let input = g.alloc(128 * 2048 * 4)?;
    input.upload(
        &(0..128 * 2048)
            .map(|i| ((i * 37 % 113) as f32 - 56.) / 57.)
            .collect::<Vec<_>>(),
    )?;
    g.quant = Some(g.alloc(quant::token_bytes(routes.len()))?);
    let work = g.alloc(routes.len() * 1028 * 4)?;
    let out = g.alloc(routes.len() * 2048 * 4)?;
    let mut expected = vec![0f32; routes.len() * 2048];
    quant::experts(
        &g,
        [gpu[0], gpu[1], gpu[2]],
        input,
        work,
        out,
        quant::Routes::Prompt(&routes),
    )?;
    out.read(&mut expected)?;
    assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| *v != 0.));
    let mut actual = vec![0f32; expected.len()];
    let mut check_output = || -> Result<()> {
        out.read(&mut actual)?;
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        Ok(())
    };
    for r in &mut routes {
        *r += 123;
    }
    let n = ids.len();
    // Leave three experts without a destination. Retain enough batches
    // to wrap the ring, then verify the bytes after all slots were reused.
    let strides = quant::ExpertLayout::REFERENCE.strides();
    let triple: usize = strides.iter().sum();
    let mirror = g.alloc((n - 3) * triple + 32)?;
    let permutation: Vec<spud_format::ExpertId> = (0..256).rev().collect();
    for (capacity, source, gather) in [8, 16]
        .into_iter()
        .flat_map(|c| [(c, &cpu, false), (c, &pinned, true), (c, &pinned, false)])
    {
        assert!(n.div_ceil(capacity) > STAGE_SLOTS);
        g.policy.stage_triples = capacity;
        g.policy.host_gather = gather;
        let direct = source[0].data.pinned() && !gather;
        let ring = crate::plan::stage_bytes(128, 1664 * 1024, capacity);
        let pinned = if direct {
            crate::plan::stage_bytes(128, 0, capacity)
        } else {
            ring
        };
        let mut stream = Stream::with_host_bytes(g.alloc(ring)?, pinned)?;
        let mut previous = Default::default();
        assert_eq!(stream.pinned_bytes()?, pinned as u64);
        // Narrow and wide tiles also gather tokens packed once.
        let tokens = g.alloc(quant::token_bytes(128))?;
        let packed = quant::pack_tokens(&g, quant::ExpertLayout::REFERENCE, input, tokens)?;
        assert!(packed.is_some());
        g.diagnostics.profile = Some(Default::default());
        for (wide, early, packed) in [
            (false, false, packed),
            (true, true, packed),
            (false, true, None),
        ] {
            g.policy.wide_experts = wide;
            assert_eq!(g.expert_kernels(127).width, 16);
            assert_eq!(g.expert_kernels(128).width, if wide { 64 } else { 16 });
            out.clear()?;
            let matrices = [&source[0], &source[1], &source[2]];
            if early {
                // Simulate a cancellation between enqueue and first use.
                let _abandoned = stream.prepare(&g, matrices, &routes, 128, None)?;
                g.sync()?;
            }
            let first = early
                .then(|| stream.prepare(&g, matrices, &routes, 128, None))
                .transpose()?;
            let mut copies = if direct && packed.is_none() {
                mirror.clear()?;
                let slots = (0..n - 3)
                    .map(|i| mirror.part(16 + i * triple, triple))
                    .collect();
                let mut copies = InlineCopies::from_slots(slots, &previous, &[]);
                copies.bind(7, Some(&permutation))?;
                Some(copies)
            } else {
                None
            };
            stream.run(
                &g,
                matrices,
                &routes,
                (input, packed, work, out),
                copies.as_mut(),
                first,
            )?;
            check_output()?;
            if let Some(copies) = copies {
                assert_eq!(copies.ready.len(), n - 3);
                previous = copies.ready.clone();
                let mut actual = vec![0u8; triple];
                for (i, &id) in ids[..n - 3].iter().enumerate() {
                    let dst = mirror.part(16 + i * triple, triple);
                    assert_eq!(copies.ready[&u64::from(dst)], 7 * 256 + 255 - (123 + id));
                    dst.read(&mut actual)?;
                    let mut offset = 0;
                    for (src, len) in matrices.into_iter().zip(strides) {
                        ensure!(
                            &actual[offset..offset + len] == src.range(id * len, len)?,
                            "stale replica at {i}"
                        );
                        offset += len;
                    }
                }
                for offset in [0, mirror.size() - 16] {
                    let mut edge = [1u8; 16];
                    mirror.part(offset, 16).read(&mut edge)?;
                    assert_eq!(edge, [0; 16]);
                }
            }
        }
        assert_eq!(stream.triples, 3 * n);
        assert_eq!(stream.transfers, 3 * n.div_ceil(capacity));
        assert_eq!(stream.pairs, 3 * routes.len());
        assert_eq!(stream.bytes, 3 * n * 4096 * (136 * 2 + 144));
        let data = serde_json::to_value(g.diagnostics.profile.take().unwrap().into_inner())?;
        let sample = &data["prefill"]["staging"];
        assert_eq!(sample["samples"], stream.transfers + 2);
        assert_eq!(sample["ring_bytes"], ring);
        assert!(sample["uploaded_bytes"].as_u64().unwrap() > stream.bytes as u64);
        assert!(sample["peak_held_bytes"].as_u64().unwrap() <= ring as u64);
        // Three full runs and two abandoned first batches. A direct batch
        // copies each run of adjacent IDs per matrix plus its route table.
        let copies = |batch: &[usize]| {
            if direct {
                3 * batch.chunk_by(|a, b| *b == a + 1).count() + 1
            } else {
                1
            }
        };
        let run: usize = ids.chunks(capacity).map(copies).sum();
        assert_eq!(stream.copies, 3 * run + 2 * copies(&ids[..capacity]));
        if direct {
            // GPU prompt groups skip the host-buffer wait in prepare().
            // Exercise that path through a wrap with no intervening reads.
            g.policy.wide_experts = true;
            let batches = ids
                .chunks(capacity)
                .map(|batch| Ok((batch, device_table(&mut g, batch)?)))
                .collect::<Result<Vec<_>>>()?;
            let matrices = [&source[0], &source[1], &source[2]];
            let previous_copies = stream.copies;
            out.clear()?;
            // Keep one unfenced wrap and verify separate upload waits
            // on the second run, using the same device-resident tables.
            if capacity == 16 {
                let mut profile = super::super::profile::Profile::new(true, None);
                profile.begin(false, 128);
                g.diagnostics.profile = Some(profile.into());
            }
            let mut begin = 0;
            for (batch, table) in batches {
                let transfer = stream.prepare_device(&g, matrices, batch, Some(table), None)?;
                let dest = out.floats(begin * 2048, table.len() * 2048);
                stream.consume(&g, transfer, (input, packed), work, dest)?;
                begin += table.len();
            }
            assert_eq!(begin, routes.len());
            check_output()?;
            if let Some(profile) = g.diagnostics.profile.take() {
                let data = serde_json::to_value(profile.into_inner())?;
                let waits = &data["prefill"]["operators"]["input"]["stream.wait_ready"];
                assert_eq!(waits["calls"], n.div_ceil(capacity));
                assert_eq!(waits["bytes"], n * 4096 * (136 * 2 + 144));
            }
            // Device metadata needs no extra copy per batch.
            assert_eq!(stream.copies - previous_copies, run - n.div_ceil(capacity));

            // Keep the full first batch, mix sources after it, and reject
            // one matching address with insufficient space for a triple.
            let slots: Vec<_> = (0..n - 3)
                .filter(|&i| i < capacity || i % 2 == 0)
                .map(|i| {
                    mirror.part(
                        16 + i * triple,
                        if i == capacity { triple - 4 } else { triple },
                    )
                })
                .collect();
            let reused = slots.len() - 1;
            let mut prior = InlineCopies::from_slots(slots, &previous, &[triple; 8]);
            prior.bind(7, Some(&permutation))?;
            let before = stream.bytes;
            assert_eq!(stream.replica_bytes, 0);
            out.clear()?;
            let _cancelled = stream.prepare(&g, matrices, &routes, 128, Some(&prior))?;
            // Keep one unfenced mixed run. On the other, check that all
            // diagnostics count host uploads only, including the table.
            if capacity == 16 {
                let mut profile = super::super::profile::Profile::new(true, None);
                profile.begin(false, 128);
                g.diagnostics.profile = Some(profile.into());
            }
            let first = stream.prepare(&g, matrices, &routes, 128, Some(&prior))?;
            stream.run(
                &g,
                matrices,
                &routes,
                (input, packed, work, out),
                Some(&mut prior),
                Some(first),
            )?;
            check_output()?;
            assert!(prior.ready.is_empty());
            assert_eq!(stream.replica_bytes, reused * triple);
            assert_eq!(stream.bytes - before, (n - reused) * triple);
            if let Some(profile) = g.diagnostics.profile.take() {
                let data = serde_json::to_value(profile.into_inner())?;
                let staging = &data["prefill"]["staging"];
                let uploaded = staging["uploaded_bytes"].as_u64().unwrap() as usize;
                assert!(uploaded > stream.bytes - before && uploaded < n * triple);
                for op in ["stream.direct", "stream.stage", "stream.wait_ready"] {
                    let event = &data["prefill"]["operators"]["input"][op];
                    assert_eq!(event["calls"], staging["samples"]);
                    assert_eq!(event["bytes"], uploaded);
                }
            }

            // Reuse the same read-only map in GPU groups. In particular
            // the first batch has neither a table nor a host weight upload.
            let batches = ids
                .chunks(capacity)
                .map(|batch| Ok((batch, device_table(&mut g, batch)?)))
                .collect::<Result<Vec<_>>>()?;
            let before = stream.bytes;
            out.clear()?;
            let mut begin = 0;
            for (i, (ids, table)) in batches.into_iter().enumerate() {
                let early = i % 2 == 0;
                let batch = stream.prepare_device(
                    &g,
                    matrices,
                    ids,
                    (!early).then_some(table),
                    Some(&prior),
                )?;
                let batch = if early {
                    batch.bind(table, ids.len())?
                } else {
                    batch
                };
                let dest = out.floats(begin * 2048, table.len() * 2048);
                stream.consume(&g, batch, (input, packed), work, dest)?;
                begin += table.len();
            }
            check_output()?;
            assert_eq!(stream.replica_bytes, 2 * reused * triple);
            assert_eq!(stream.bytes - before, (n - reused) * triple);
        }
    }
    Ok(())
}
