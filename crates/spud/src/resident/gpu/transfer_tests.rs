use super::*;
use crate::plan::{COPY_STREAMS, STAGE_SLOTS};

#[test]
fn page_copy_encodes_single_and_mixed_experts_and_bounds_the_grid() -> Result<()> {
    const PAGE: usize = 4096;
    let gate = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x10_0000, 98 * PAGE) };
    let up = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x20_0000, 110 * PAGE) };
    let down = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x30_0000, 144 * PAGE) };
    let dst = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x40_0010, 416 * PAGE) };
    let list = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x80_0008, 3 * PageCopy::BYTES) };
    assert_eq!(PageCopy::BYTES, 40);
    let triple = PageCopy::checked(dst, &[gate, up, down])?;
    let pair = PageCopy::checked(dst, &[up, down])?;
    let single = PageCopy::checked(dst, &[down])?;
    assert_eq!(
        triple.0,
        [
            0x40_0010,
            0x10_0000,
            0x20_0000,
            0x30_0000,
            98 | 110 << 20 | 144 << 40
        ]
    );
    assert_eq!(
        pair.0,
        [0x40_0010, 0x20_0000, 0x30_0000, 0, 110 | 144 << 20]
    );
    assert_eq!(single.0, [0x40_0010, 0x30_0000, 0, 0, 144]);
    assert_eq!(
        PageGrid::dimensions(list, &[single, triple, pair])?,
        [352, 3]
    );
    assert_eq!(PageGrid::dimensions(list, &[single])?, [144, 1]);
    assert!(PageGrid::dimensions(list, &[]).is_err());
    assert!(PageGrid::dimensions(list, &[single; 4]).is_err());
    assert!(PageGrid::dimensions(list.part(0, 39), &[single]).is_err());
    assert!(PageGrid::dimensions(list.part(4, 40), &[single]).is_err());
    assert!(
        PageGrid::dimensions(
            /* SAFETY: layout test only. */ unsafe { Span::from_addr(0, 40) },
            &[single]
        )
        .is_err()
    );
    assert!(
        PageGrid::dimensions(
            /* SAFETY: layout test only. */ unsafe { Span::from_addr(u64::MAX - 7, 40) },
            &[single]
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn page_copy_rejects_truncation_alias_and_out_of_range_counts() -> Result<()> {
    const PAGE: usize = 4096;
    const LIMIT: usize = 1 << 20;
    let dst = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x1_0000, 3 * PAGE) };
    let src = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x2_0000, PAGE) };
    assert!(PageCopy::checked(dst, &[]).is_err());
    assert!(PageCopy::checked(dst, &[src; 4]).is_err());
    assert!(PageCopy::checked(dst.part(0, 2 * PAGE - 1), &[src; 2]).is_err());
    for bad in [
        /* SAFETY: layout test only. */ unsafe { Span::from_addr(0, PAGE) },
        /* SAFETY: layout test only. */ unsafe { Span::from_addr(17, PAGE) },
        /* SAFETY: layout test only. */ unsafe { Span::from_addr(u64::MAX - 15, PAGE) },
        src.part(0, 0),
        src.part(0, PAGE - 1),
        dst.part(2 * PAGE, PAGE),
    ] {
        assert!(PageCopy::checked(dst, &[src, src, bad]).is_err());
    }
    for address in [0, 31, u64::MAX - 15, u64::from(src) + 16] {
        assert!(
            PageCopy::checked(
                /* SAFETY: layout test only. */ unsafe { Span::from_addr(address, PAGE) },
                &[src]
            )
            .is_err()
        );
    }
    // The sum may be page-aligned even though two component sizes are not.
    assert!(PageCopy::checked(dst, &[src.part(0, PAGE - 16), src.part(0, 16)]).is_err());
    let wide = /* SAFETY: layout test only. */ unsafe { Span::from_addr(1 << 36, 3 * LIMIT * PAGE) };
    let max = /* SAFETY: layout test only. */ unsafe { Span::from_addr(4096, (LIMIT - 1) * PAGE) };
    let triple = PageCopy::checked(wide, &[max; 3])?;
    assert_eq!(triple.0[4], (1u64 << 60) - 1);
    assert_eq!(PageGrid::dimensions(dst, &[triple])?, [3 * (LIMIT - 1), 1]);
    assert!(
        PageCopy::checked(
            wide,
            &[
                /* SAFETY: layout test only. */
                unsafe { Span::from_addr(4096, LIMIT * PAGE) }
            ]
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn pin_exhaustion_only_allows_pageable_synchronous_exchange() -> Result<()> {
    NEXT_PIN_ERROR.set(Some(HIP_ERROR_OUT_OF_MEMORY));
    let mut exchange = Exchange::new(2, false)?;
    let bytes = 2 * crate::plan::EXCHANGE_FLOATS * 4;
    assert_eq!(exchange.batch.allocation()?, (0, bytes));
    exchange.batch.bytes().fill(0xff);
    assert!(
        exchange
            .batch
            .data()
            .iter()
            .all(|v| v.to_bits() == u32::MAX)
    );
    NEXT_PIN_ERROR.set(Some(HIP_ERROR_OUT_OF_MEMORY));
    assert!(Pinned::new(16).err().unwrap().is::<PinExhausted>());
    NEXT_PIN_ERROR.set(Some(1));
    assert!(Exchange::new(2, false).is_err());
    Ok(())
}

#[test]
fn reject_partial_transfer_words_before_allocating() {
    for size in [0, 1, 3, 5, 1023] {
        assert!(Transfer::new(Span(null_mut(), size), size, None).is_err());
    }
    for bytes in [0, 3, 1028] {
        assert!(Transfer::new(Span(null_mut(), 1024), bytes, None).is_err());
    }
    for tail in 1..STAGE_SLOTS * 4 {
        assert!(super::super::stream::Stream::new(Span(null_mut(), 4096 + tail)).is_err());
    }
}

#[test]
fn weight_rows_stay_in_one_allocation() -> Result<()> {
    let bytes: Vec<u8> = (0..40).collect();
    // The visible host allocation may already be a suffix after promotion.
    let slab = &bytes[8..];
    assert_eq!(weight_rows(slab, 1, 2, 8)?, &bytes[16..32]);
    assert_eq!(weight_rows(slab, 3, 1, 8)?, &bytes[32..]);
    for (first, count, stride) in [
        (3, 2, 8),
        (4, 1, 8),
        (0, 1, 0),
        (0, 0, 8),
        (usize::MAX, 1, 8),
        (1, usize::MAX, 8),
    ] {
        assert!(weight_rows(slab, first, count, stride).is_err());
    }
    // A pageable allocation may be gathered but must never be a DMA source.
    let pageable = HostWeights::from(bytes);
    assert!(CopySource::weights(&pageable, 0, 1, 8).is_err());
    Ok(())
}

#[test]
fn staged_weight_layout_preserves_replica_offsets_and_host_capacity() -> Result<()> {
    // Inspect the byte plan only. No host pin, device allocation or HIP call.
    let host = [0u8; 48];
    let up = CopySource::Pinned(PinnedRange(&host[..16]));
    let down = CopySource::Pinned(PinnedRange(&host[16..]));
    let pair = CopyLayout::checked(&[up, down], 48, 4)?;
    assert_eq!((pair.bytes, pair.local), (48, 0));
    assert!(pair.replicas.is_empty());
    let replica = |len| CopySource::Replica(Span(null_mut(), len));
    let copies = [up, replica(8), down, replica(12), CopySource::Prepared(4)];
    let plan = CopyLayout::checked(&copies, 72, 4)?;
    assert_eq!((plan.bytes, plan.local), (72, 20));
    let holes: Vec<_> = plan
        .replicas
        .iter()
        .map(|(at, s)| (*at, s.size()))
        .collect();
    assert_eq!(holes, [(16, 8), (56, 12)]);
    assert!(CopyLayout::checked(&copies, 71, 4).is_err());
    assert!(CopyLayout::checked(&copies, 72, 3).is_err());
    assert!(CopyLayout::checked(&[replica(usize::MAX), up], usize::MAX, 4).is_err());
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_transfer_ring_reuses_slots_after_abandoned_round() -> Result<()> {
    const SLOT: usize = 16 * 1024;
    const RING: usize = STAGE_SLOTS * SLOT;
    const ROUNDS: usize = 5;
    const ABANDONED: usize = 2;

    let mut gpu = Gpu::open()?;
    let ring = gpu.alloc(RING)?;
    let snapshots = gpu.alloc((ROUNDS - 1) * RING)?;
    snapshots.clear()?;
    // Every direct DMA gets a distinct immutable source until the ring drains.
    let mut pinned = Pinned::new(ROUNDS * RING / 4)?;
    for (i, byte) in pinned.bytes().iter_mut().enumerate() {
        *byte = (i * 17 + (i / 1024) * 7 + (i / SLOT) * 31) as u8;
    }
    let source: &[u8] = pinned.bytes();
    let mut expected = Vec::with_capacity(snapshots.size());
    let mut slots: Vec<Transfer> = Vec::with_capacity(STAGE_SLOTS);
    for i in 0..STAGE_SLOTS {
        let share = (i >= COPY_STREAMS).then(|| &slots[i % COPY_STREAMS]);
        let slot = Transfer::new(ring.part(i * SLOT, SLOT), SLOT, share)?;
        slots.push(slot);
    }
    assert_eq!((STAGE_SLOTS, COPY_STREAMS), (4, 2));
    assert_ne!(slots[0].stream, slots[1].stream);
    assert_eq!(slots[0].stream, slots[2].stream);
    assert_eq!(slots[1].stream, slots[3].stream);
    assert_eq!(slots[0].sampled_bytes()?, (0, 0));

    let submitted = (|| -> Result<()> {
        let mut abandoned = Vec::new();
        for round in 0..ROUNDS {
            for (i, slot) in slots.iter_mut().enumerate() {
                let start = round * RING + i * SLOT;
                let src = &source[start..start + SLOT];
                let direct = (round + i) % 2 == 1;
                let staged = if direct {
                    // Swap unequal segments to exercise both scatter descriptors.
                    let (a, b) = src.split_at(1024);
                    slot.enqueue_sources(&[
                        CopySource::Pinned(PinnedRange(b)),
                        CopySource::Pinned(PinnedRange(a)),
                    ])?
                } else {
                    slot.prepare()?.copy_from_slice(src);
                    slot.enqueue(SLOT)?
                };
                if round == ABANDONED {
                    let (held, pending) = slot.sampled_bytes()?;
                    assert_eq!(held, SLOT);
                    assert!(pending == 0 || pending == SLOT);
                    abandoned.push(staged);
                    continue; // No reader and no new used event for this generation.
                }
                if round == ABANDONED + 1 {
                    let stale = abandoned.remove(0);
                    assert!(
                        slot.consume(stale, None, |_| panic!("stale batch was read"))
                            .is_err()
                    );
                }
                // The ordered device copy is the consumer. A synchronous host
                // read here would hide an early overwrite by the copy stream.
                let interrupt = round == 0 && i == 0;
                let result = slot.consume(staged, None, |src| {
                    snapshots.part(expected.len(), SLOT).copy_from(src)?;
                    ensure!(!interrupt, "interrupted after submission");
                    Ok(())
                });
                if interrupt {
                    assert_eq!(
                        result.unwrap_err().to_string(),
                        "interrupted after submission"
                    );
                } else {
                    result?;
                }
                let offset = expected.len();
                expected.extend_from_slice(src);
                if direct {
                    expected[offset..].rotate_left(1024);
                }
            }
        }
        gpu.sync()?;
        for slot in &slots {
            assert_eq!(slot.sampled_bytes()?, (0, 0));
        }
        Ok(())
    })();
    // In particular on an early HIP error, drop the stream owners first so
    // they drain the borrowers before their host buffers or sources are freed.
    for slot in slots {
        drop(slot);
    }
    submitted?;
    assert_eq!(expected.len(), snapshots.size());
    let mut actual = vec![0u8; snapshots.size()];
    snapshots.read(&mut actual)?;
    if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
        anyhow::bail!(
            "transfer snapshot {}, slot {}, byte {}: {} != {}",
            i / RING,
            i % RING / SLOT,
            i % SLOT,
            actual[i],
            expected[i]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_cold_weight_uploads() -> Result<()> {
    let mut g = Gpu::open()?;
    const SIZE: usize = (9 << 20) + 151;
    let dst = g.alloc(SIZE + 4)?;
    let expected: Vec<_> = (0..SIZE).map(|i| (i * 137 + i / 97) as u8).collect();
    for fallback in [false, true] {
        if fallback {
            NEXT_PIN_ERROR.set(Some(HIP_ERROR_OUT_OF_MEMORY));
        }
        let mut loader = WeightUploads::new()?;
        if fallback {
            assert!(matches!(loader.slots[0], HostRows::Pageable(_)));
        }
        dst.clear()?;
        loader.append(&mut &[1u8; 3][..], dst, 0, 3)?;
        assert!(loader.append(&mut &[2u8; 4][..], dst, 4, 4).is_err());
        let mut source = expected.as_slice();
        let mut start = 0;
        for end in [37, 37, 2048, (5 << 20) + 77, SIZE - 1, SIZE] {
            loader.append(&mut source, dst.part(0, SIZE), start, end - start)?;
            start = end;
        }
        loader.finish()?;
        assert_eq!(loader.copies, 3);
        let mut actual = vec![0u8; SIZE + 4];
        dst.read(&mut actual)?;
        assert!(actual[..SIZE] == expected);
        assert_eq!(&actual[SIZE..], &[0; 4]);
        assert!(source.is_empty());
        // A short second read can leave an upload pending. Drop must
        // drain it before releasing the first pinned allocation.
        let mut truncated = &expected[..(4 << 20) + 1];
        assert!(loader.append(&mut truncated, dst, 0, SIZE).is_err());
        drop(loader);
    }
    Ok(())
}

// One lost 64-byte line stays wrong until the worker exits. The former kernel
// failed about one round in 180, so this length caught it nine times in ten.
#[test]
#[ignore = "requires native gfx1201"]
fn device_mapped_swaps_keep_every_word() -> Result<()> {
    const STRIDE: usize = 557_056;
    const WORDS: usize = STRIDE / 4;
    const FIRST: usize = 82;
    const HOST: usize = 256 - FIRST;
    const ROUNDS: usize = 400;
    let tag = |id: usize, word: usize| (id as u32) << 20 | word as u32;
    let mut gpu = Gpu::open()?;
    let device = gpu.alloc(FIRST * STRIDE)?;
    let table = gpu.alloc(256)?;
    let (mut host, mapped) = Exchange::map(HOST * WORDS)?;
    let mut vram: Vec<u32> = (0..FIRST * WORDS)
        .map(|i| tag(i / WORDS, i % WORDS))
        .collect();
    device.upload(&vram)?;
    for (i, word) in host.data().iter_mut().enumerate() {
        *word = f32::from_bits(tag(FIRST + i / WORDS, i % WORDS));
    }
    let mut owner: Vec<usize> = (0..256).collect();
    let mut seed = 7u32;
    let mut random = |n: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % n
    };
    for round in 0..ROUNDS {
        for _ in 0..100 {
            let count = 1 + random(60);
            let mut cold: Vec<_> = (0..FIRST).collect();
            let mut hot: Vec<_> = (0..HOST).collect();
            let mut pairs = [0u8; 256];
            for pair in pairs.as_chunks_mut::<2>().0.iter_mut().take(count) {
                let a = cold.swap_remove(random(cold.len()));
                let b = hot.swap_remove(random(hot.len()));
                *pair = [a as u8, b as u8];
                owner.swap(a, FIRST + b);
            }
            table.upload(&pairs)?;
            gpu.grid(
                c"swap_mapped",
                "swap_mapped",
                [STRIDE.div_ceil(4096), count],
                256,
                &mut [
                    device.into(),
                    mapped.into(),
                    table.into(),
                    (STRIDE as u32 / 16).into(),
                ],
            )?;
            gpu.sync()?;
        }
        device.read(&mut vram)?;
        let words = vram
            .iter()
            .copied()
            .chain(host.data().iter().map(|v| v.to_bits()));
        let wrong = words
            .enumerate()
            .find(|&(i, word)| word != tag(owner[i / WORDS], i % WORDS));
        assert_eq!(wrong, None, "round {round}");
    }
    Ok(())
}
