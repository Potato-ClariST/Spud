use super::*;

#[test]
fn replica_offsets_protect_both_fragments_and_reject_bad_ranges() {
    for width in [16, balance::TRIPLE, 2 * balance::TRIPLE] {
        let size = 2 * width + 15;
        assert_eq!(
            slot_offsets(8, size, 8, width).collect::<Vec<_>>(),
            [width + 8, 8]
        );
        assert_eq!(slot_offsets(8, size, 9, width).len(), 1);
        assert_eq!(slot_offsets(8, size, size + 1, width).len(), 0);
        assert_eq!(slot_offsets(usize::MAX, size, 0, width).len(), 0);
    }
    for width in [0, 17] {
        assert_eq!(slot_offsets(0, 1024, 0, width).len(), 0);
    }
}

#[test]
fn loans_preserve_unaligned_prefixes_and_partial_index_groups() -> Result<()> {
    let ctx = 65539;
    let r = Reserve::new(ctx, MAX_TILE, 1);
    let k = Kernels {
        rdna4: true,
        ..Default::default()
    };
    let w = Workspace::partition(&r, k)?;
    for format in [KvValue::Q8, KvValue::Q4, KvValue::Nvfp4] {
        let l = w.loans(ctx, 4097, format, 10)?;
        assert_eq!(l.kv.protected_prefix, 4097 * format.row_bytes());
        assert_eq!(l.index.protected_prefix, 1025 * 512);
        assert_eq!(
            l.index.slots,
            10 * ((ctx as usize / 4 - 1025) * 512 / balance::TRIPLE)
        );
        for view in [&l.kv, &l.index, &l.working, &l.quant] {
            assert!(view.slots > 0 && view.tail_offset >= view.protected_prefix);
            assert!(view.tail_offset + view.alias_bytes_per_region <= view.region_bytes);
            assert_eq!(
                view.slots * balance::TRIPLE,
                view.regions * view.alias_bytes_per_region
            );
        }
        assert_eq!((w.quant.offset + l.quant.tail_offset) % 16, 0);
        let full = w.loans(ctx, ctx, format, 10)?;
        assert_eq!((full.kv.slots, full.index.slots), (0, 0));
        assert!(w.loans(ctx, ctx + 1, format, 10).is_err());
    }
    Ok(())
}

#[test]
fn detects_overlapping_or_incomplete_workspace_views() -> Result<()> {
    let r = Reserve::new(4096, 4096, 1);
    let k = Kernels {
        rdna4: true,
        ..Default::default()
    };
    let mut w = Workspace::partition(&r, k)?;
    w.quant.offset -= 1;
    assert!(w.reserved_bytes().is_err());
    w.quant.offset += 2;
    assert!(w.reserved_bytes().is_err());
    w.quant.offset -= 1;
    w.stage_slots = 1;
    w.stage_slot_bytes = 32;
    assert!(w.reserved_bytes().is_err());
    Ok(())
}

#[test]
fn covers_odd_and_large_streamed_tiles_with_and_without_draft() -> Result<()> {
    let kernels = Kernels {
        rdna4: true,
        device_routing: true,
        fused_decode: true,
        stream_experts: true,
        ..Default::default()
    };
    for tile in [2053, BASE_TILE, MAX_TILE] {
        for draft in [false, true] {
            let mut r = Reserve::new(8193, tile, 1);
            r.mtp_weights = u64::from(draft);
            r.expert_staging =
                stage_bytes(tile as usize, balance::TRIPLE, kernels.stage_triples()) as u64;
            r.gpu_scratch += r.expert_staging + COUNT as u64;
            let w = Workspace::partition(&r, kernels)?;
            let mut cursor = 0;
            for span in [w.working, w.mtp_tail, w.expert_staging, w.routing, w.quant] {
                assert_eq!(span.offset, cursor);
                cursor += span.bytes;
            }
            assert_eq!(cursor as u64, r.gpu_scratch);
            assert_eq!(w.quant.offset % 16, 8);
            assert_eq!(w.quant.bytes, balance::quant_bytes(tile as usize));
            assert_eq!(w.mtp_tail.bytes, usize::from(draft) * balance::DRAFT_TAIL);
            assert_eq!(
                w.stage_slot_bytes * w.stage_slots,
                r.expert_staging as usize
            );
            assert_eq!(w.routing.bytes, COUNT);
            assert!(w.loans(8193, 8193, kernels.kv_v, 10)?.scratch_slots() > 0);
            assert_eq!(w.reserved_bytes()?, r.gpu_scratch);
        }
    }
    Ok(())
}

#[test]
fn no_stream_or_draft_leaves_only_work_and_quant() -> Result<()> {
    let r = Reserve::new(127, 512, 1);
    let w = Workspace::partition(
        &r,
        Kernels {
            rdna4: true,
            ..Default::default()
        },
    )?;
    assert_eq!(w.quant.offset, w.working.bytes);
    assert_eq!(w.quant.bytes, balance::PACK);
    assert_eq!(w.working.bytes + w.quant.bytes, r.gpu_scratch as usize);
    assert_eq!((w.stage_slots, w.copy_streams, w.mtp_tail.bytes), (0, 0, 0));
    Ok(())
}

#[test]
fn rejects_invalid_tile_truncated_spans_and_partial_slots() {
    let mut r = Reserve::new(4096, 4096, 1);
    let checked = |r: &Reserve| {
        Workspace::partition(
            r,
            Kernels {
                rdna4: true,
                ..Default::default()
            },
        )
    };
    r.prefill_tile = u64::MAX;
    assert!(checked(&r).is_err());
    r.prefill_tile = 4096;
    r.expert_staging = 1;
    assert!(checked(&r).is_err());
    r.expert_staging = 0;
    r.gpu_scratch = balance::quant_bytes(4096) as u64;
    assert!(checked(&r).is_err());
    r.gpu_scratch -= 1;
    assert!(checked(&r).is_err());
}

#[test]
fn cold_prompt_expansion_never_overwrites_a_pending_bank() {
    let bank = 262144 * 1088;
    let scratch = 760usize << 20;
    let mut previous = 8192;
    for n in (4096..=262144).step_by(61) {
        let Some(layout) = prompt_layout(bank, n * 1088, scratch, 4608, MAX_TILE as usize) else {
            previous = 4608;
            continue;
        };
        assert!((4609..=previous).contains(&layout.tile));
        previous = layout.tile;
        assert!(layout.bank_stride >= n * 1088);
        assert!(layout.work.offset >= PROMPT_BANKS * layout.bank_stride);
        assert!(layout.work.offset + layout.work.bytes <= layout.quant.offset);
        assert!(layout.quant.offset + layout.quant.bytes <= PROMPT_BANKS * bank);
        assert!(scratch >= layout.tile * 13056 * 4);
        for i in 1..PROMPT_BANKS {
            assert!(i * bank >= (i + 1) * layout.bank_stride);
        }
    }
    assert_eq!(
        prompt_layout(bank, 65536 * 1088, scratch, 4608, MAX_TILE as usize)
            .unwrap()
            .tile,
        8192
    );
    assert!(prompt_layout(bank, bank, scratch, 4608, MAX_TILE as usize).is_none());
    assert!(prompt_layout(bank, usize::MAX, scratch, 4608, MAX_TILE as usize).is_none());
    assert!(prompt_layout(bank, 4096, 100, 4608, MAX_TILE as usize).is_none());
}

#[test]
fn prompt_layout_caps_enlarged_tile_by_pinned_exchange_capacity() {
    let bank = 262144 * 1088;
    let scratch = 760usize << 20;
    let active = 65536 * 1088;
    let pinned_rows = 512 * EXCHANGE_FLOATS as usize / 2048;
    assert_eq!(pinned_rows, 4676);
    assert_eq!(
        prompt_layout(bank, active, scratch, 512, pinned_rows)
            .unwrap()
            .tile,
        4608
    );
    assert_eq!(
        prompt_layout(bank, active, scratch, 512, 2000)
            .unwrap()
            .tile,
        1920
    );
    assert!(prompt_layout(bank, active, scratch, 512, 512).is_none());
    assert!(prompt_layout(bank, active, scratch, 512, 639).is_none());
    assert_eq!(
        prompt_layout(bank, active, scratch, 512, 640).unwrap().tile,
        640
    );
}
