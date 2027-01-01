use super::*;
use crate::resident::{moe::group_routes, weights::quant::descriptors};

fn read(span: Span) -> Result<Vec<u32>> {
    let mut words = vec![0; span.size() / 4];
    span.read(&mut words)?;
    Ok(words)
}

#[test]
#[ignore = "requires native gfx1201 and verified SPUD_TEST_MODEL"]
fn device_prompt_normalization() -> Result<()> {
    use crate::{
        plan,
        resident::{Cursor, Runtime, hip, run, tests::resident_options},
        tokenizer,
    };
    use spud_reference::Model;
    let opts = resident_options(&[
        "--ctx",
        "262144",
        "--gpu-mib",
        "12288",
        "--threads",
        "8",
        "--rdna4",
        "--stream-experts",
        "--prefill-chunk",
        "4096",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (placement, threads) = plan::resident(&pack, &opts.limits)?;
    plan::check_extra(&opts.limits, &placement, 0, 256 << 20)?;
    let mut rt = Runtime::load(gpu, &pack, &placement, 262144, threads)?;
    // Compact routing has no FP16 kernels, so only the others can match it.
    rt.gpu.policy.prompt16 = false;
    let script =
        include_str!("../../../../../tests/fixtures/optimizer-5ada87c.txt").replace("\r\n", "\n");
    let ids = tokenizer::encode(&pack.inventory.tokenizer, &format!("{script}\n{script}"))?;
    let guard = || run::guard(&hip::readings()?, opts.limits.host_headroom_mib << 20);
    let mut reference = None;
    let mut expected = None;
    // Compact control, two GPU softmax replays, the host override and
    // two ordinary grouped runs with direct host normalization.
    for (grouped, device, restore_host) in [
        (false, false, false),
        (true, true, false),
        (true, true, false),
        (true, true, true),
        (true, false, false),
        (true, false, false),
    ] {
        guard()?;
        rt.gpu.policy.compact_routing = !grouped;
        rt.gpu.policy.gpu_prompt_groups = grouped;
        rt.gpu.policy.gpu_prompt_softmax = device;
        rt.gpu.diagnostics.prompt_audit = grouped.then(|| {
            Audit {
                restore_host,
                ..Audit::default()
            }
            .into()
        });
        rt.cache.mutable().clear()?;
        let mut cursor = Cursor::START;
        let logits = rt.chunk(&pack, &mut cursor, &ids[..4096], true, None, guard)?;
        let state = rt.cache.checkpoint(cursor)?;
        let hashes = {
            use sha2::{Digest, Sha256};
            let mut hash = Sha256::new();
            for v in &logits {
                ensure!(v.is_finite());
                hash.update(v.to_le_bytes());
            }
            (hash.finalize(), Sha256::digest(&state.mutable))
        };
        let baseline = reference.get_or_insert(hashes);
        let exact = hashes == *baseline;
        eprintln!(
            "{:?}, exact logits and state: {exact}",
            rt.gpu.diagnostics.prompt_audit
        );
        if !device || restore_host {
            if grouped && !device {
                assert_eq!(
                    rt.gpu
                        .diagnostics
                        .prompt_audit
                        .as_ref()
                        .unwrap()
                        .borrow()
                        .changed,
                    0
                );
            }
            ensure!(exact, "host-normalized grouping changed state or logits");
        } else {
            let previous = expected.get_or_insert(hashes);
            ensure!(*previous == hashes, "grouped replay diverged");
        }
    }
    guard()
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_prompt_groups() -> Result<()> {
    let mut g = Gpu::open()?;
    let (mut changed, mut compared, mut max_error) = (0, 0, 0f32);
    let map: Vec<spud_format::ExpertId> = (0u8..=255)
        .map(|x| u16::from(x.wrapping_mul(37).wrapping_add(71)))
        .collect();
    let published = g.alloc(256)?;
    published.upload(&crate::resident::weights::compact_map(&map)?)?;
    for n in [128, 129, 159, 160, 161, 513, 4096, 8192] {
        let scores = g.alloc(n * 256 * 4)?;
        let mix = g.alloc(n * 16 * 4)?;
        let mut pinned = vec![0.; 256 + n * 8];
        let mut data = vec![0f32; n * 256];
        for (token, row) in data.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            if token % 5 == 0 {
                row.fill(-0.);
                row[255] = 0.;
            } else if token % 5 == 1 {
                row[0] = 1e20;
                row[1..].fill(-1e20);
            } else {
                for (i, score) in row.iter_mut().enumerate() {
                    *score = ((i * 17 + token * 47 + i * token * 23) % 4093) as f32 / 133.;
                }
            }
        }
        for (first, slots, device) in [
            (0, None, None),
            (97, Some(map.as_slice()), None),
            (129, Some(map.as_slice()), Some(published)),
            (256, None, None),
        ] {
            let mut routes = vec![];
            let mut expected = vec![0.; n * 16];
            let mut expected_counts = [5; 256];
            let split = group_routes(
                &data,
                first,
                &mut routes,
                &mut expected,
                Some(&mut expected_counts),
                slots,
            )?;
            for (wide, capacity, bucket, fixed) in [
                (false, 8, false, false),
                (true, 8, false, false),
                (false, 16, false, false),
                (true, 16, false, false),
                (true, 8, true, false),
                (true, 16, true, false),
                (true, 8, false, true),
                (true, 16, false, true),
            ] {
                g.policy.split_mmq = bucket;
                let check_tiles = |table: Table, words: &[u32]| -> Result<()> {
                    let mut expected = words.as_chunks::<3>().0.to_vec();
                    if bucket {
                        expected.sort_by_key(|t| match t[2] {
                            1..=16 => 0,
                            17..=32 => 1,
                            _ => 2,
                        });
                        assert_eq!(
                            table.tails,
                            [
                                expected.iter().filter(|t| t[2] <= 16).count(),
                                expected
                                    .iter()
                                    .filter(|t| (17..=32).contains(&t[2]))
                                    .count()
                            ]
                        );
                    } else {
                        assert_eq!(table.tails, [0, 0]);
                    }
                    assert_eq!(read(table.tiles)?, expected.as_flattened());
                    Ok(())
                };
                g.policy.stage_triples = capacity;
                g.policy.wide_experts = wide;
                scores.upload(&data)?;
                let mut counts = [5; 256];
                let (plan, _) = Plan::build(
                    &g,
                    scores,
                    mix,
                    (first, slots, device),
                    Some(&mut counts),
                    &mut pinned,
                    if fixed {
                        Grouping::Fixed
                    } else if bucket {
                        Grouping::Adaptive
                    } else {
                        Grouping::Compact
                    },
                    || Ok(()),
                )?;
                assert_eq!(counts, expected_counts);
                assert_eq!(read(plan.pairs)?, routes);
                let width = g.expert_kernels(n).width;
                assert_eq!(plan.resident.len(), split);
                let meta = descriptors(&routes[..split], 0, first, n, width)?;
                check_tiles(plan.resident, &meta[split..])?;
                let mut start = split;
                let mut touched = 0;
                for (index, upload) in plan.uploads.iter().enumerate() {
                    assert_eq!(upload.begin, start);
                    let end = start + upload.table.len();
                    let src = &routes[start..end];
                    assert_eq!(read(upload.table.pairs)?, src);
                    let mut local = Vec::new();
                    let mut ids = vec![];
                    for group in src.chunk_by(|a, b| a & 255 == b & 255) {
                        let id = if fixed {
                            ((group[0] & 255) - first as u32) % capacity as u32
                        } else {
                            ids.len() as u32
                        };
                        ids.push((group[0] & 255) as usize - first);
                        local.extend(group.iter().map(|r| (r & !255) | id));
                    }
                    touched += ids.len();
                    if fixed {
                        ids =
                            (index * capacity..((index + 1) * capacity).min(256 - first)).collect();
                    }
                    assert_eq!(upload.ids(), ids);
                    assert!(ids.len() <= capacity);
                    let meta = descriptors(&local, 0, ids.len(), n, width)?;
                    check_tiles(upload.table, &meta[local.len()..])?;
                    start = end;
                }
                assert_eq!(start, 8 * n);
                assert_eq!(plan.distinct, touched);
                let mut actual = vec![0f32; n * 16];
                mix.read(&mut actual)?;
                for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                    if i % 16 >= 8 {
                        assert_eq!(a, b, "wrong inverse slot {i}");
                    } else {
                        compared += 1;
                        changed += usize::from(a.to_bits() != b.to_bits());
                        max_error = max_error.max((a - b).abs());
                        assert!((a - b).abs() <= 2e-7, "weight {i}: {a} vs {b}");
                    }
                }
            }
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            data[n * 256 - 1] = invalid;
            scores.upload(&data)?;
            let mut counts = [0; 256];
            assert!(
                Plan::build(
                    &g,
                    scores,
                    mix,
                    (70, None, None),
                    Some(&mut counts),
                    &mut pinned,
                    Grouping::Compact,
                    || Ok(())
                )
                .is_err()
            );
            assert_eq!(counts, [0; 256]);
        }
    }
    eprintln!(
        "prompt weights: {changed} of {compared} changed bits, max absolute error {max_error}"
    );
    assert_eq!(changed, 0);
    Ok(())
}
