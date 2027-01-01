//! Prefill, selection and checkpoint replay across sparse boundaries.
use super::*;
use crate::plan::qwen4_attention as qsa;
use sha2::{Digest, Sha256};
use spud_format::graph::Role;

// The pending sum of an incomplete four-token group belongs to the
// mutable checkpoint. Only completed groups have a live index entry.
fn appended_spans(cache: &Cache, from: usize, to: usize) -> impl Iterator<Item = (Span, Span)> {
    assert!(from <= to && to <= cache.ctx);
    let stride = cache.values.row_bytes();
    cache.kv.iter().enumerate().map(move |(i, kv)| {
        let start = (i * (cache.ctx / 4) + from / 4) * 512;
        (
            kv.part(from * stride, (to - from) * stride),
            cache.blocks().part(start, (to / 4 - from / 4) * 512),
        )
    })
}

// Restore replaces the mutable checkpoint, including any incomplete pooled
// key. Only clear KV rows and newly completed keys after that checkpoint.
fn clear_appended(cache: &Cache, from: usize, to: usize) -> Result<()> {
    for (kv, index) in appended_spans(cache, from, to) {
        kv.clear()?;
        if index.size() != 0 {
            index.clear()?;
        }
    }
    Ok(())
}

impl Runtime {
    // These tests use full Qwen4 target tiles, not draft or verifier rows.
    // Derive eligible groups independently of dispatch and its counters.
    pub(in crate::resident) fn expected_q8_prompt_groups(&self) -> [usize; 2] {
        self.expected_q8_prompt_counts().0
    }

    fn expected_q8_prompt_counts(&self) -> ([usize; 2], usize) {
        let mut groups = [0, 0];
        let mut pairs = 0;
        for (i, layer) in self.weights.layers.iter().enumerate() {
            let q8 = |name: &str| layer.encoding(name) == Encoding::Q8_0;
            if i % 4 == 3 {
                let count = ["attn_k.weight", "attn_v.weight", "attn_q.weight"]
                    .into_iter()
                    .filter(|name| q8(name))
                    .count();
                groups[0] += usize::from(count >= 2);
                pairs += usize::from(count == 2);
            }
            if q8("ffn_gate_shexp.weight") && q8("ffn_up_shexp.weight") {
                groups[1] += 1;
            }
        }
        (groups, pairs)
    }
}

fn appended(cache: &Cache, from: usize, to: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let (mut rows, mut keys) = (Vec::new(), Vec::new());
    for (kv, index) in appended_spans(cache, from, to) {
        for (span, bytes) in [(kv, &mut rows), (index, &mut keys)] {
            if span.size() != 0 {
                let at = bytes.len();
                bytes.resize(at + span.size(), 0);
                span.read(&mut bytes[at..])?;
            }
        }
    }
    Ok((rows, keys))
}

/// Restore `base`, whose cursor comes from the live run, and check the position
/// and the token history. A replay cannot see an error that all runs share.
fn restore(cache: &Cache, base: &Checkpoint) -> Result<Cursor> {
    let cursor = cache.restore(base)?;
    assert_eq!(cursor, base.cursor, "wrong restored cursor");
    Ok(cursor)
}

/// Check the positions that a row with `visible` tokens reads, without another
/// run to compare: all of them up to the dense limit, then 512 complete pages
/// in order and every token of the incomplete one.
fn check_selection(row: &[u32], visible: usize) -> Result<()> {
    const PAGE: u32 = qsa::PAGE_SIZE as u32;
    let end = visible as u32;
    let partial = end - end % PAGE;
    let valid = if visible <= qsa::DENSE_LIMIT {
        row.iter().copied().eq(0..end)
    } else if let Some((ranked, tail)) = row.split_at_checked(qsa::SELECTED) {
        let whole =
            |p: &[u32; qsa::PAGE_SIZE]| p[0].is_multiple_of(PAGE) && p[3] == p[0] + PAGE - 1;
        tail.iter().copied().eq(partial..end)
            && ranked.is_sorted_by(|a, b| a < b)
            && ranked.last().is_some_and(|&last| last < partial)
            && ranked.as_chunks().0.iter().all(whole)
    } else {
        false
    };
    ensure!(valid, "wrong positions for {visible} visible tokens");
    Ok(())
}

#[test]
fn selection_check_rejects_wrong_positions() {
    check_selection(&[0, 1, 2], 3).unwrap();
    assert!(check_selection(&[0, 1, 3], 3).is_err());
    for visible in 2052..2060 {
        let scores: Vec<_> = (0..visible / 4).map(|i| (i * 37 % 101) as f32).collect();
        let row = selected(&scores, visible);
        check_selection(&row, visible).unwrap();
        // Each change breaks one condition of the check and keeps the others.
        let rejects = |change: &dyn Fn(&mut Vec<u32>)| {
            let mut wrong = row.clone();
            change(&mut wrong);
            assert!(check_selection(&wrong, visible).is_err());
        };
        // The last position before a page that was not selected.
        let gap = row.windows(2).position(|p| p[1] > p[0] + 1).unwrap();
        rejects(&|row| row.truncate(2047));
        rejects(&|row| row.push(0));
        rejects(&|row| row[..8].rotate_left(4));
        rejects(&|row| row[gap] += 1);
        rejects(&|row| row[gap - 3..=gap].iter_mut().for_each(|p| *p += 1));
        // A page that is not complete yet.
        rejects(&|row| {
            for (p, new) in row[2044..2048].iter_mut().zip(visible as u32 / 4 * 4..) {
                *p = new;
            }
        });
    }
}

#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL"]
fn prefill_replay() -> Result<()> {
    // Decode steps have other matrix kernels than tiles, so both sides are
    // tiles. A cut keeps every bit if the kernels and the attention sums stay
    // the same. The kernels do from 2 to 15 rows. The sums do if `Gqa8::splits`
    // gives each group of 16 tokens a split of its own, as in the short cases,
    // or the same count to every tile, as from 2 to 4 rows in the long ones.
    let options = resident_options(&["--ctx", "4096", "--gpu-mib", "12288", "--stream-experts"])?;
    // The long cases rank pages for three rows against one and two, and then
    // for four against two and two. An error tied to the row count then differs.
    compare_tiles(options, [&[4, 13, 7, 15, 9], &[4, 4]], |len| {
        vec![len / 2, len]
    })
}

#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL with IQ4_XS, IQ4_XS and Q4_K experts"]
fn fp32_prefill_replay() -> Result<()> {
    // Compare serial and batched projections with the same FP32 FMA tree
    // and recurrence. Production MMQ and MMVQ use different Q8_1 layouts.
    let mut options = resident_options(&["--ctx", "4096", "--gpu-mib", "12288"])?;
    options.limits.kernels = plan::Kernels::default();
    compare_tiles(options, [&[3, 13, 7, 64, 9], &[10]], |len| {
        (1..=len).collect()
    })
}

/// Compare tiles with the same rows in tiles that end at `cuts`. The second
/// list of row counts starts with a tile across the first top-512 exclusion.
fn compare_tiles(
    options: Options,
    [short, long]: [&[usize]; 2],
    cuts: fn(usize) -> Vec<usize>,
) -> Result<()> {
    let pack = Model::open(&options.limits.model, false)?;
    // Gate, up and down encodings that the FP32 routed kernels read.
    let plain = |t: &spud_format::Tensor| {
        let down = t.name.contains("ffn_down");
        t.role != Role::Expert
            || matches!(
                (down, t.encoding),
                (false, Encoding::IQ4_XS) | (true, Encoding::Q4_K)
            )
    };
    if !options.limits.kernels.rdna4 && !pack.inventory.tensors.iter().all(plain) {
        eprintln!("Skipped: the FP32 kernels only read IQ4_XS, IQ4_XS and Q4_K experts");
        return Ok(());
    }
    let gpu = Gpu::open()?;
    let (placement, threads) = plan::resident(&pack, &options.limits)?;
    let mut rt = Runtime::load(gpu, &pack, &placement, 4096, threads)?;
    let guard = || run::guard(&hip::readings()?, options.limits.host_headroom_mib << 20);
    guard()?;
    let mut cursor = Cursor::START;
    let ids = [
        760, 6511, 314, 9338, 369, 248044, 248044, 16, 248046, 28, 16, 13, 198,
    ];
    // Check a cancellation with the first PLE batch in flight.
    let mut polls = 0;
    let cancelled = rt.chunk(&pack, &mut cursor, &ids, false, None, || {
        polls += 1;
        ensure!(polls < 2, "cancelled");
        Ok(())
    });
    assert_eq!(cancelled.unwrap_err().to_string(), "cancelled");
    assert_eq!(cursor.pos, 0);
    rt.ple
        .as_mut()
        .context("missing Qwen4 PLE pipeline")?
        .drain()?;
    rt.gpu.sync()?;

    // Compare every byte of the live recurrent matrices, both convolution
    // rings, pending sums, appended KV and newly completed index groups.
    // Overflow experts take FP32 or Q8_K dots on the CPU. With streaming the
    // last pass stages them, as every pass does for mixed quants.
    let passes = [(false, true), (true, true), (false, false)];
    for &(quantized, host) in &passes[..if rt.stream.is_some() { 3 } else { 2 }] {
        if quantized && !cpu::simd() {
            continue;
        }
        rt.quantized = quantized;
        rt.gpu.policy.cpu_short_tiles = host;
        rt.cache.mutable().clear()?;
        cursor = Cursor::START;
        for (i, &len) in short.iter().chain(long).enumerate() {
            if i == short.len() {
                // Begin with an incomplete pooled block and one dense row, then
                // cross the first actual top-512 exclusion and compare every
                // selected position.
                let fill: Vec<_> = ids
                    .iter()
                    .copied()
                    .cycle()
                    .take(2050 - cursor.pos)
                    .collect();
                for tile in fill.chunks(rt.tile) {
                    rt.chunk(&pack, &mut cursor, tile, false, None, guard)?;
                }
            }
            let prompt: Vec<_> = ids.iter().copied().cycle().take(len).collect();
            let base = rt.cache.checkpoint(cursor)?;
            let start = base.cursor.pos;
            let replay = |rt: &mut Runtime, mut cursor: Cursor, ends: Vec<usize>| -> Result<_> {
                clear_appended(&rt.cache, start, start + len + 1)?;
                let mut logits = vec![];
                let mut selected = vec![vec![]; len];
                let mut from = 0;
                for to in ends {
                    rt.cache.selection = Some(Default::default());
                    let tile = &prompt[from..to];
                    logits = rt.chunk(&pack, &mut cursor, tile, to == len, None, guard)?;
                    // A tile selects for all of its rows in one layer after another.
                    let rows = rt.cache.selection.take().unwrap().into_inner();
                    assert_eq!(rows.len(), tile.len() * 10);
                    for (i, row) in rows.into_iter().enumerate() {
                        let t = from + i % tile.len();
                        check_selection(&row, start + t + 1)?;
                        selected[t].push(row);
                    }
                    from = to;
                }
                let state = rt.cache.checkpoint(cursor)?;
                let tail = appended(&rt.cache, start, cursor.pos)?;
                let next = rt.step(&pack, &mut cursor, 198, true, None)?;
                let [logits, next] =
                    [logits, next].map(|x| x.into_iter().map(f32::to_bits).collect::<Vec<_>>());
                Ok((cursor, state, tail, selected, logits, next))
            };
            // The reference goes on from the live state. Only the tile under
            // test starts from the checkpoint.
            let expected = replay(&mut rt, cursor, cuts(len))?;
            let restored = restore(&rt.cache, &base)?;
            let got = replay(&mut rt, restored, vec![len])?;
            for (t, (a, b)) in expected.3.iter().zip(&got.3).enumerate() {
                for (l, (a, b)) in a.iter().zip(b).enumerate() {
                    ensure!(a == b, "selection diverged at token {t}, layer {l}");
                }
            }
            assert_eq!(expected.1.cursor, got.1.cursor);
            ensure!(
                expected.1.mutable == got.1.mutable,
                "mutable state diverged for M={len}"
            );
            ensure!(expected.2 == got.2, "KV/index diverged for M={len}");
            ensure!(expected.4 == got.4, "prompt logits diverged for M={len}");
            ensure!(expected.5 == got.5, "first decode diverged for M={len}");
            cursor = got.0;
            guard()?;
        }
    }
    Ok(())
}

// A prompt row can run in a tile of its own: after full tiles, in a two-token
// prompt or in a follow-up that adds one row. Its result must not depend on
// which experts sit in VRAM. The two-row tile is the staged control.
#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL"]
fn single_prompt_row_ignores_expert_placement() -> Result<()> {
    let opts = resident_options(&[
        "--ctx",
        "4096",
        "--gpu-mib",
        "11264",
        "--prefill-chunk",
        "2048",
        "--rdna4",
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
    ])?;
    let pack = opts.limits.open_model(false)?;
    let gpu = Gpu::open()?;
    let (placement, threads) = plan::resident(&pack, &opts.limits)?;
    let mut rt = Runtime::load(gpu, &pack, &placement, 4096, threads)?;
    let guard = || run::guard(&hip::readings()?, opts.limits.host_headroom_mib << 20);
    let prompt: Vec<_> = [760, 6511, 314, 248044, 198, 13, 9338, 369, 16]
        .into_iter()
        .cycle()
        .take(rt.tile + 1)
        .collect();
    let replay = |rt: &mut Runtime, rows: usize| -> Result<_> {
        rt.cache.mutable().clear()?;
        clear_appended(&rt.cache, 0, rows + 1)?;
        rt.track_experts()?;
        rt.heat = Some(residency::Heat::new());
        let mut cursor = Cursor::START;
        for tile in prompt[..rows].chunks(rt.tile) {
            rt.chunk(&pack, &mut cursor, tile, false, None, guard)?;
        }
        let state = rt.cache.checkpoint(cursor)?.mutable;
        let tail = appended(&rt.cache, 0, rows)?;
        let counts = rt.route_counts.take().context("missing route counts")?;
        for layer in &counts {
            assert_eq!(layer.iter().sum::<u32>() as usize, rows * 8);
        }
        let heat = rt.heat.take().context("missing prompt heat")?.scores();
        let logits = rt.step(&pack, &mut cursor, 198, true, None)?;
        let logits: Vec<_> = logits.into_iter().map(f32::to_bits).collect();
        Ok((state, tail, counts, heat, logits))
    };
    let cases = [1, 2, rt.tile + 1];
    let expected = cases
        .iter()
        .map(|&rows| replay(&mut rt, rows))
        .collect::<Result<Vec<_>>>()?;
    // Rank the experts in RAM first, so every layer trades places.
    let ranks: Vec<u32> = (1..=256).collect();
    rt.gpu.sync()?;
    for layer in &mut rt.weights.layers {
        let (moved, _) = layer.place_reversible(&rt.gpu, &ranks, rt.pinned.batch.bytes())?;
        assert!(moved > 0);
    }
    let mut changed = Vec::new();
    for (rows, expected) in cases.into_iter().zip(expected) {
        if replay(&mut rt, rows)? != expected {
            changed.push(rows);
        }
    }
    ensure!(
        changed.is_empty(),
        "expert placement changed prompts of {changed:?} rows"
    );
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_radix_order() -> Result<()> {
    let mut g = Gpu::open()?;
    let state = g.alloc(4096)?;
    g.quant = Some(state);
    for count in [513usize, 514, 2048, 4096, 8193, 65535, 65536, 262144] {
        let mut scores: Vec<f32> = (0..count)
            .map(|i| match i % 7 {
                0 => -0.,
                1 => 0.,
                2 => -1.,
                _ => ((i * 113 % 41) as f32 - 20.) / 13.,
            })
            .collect();
        let src = g.alloc(count * 4)?;
        let dst = g.alloc(2052 * 4)?;
        for case in ["mixed", "ties", "zeros"] {
            match case {
                "ties" => {
                    scores.fill(0.);
                    scores[count - 1] = 3.;
                }
                // The cutoff falls between the two zeros or inside one.
                "zeros" => {
                    for (i, v) in scores.iter_mut().enumerate() {
                        *v = if i % 2 == 0 { -0. } else { 0. };
                    }
                }
                _ => {}
            }
            src.upload(&scores)?;
            dst.upload(&[7u32; 2052])?;
            let tokens = 4 * count + if count == 262144 { 0 } else { 3 };
            select_whole(&g, src, count, dst, tokens, 1)?;
            let mut got = vec![0u32; 2052];
            dst.read(&mut got)?;
            let oracle = selected(&scores, tokens);
            assert_eq!(got[2051], 0);
            assert_eq!(&got[..oracle.len()], &oracle);
            if count <= 65536 {
                for tail in 0..=3 {
                    dst.upload(&[7u32; 2052])?;
                    // The state of an equal selection would give its result.
                    state.upload(&[!0u32; 1024])?;
                    select_decode(&g, src, dst, count * 4 + tail)?;
                    dst.read(&mut got)?;
                    assert_eq!(got[2051], 0);
                    assert_eq!(&got[..2048 + tail], &oracle[..2048 + tail]);
                }
            }
        }
        src.upload(&[f32::NAN])?;
        dst.clear()?;
        select_whole(&g, src, count, dst, count * 4, 1)?;
        let mut invalid = [0u32];
        dst.floats(2051, 1).read(&mut invalid)?;
        assert_eq!(invalid, [1]);
        if count <= 65536 {
            dst.clear()?;
            state.upload(&[!0u32; 1024])?;
            select_decode(&g, src, dst, count * 4)?;
            dst.floats(2051, 1).read(&mut invalid)?;
            assert_eq!(invalid, [1]);
        }
    }
    Ok(())
}

// A verify window selects for each row in one set of launches. Row r sees
// one more token than row r - 1, so a group can complete inside the window.
// Each row must match select_pages and the CPU oracle exactly.
#[test]
#[ignore = "requires native gfx1201"]
fn device_radix_rows() -> Result<()> {
    let mut g = Gpu::open()?;
    let state = g.alloc(RADIX_ROWS * 4096)?;
    g.quant = Some(state);
    for (stride, first) in [
        (4096usize, 4 * 4096 - 6),
        (8193, 4 * 8190 + 2),
        (65536, 4 * 65536 - 8),
    ] {
        for rows in [2usize, 3, RADIX_ROWS] {
            let src = g.alloc(rows * stride * 4)?;
            let dst = g.alloc(rows * 2052 * 4)?;
            let expected = g.alloc(rows * 2052 * 4)?;
            for case in 0..3 {
                let scores: Vec<f32> = (0..rows * stride)
                    .map(|i| match (case, i % stride) {
                        // All equal but one late winner per row: ties use lower IDs.
                        (1, j) => {
                            if j == stride - 1 - i / stride {
                                3.
                            } else {
                                0.
                            }
                        }
                        // A NaN in the middle row only.
                        (2, j) if i / stride == rows / 2 && j == 7 => f32::NAN,
                        (_, j) => ((j * 113 + i / stride * 29) % 41) as f32 / 13. - 1.5,
                    })
                    .collect();
                src.upload(&scores)?;
                // Each row must clear a stale flag or raise its own.
                let stale = vec![u32::from(case != 2); rows * 2052];
                dst.upload(&stale)?;
                expected.upload(&stale)?;
                state.upload(&[!0u32; RADIX_ROWS * 1024])?;
                select_rows(&g, src, stride, dst, first, rows)?;
                select_whole(&g, src, stride, expected, first, rows)?;
                let mut got = vec![0u32; rows * 2052];
                dst.read(&mut got)?;
                let mut want = vec![0u32; rows * 2052];
                expected.read(&mut want)?;
                for r in 0..rows {
                    let tokens = first + r;
                    let row = &got[r * 2052..][..2052];
                    let oracle = &want[r * 2052..][..2052];
                    let bad = u32::from(case == 2 && r == rows / 2);
                    assert_eq!(
                        [row[2051], oracle[2051]],
                        [bad; 2],
                        "stride {stride} row {r} case {case}"
                    );
                    if bad != 0 {
                        continue;
                    }
                    let cpu = selected(&scores[r * stride..][..tokens / 4], tokens);
                    assert_eq!(
                        &row[..cpu.len()],
                        &cpu[..],
                        "stride {stride} row {r} case {case}"
                    );
                    assert_eq!(&oracle[..cpu.len()], &cpu[..]);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn measure_decode_selection() -> Result<()> {
    let mut g = Gpu::open()?;
    g.quant = Some(g.alloc(4096)?);
    let src = g.alloc(65536 * 4)?;
    let dst = g.alloc(2052 * 4)?;
    let mut seed = 777u32;
    let scores = (0..65536)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f32) / 1e9
        })
        .collect::<Vec<_>>();
    src.upload(&scores)?;
    for count in [2048, 4096, 8192, 32768, 65536] {
        let mut times = [vec![], vec![]];
        for i in 0..12 {
            let m = (i + i / 2) % 2;
            dst.clear()?;
            g.sync()?;
            let start = std::time::Instant::now();
            for _ in 0..128 {
                if m == 0 {
                    select_whole(&g, src, count, dst, 4 * count, 1)?;
                } else {
                    select_decode(&g, src, dst, count * 4)?;
                }
            }
            g.sync()?;
            times[m].push(start.elapsed().as_secs_f64() * 1e6 / 128.);
            let mut got = [0u32; 2052];
            dst.read(&mut got)?;
            assert_eq!(got[2051], 0);
            assert_eq!(&got[..2048], &selected(&scores[..count], count * 4));
        }
        eprintln!("groups={count} single/distributed us={times:?}");
    }
    Ok(())
}

fn le_bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

#[derive(Default, PartialEq)]
struct DecodeTrace {
    layers: Vec<Vec<u8>>,
    routes: Vec<u8>,
    predictions: Vec<u32>,
}

#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL"]
fn rdna4_restore_across_sparse_boundary() -> Result<()> {
    let raw_dir = std::env::var_os("SPUD_P0_RAW_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &raw_dir {
        ensure!(
            !dir.as_os_str().is_empty() && !dir.try_exists()?,
            "SPUD_P0_RAW_DIR must name a new directory"
        );
    }
    let format = std::env::var("SPUD_TEST_KV_V").unwrap_or("q8".into());
    let mut opts = resident_options(&[
        "--ctx",
        // Keep at least one whole KV replica after the protected prefix.
        if format == "nvfp4" { "5013" } else { "4101" },
        "--kv-k",
        if format == "nvfp4" { "nvfp4" } else { "q8" },
        "--kv-v",
        &format,
        "--gpu-mib",
        "11264",
        "--prefill-chunk",
        "2048",
        "--rdna4",
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
        // The frozen P0 state starts from a prefix of the Q8 kernels.
        "--q8-prompt",
    ])?;
    opts.limits.balance_experts = std::env::var_os("SPUD_TEST_BALANCE").is_some();
    opts.limits.ple = std::env::var_os("SPUD_TEST_PLE").map(std::path::PathBuf::from);
    let pack = opts.limits.open_model(false)?;
    // Larger experts need a larger replica. The P0 baseline of the smallest
    // triple records the capacity above.
    let triple = (0..40)
        .map(|i| {
            let layer = format!("blk.{i}.");
            let experts = pack.inventory.tensors.iter();
            experts
                .filter(|t| t.role == Role::Expert && t.name.starts_with(&layer))
                .map(|t| t.stored_bytes / 256)
                .sum::<u64>()
        })
        .max()
        .unwrap();
    let row = opts.limits.kernels.kv_v.row_bytes() as u64;
    let protected = 2049 + 4;
    if (opts.limits.ctx - protected) * row < triple {
        // The shared packs below need scratch that ends on 16 bytes, as it
        // does for a multiple of eight positions.
        opts.limits.ctx = (protected + triple.div_ceil(row)).next_multiple_of(8);
    }
    let gpu = Gpu::open()?;
    let (placement, threads) = plan::resident(&pack, &opts.limits)?;
    let mut rt = Runtime::load(gpu, &pack, &placement, opts.limits.ctx as usize, threads)?;
    let guard = || run::guard(&hip::readings()?, opts.limits.host_headroom_mib << 20);
    let mut cursor = Cursor::START;
    let prompt: Vec<_> = [760, 6511, 314, 248044, 198, 13, 9338, 369, 16]
        .into_iter()
        .cycle()
        .take(2049 + 155)
        .collect();
    let (prefix, suffix) = prompt.split_at(2049);
    assert_eq!(rt.tile, 2048);
    let mut routing = rt.routing.take();
    rt.gpu.policy.fused_decode = false;
    // Compare asynchronous lookahead against demand reads, including EOT
    // on both sides of the tile boundary and a partial pooled group.
    let empty = rt.cache.checkpoint(cursor)?;
    let (a, b) = prefix.split_at(1537);
    rt.chunk(&pack, &mut cursor, a, false, None, guard)?;
    let reference = rt.chunk(&pack, &mut cursor, b, true, None, guard)?;
    let demand = rt.cache.checkpoint(cursor)?;
    cursor = restore(&rt.cache, &empty)?;
    clear_appended(&rt.cache, cursor.pos, demand.cursor.pos)?;
    rt.chunk_with_next(&pack, &mut cursor, (a, b), false, None, guard)?;
    let actual = rt.chunk(&pack, &mut cursor, b, true, None, guard)?;
    assert!(
        reference
            .iter()
            .zip(actual)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    assert_eq!(cursor, demand.cursor);
    assert!(rt.cache.checkpoint(cursor)?.mutable == demand.mutable);
    drop(demand);
    drop(empty);
    let base = rt.cache.checkpoint(cursor)?;
    let (expected_groups, attention_pairs) = rt.expected_q8_prompt_counts();
    let mut costs = Vec::new();
    let mut replay = |wide, packed, share, units| -> Result<_> {
        rt.gpu.policy.prompt16 = units;
        rt.gpu.policy.wide_experts = wide;
        rt.gpu.policy.packed_kv = packed;
        rt.gpu.policy.shared_q8_prompt = share;
        rt.gpu.diagnostics.shared_groups.set([0, 0]);
        let mut cursor = restore(&rt.cache, &base)?;
        // Include the independent next-token check following this suffix.
        clear_appended(&rt.cache, cursor.pos, cursor.pos + suffix.len() + 1)?;
        rt.cache.selection = Some(Default::default());
        if wide && packed && !units {
            let mut profile = crate::resident::profile::Profile::new(false, None);
            profile.begin(false, suffix.len());
            rt.gpu.diagnostics.profile = Some(profile.into());
        }
        let logits = rt.chunk(&pack, &mut cursor, suffix, true, None, guard)?;
        let groups = rt.gpu.diagnostics.shared_groups.get();
        if let Some(profile) = rt.gpu.diagnostics.profile.take() {
            let mut data = serde_json::to_value(profile.into_inner())?;
            costs.push(data["prefill"]["q8_prompt"].take());
        }
        if share {
            assert_eq!(
                groups, expected_groups,
                "eligible shared projections skipped"
            );
            eprintln!(
                "Shared Q8 prompt groups: attention={} experts={}",
                groups[0], groups[1]
            );
        } else {
            assert_eq!(groups, [0, 0]);
        }
        let selection = rt.cache.selection.take().unwrap().into_inner();
        assert_eq!(selection.len(), suffix.len() * 10);
        for (i, row) in selection.iter().enumerate() {
            check_selection(row, base.cursor.pos + i % suffix.len() + 1)?;
        }
        let state = rt.cache.checkpoint(cursor)?;
        let next = rt.step(&pack, &mut cursor, 198, true, None)?;
        let tail = appended(&rt.cache, base.cursor.pos, state.cursor.pos)?;
        Ok((
            state.cursor,
            state.mutable,
            selection,
            tail,
            logits
                .into_iter()
                .chain(next)
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
        ))
    };
    // The FP16 kernels add in another order, so they only match themselves.
    let original = replay(false, false, false, false)?;
    for (wide, packed) in [(false, false), (true, false), (false, true), (true, true)] {
        ensure!(
            original == replay(wide, packed, false, false)?,
            "RDNA4 replay mismatch, wide={wide}, packed={packed}"
        );
    }
    ensure!(
        original == replay(true, true, true, false)?,
        "shared projection packing changed prompt or first decode"
    );
    ensure!(
        replay(true, true, false, true)? == replay(true, true, false, true)?,
        "FP16 prompt kernels changed their own replay"
    );
    assert_eq!(costs.len(), 2);
    assert_eq!(costs[0]["consumers"], costs[1]["consumers"]);
    assert_eq!(costs[0]["max_scratch_bytes"], costs[1]["max_scratch_bytes"]);
    let [attention, experts] = expected_groups;
    // Other compatible dense projections may contribute equally to both runs.
    let saved_packs = attention * 2 - attention_pairs + experts;
    assert!(
        costs[0]["consumers"].as_u64().unwrap()
            >= (attention * 3 - attention_pairs + experts * 2) as u64
    );
    assert_eq!(
        costs[0]["packs"].as_u64().unwrap(),
        costs[1]["packs"].as_u64().unwrap() + saved_packs as u64
    );
    eprintln!(
        "P2_PACKS {}",
        serde_json::json!({
            "rows": suffix.len(), "attention_groups": attention, "expert_groups": experts,
            "attention_pairs": attention_pairs, "saved_q8_packs": saved_packs,
            "separate": costs[0], "shared": costs[1],
        })
    );
    rt.gpu.policy.shared_q8_prompt = false;
    assert!(rt.stream.as_ref().unwrap().pairs > 0);
    // Begin partway through a pooled block and cross the dense/sparse
    // boundary one token at a time. Include an EOT history reset.
    let ids = [198, 248044, 760, 6511];
    let mut decode =
        |rt: &mut Runtime, fused, device, mut trace: Option<&mut DecodeTrace>| -> Result<_> {
            if rt.routing.is_some() != device {
                std::mem::swap(&mut rt.routing, &mut routing);
            }
            rt.gpu.policy.fused_decode = fused;
            rt.gpu.policy.packed_kv = false;
            let mut cursor = restore(&rt.cache, &base)?;
            clear_appended(&rt.cache, cursor.pos, cursor.pos + ids.len())?;
            rt.cache.selection = Some(Default::default());
            rt.cache.details = Some(Default::default());
            // The tracked router status contains logical IDs before slot remapping.
            rt.heat = trace.is_some().then(residency::Heat::new);
            let mut logits = Vec::new();
            for (t, id) in ids.into_iter().enumerate() {
                let row = if let Some(trace) = trace.as_deref_mut().filter(|_| t == 0) {
                    rt.step(
                        &pack,
                        &mut cursor,
                        id,
                        true,
                        Some(&mut |i, streams| {
                            assert_eq!(i, trace.layers.len());
                            let mut residual = vec![0u8; 8192 * 4];
                            streams.read(&mut residual)?;
                            trace.layers.push(residual);
                            Ok(())
                        }),
                    )?
                } else {
                    rt.step(&pack, &mut cursor, id, true, None)?
                };
                if let Some(trace) = trace.as_deref_mut() {
                    let host = &mut rt.routing.as_mut().unwrap().0;
                    for status in &host.bytes().as_chunks::<12>().0[..40] {
                        trace.routes.extend_from_slice(&status[4..]);
                    }
                    trace.predictions.push(crate::best(&row));
                }
                logits.extend(row.into_iter().map(f32::to_bits));
            }
            rt.heat = None;
            let scores: Vec<_> = rt
                .cache
                .details
                .take()
                .unwrap()
                .into_inner()
                .scores
                .into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect();
            let selected = rt.cache.selection.take().unwrap().into_inner();
            for (i, row) in selected.iter().enumerate() {
                check_selection(row, base.cursor.pos + i / 10 + 1)?;
            }
            let state = rt.cache.checkpoint(cursor)?;
            let tail = appended(&rt.cache, base.cursor.pos, cursor.pos)?;
            Ok((cursor, state.mutable, tail, selected, scores, logits))
        };
    let control = decode(&mut rt, false, false, None)?;
    ensure!(
        control == decode(&mut rt, true, false, None)?,
        "single-token RDNA4 decode mismatch"
    );
    drop(control);
    let expected = decode(&mut rt, true, true, None)?;
    let active = appended(&rt.cache, 0, expected.0.pos)?;
    let mut baseline = DecodeTrace::default();
    ensure!(
        expected == decode(&mut rt, true, true, Some(&mut baseline))?,
        "device routing replay mismatch"
    );
    assert_eq!(rt.mapped_histogram.iter().sum::<usize>(), 2 * 4 * 40);
    // Exercise a real remap and a loan ending inside an index group.
    // All saved KV and selection results must survive a replay after
    // promotion. The next step must recall the loan before touching KV.
    let mut cursor = expected.0;
    let next = rt.step(&pack, &mut cursor, 16, true, None)?;
    let scores: Vec<Vec<u32>> = (0..40)
        .map(|i| (0..256).map(|id| 1 + (id * 37 + i * 19) % 256).collect())
        .collect();
    let work = rt.scratch.size();
    let packed = rt.gpu.quant.unwrap().size();
    let budget = rt.cache.ctx - base.cursor.pos + 1;
    let refused = rt.promote_elastic(&scores, base.cursor, budget);
    assert_eq!(
        refused.err().unwrap().to_string(),
        "expert reservation exceeds context"
    );
    guard()?;
    let (moved, mut copies) = rt.promote_elastic(&scores, base.cursor, 4)?;
    if let Some(split) = rt.balance {
        // No cold fills pay back with only three predictions remaining.
        assert_eq!(copies.uploads(), 0);
        assert!(rt.loan.is_none());
        assert!(split.dedicated_slots > 0);
        // Keep the four-row boundary but supply a long horizon to force
        // all slot sources through exact replay and recall.
        copies = rt.lend_cached(
            &scores,
            base.cursor.pos + 4,
            &residency::CacheSlots::new(),
            512,
        )?;
        assert_eq!(copies.dedicated, split.dedicated_slots);
    }
    assert!(moved > 0 && copies.scratch > 0 && copies.kv > 0 && copies.index == 0);
    assert!(rt.loan.is_some() && rt.scratch.size() < work);
    let mut promoted = DecodeTrace::default();
    ensure!(
        expected == decode(&mut rt, true, true, Some(&mut promoted))?,
        "temporary expert replay mismatch"
    );
    ensure!(
        baseline == promoted,
        "expert promotion changed the decode trace"
    );
    let old = rt.loan.as_mut().unwrap().release_slots(false);
    rt.recall()?;
    let same = rt.lend_cached(&scores, base.cursor.pos + 4, &old, 4)?;
    assert_eq!(same.reused, copies.kv + copies.scratch + copies.dedicated);
    assert!(expected == decode(&mut rt, true, true, None)?);
    let tails = rt.loan.as_mut().unwrap().release_slots(true);
    rt.recall()?;
    assert_eq!(tails.len(), copies.kv + copies.dedicated);
    let again = rt.lend_cached(&scores, base.cursor.pos + 4, &tails, 4)?;
    assert_eq!(again.reused, copies.kv + copies.dedicated);
    assert!(expected == decode(&mut rt, true, true, None)?);
    ensure!(
        active == appended(&rt.cache, 0, expected.0.pos)?,
        "loan changed the committed KV/index prefix"
    );
    let mut cursor = expected.0;
    assert!(rt.loan.is_some());
    let recalled = rt.step(&pack, &mut cursor, 16, true, None)?;
    assert!(
        rt.loan.is_none() && rt.scratch.size() == work && rt.gpu.quant.unwrap().size() == packed
    );
    assert!(
        next.iter()
            .zip(recalled)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // A full output budget protects every KV/index byte. Re-entering
    // multi-row processing must return even the scratch-only loan.
    let mut cursor = restore(&rt.cache, &base)?;
    let copies = rt.lend(&scores, rt.cache.ctx)?;
    assert!(copies.scratch > 0 && copies.kv == 0 && copies.index == 0);
    rt.chunk(&pack, &mut cursor, &[198, 248044], true, None, guard)?;
    assert!(rt.loan.is_none() && rt.scratch.size() == work);
    guard()?;

    // Compact baseline from the successful replay, with no model paths or
    // activation payloads. IDs and FP32 bits use little-endian u32 words.
    let (end, mutable, _, selected, router, logits) = expected;
    let (recurrence, rest) = mutable.split_at(rt.cache.recurrence.size());
    let (conv, pending) = rest.split_at(rt.cache.conv.size());
    assert_eq!(end.pos, prefix.len() + ids.len());
    assert_eq!(baseline.layers.len(), 40);
    assert_eq!(baseline.predictions.len(), ids.len());
    assert_eq!(baseline.routes.len(), ids.len() * 40 * 8);
    assert_eq!(selected.len(), ids.len() * 10);
    assert_eq!(router.len(), ids.len() * 40 * 256);
    assert_eq!(logits.len(), ids.len() * VOCAB as usize);
    let selection = selected
        .iter()
        .flat_map(|row| std::iter::once(row.len() as u32).chain(row.iter().copied()));
    // Create the opt-in leaf exclusively after successful replay. Write the
    // manifest last so incomplete snapshots never look like a complete run.
    if let Some(dir) = &raw_dir {
        if let Some(parent) = dir.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::create_dir(dir)?;
    }
    let save = |name: &str, bytes: &[u8]| -> Result<()> {
        if let Some(dir) = &raw_dir {
            use std::io::Write;
            std::fs::File::create_new(dir.join(name))?.write_all(bytes)?;
        }
        Ok(())
    };
    let digest = |name: &str, bytes: &[u8]| -> Result<String> {
        save(&format!("{name}.bin"), bytes)?;
        Ok(hex::encode(Sha256::digest(bytes)))
    };
    let layers = baseline
        .layers
        .iter()
        .enumerate()
        .map(|(i, row)| digest(&format!("layer_{i:02}"), row))
        .collect::<Result<Vec<_>>>()?;
    let report = serde_json::json!({
        "schema": 1, "fixture": "rdna4_restore_across_sparse_boundary",
        "model": pack.inventory.model, "graph_sha256": pack.inventory.graph_sha256,
        "source_sha256": pack.inventory.sources.iter().map(|s| &s.sha256).collect::<Vec<_>>(),
        "ple_sha256": pack.inventory.ple_sha256,
        "config": {
            "ctx": rt.cache.ctx, "kv_k": opts.limits.kv_k, "kv_v": format,
            "prefill_chunk": rt.tile, "gpu_experts": placement.gpu_experts,
            "threads": threads, "balance_experts": opts.limits.balance_experts,
            "device_routing": true, "fused_decode": true, "packed_kv": false
        },
        "prefix_tokens": prefix.len(), "decode_tokens": ids.len(),
        "prefix_ids_sha256": digest("prefix_ids", &le_bytes(prefix.iter().copied()))?,
        "input_ids_sha256": digest("input_ids", &le_bytes(prefix.iter().copied().chain(ids)))?,
        "predicted_ids_sha256": digest("predicted_ids", &le_bytes(baseline.predictions))?,
        "first_decode_layer_residuals_sha256": layers,
        "state_sha256": {
            "history": digest("history", &le_bytes(end.history))?,
            "recurrence": digest("recurrence", recurrence)?,
            "convolution": digest("convolution", conv)?,
            "pending": digest("pending", pending)?,
            "active_kv": digest("active_kv", &active.0)?,
            "completed_index": digest("completed_index", &active.1)?,
            "selection": digest("selection", &le_bytes(selection))?,
            "router_scores": digest("router_scores", &le_bytes(router))?,
            "route_ids": digest("route_ids", &baseline.routes)?,
            "logits": digest("logits", &le_bytes(logits))?
        }
    })
    .to_string();
    save("manifest.json", report.as_bytes())?;
    eprintln!("P0_STATE {report}");
    Ok(())
}
