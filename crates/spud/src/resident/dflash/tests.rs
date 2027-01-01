use super::*;
use crate::{Cli, chat};
use clap::Parser;
use std::path::Path;

#[test]
fn evaluation_arguments_are_exclusive() {
    let flags = [
        "spud",
        "serve",
        "--model",
        "pack",
        "--rdna4",
        "--device-routing",
        "--stream-experts",
        "--packed-kv",
        "--fused-decode",
        "--elastic-experts",
        "--gpu-experts",
        "3500",
        "--dflash2",
        "draft",
    ];
    assert!(Cli::try_parse_from(flags).is_ok());
    assert!(Cli::try_parse_from(flags.into_iter().chain(["--adaptive-window"])).is_ok());
    assert!(Cli::try_parse_from(flags.into_iter().chain(["--dflash-shortlist"])).is_ok());
    assert!(Cli::try_parse_from(flags.into_iter().chain(["--dflash-q8"])).is_ok());
    assert!(Cli::try_parse_from(["spud", "serve", "--model", "pack", "--dflash-q8"]).is_err());
    assert!(
        Cli::try_parse_from([
            "spud",
            "plan",
            "--model",
            "pack",
            "--dflash2",
            "draft",
            "--dflash-q8"
        ])
        .is_ok()
    );
    assert!(
        Cli::try_parse_from(["spud", "serve", "--model", "pack", "--dflash-shortlist"]).is_err()
    );
    assert!(
        Cli::try_parse_from(["spud", "serve", "--model", "pack", "--adaptive-window"]).is_err()
    );
    for option in [
        "--mtp-1",
        "--mtp-2",
        "--mtp-adaptive-vocab",
        "--mtp-shortlist",
    ] {
        assert!(Cli::try_parse_from(flags.into_iter().chain([option])).is_err());
    }
    let budget = flags[..flags.len() - 1]
        .iter()
        .copied()
        .filter(|&x| x != "--elastic-experts")
        .map(|x| if x == "serve" { "plan" } else { x })
        .collect::<Vec<_>>();
    assert!(Cli::try_parse_from(&budget).is_ok());
    assert!(Cli::try_parse_from(budget.into_iter().chain(["--mtp-2"])).is_err());
}

#[test]
fn segmented_verification_stops_at_every_mismatch_and_boundary() {
    for stop in 0..=7 {
        for end in [None, Some(chat::IM_END), Some(chat::END)] {
            let mut guesses = [1, 2, 3, 4, 5, 6, 7];
            if stop < 7
                && let Some(id) = end
            {
                guesses[stop] = id;
            }
            for budget in 1..=8 {
                let (ids, len, made) = inputs(0, &guesses, budget);
                assert!(!ids[..len].iter().any(|&id| terminal(id)));
                assert!(len <= budget && made < budget);
                let mut output = Vec::new();
                for chunk in ids[..len].chunks(WIDTH) {
                    let mut block = vec![];
                    for &id in chunk {
                        if id as usize == stop {
                            block.push(end.unwrap_or(99));
                            break;
                        }
                        block.push(id + 1);
                    }
                    output.extend_from_slice(&block);
                    if !can_continue(chunk, &block, ids[..len].get(output.len()).copied()) {
                        break;
                    }
                }
                let expected = (1..=stop as u32)
                    .chain([end.unwrap_or(99)])
                    .take(budget)
                    .collect::<Vec<_>>();
                assert_eq!(output, expected);
            }
        }
    }
}

#[test]
#[ignore = "requires gfx1201, SPUD_TEST_MODEL and the pinned SPUD_DFLASH_DIR"]
fn dflash_target_parity() -> Result<()> {
    target_parity(262144, 2048, std::env::var_os("SPUD_DFLASH_WRAP").is_some())
}

#[test]
#[ignore = "requires gfx1201, SPUD_TEST_MODEL and the pinned SPUD_DFLASH_DIR"]
fn dflash_short_context_long_tile() -> Result<()> {
    target_parity(65536, 4096, true)
}

fn target_parity(ctx: usize, tile_size: usize, wrap: bool) -> Result<()> {
    let mut opts = crate::resident::tests::resident_options(&[
        "--ctx",
        &ctx.to_string(),
        "--threads",
        "8",
        "--gpu-mib",
        "13056",
        "--gpu-experts",
        "3500",
        "--prefill-chunk",
        &tile_size.to_string(),
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--rdna4",
        "--packed-kv",
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
    ])?;
    let dir = std::env::var("SPUD_DFLASH_DIR")?;
    let source = Source::inspect(Path::new(&dir))?;
    opts.depth.dflash = Some(source.weight_bytes());
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
    plan::check_extra(&opts.limits, &p, 0, 256 << 20)?;
    let mut rt = Runtime::load(gpu, &pack, &p, ctx, threads)?;
    let mut draft = Flash::load(&mut rt, &pack, &p, &source, false)?;
    let guard = || run::guard(&hip::readings()?, opts.limits.host_headroom_mib << 20);
    guard()?;
    let mut request = serde_json::from_value(serde_json::json!({
        "messages":[{"role":"user","content":"Count from 1 to 100 in ascending order, separated by commas. Output only numbers and punctuation."}],
        "reasoning_effort":"off"
    }))?;
    let mut prompt = chat::Encoder::new(&pack.inventory.tokenizer)?
        .encode(&mut request)?
        .ids;
    let mut cursor = Cursor::START;
    if wrap {
        prompt.splice(..0, std::iter::repeat_n(760, 2048));
    }
    let dump = std::env::var_os("SPUD_DFLASH_DUMP");
    let mut taps = Vec::new();
    for tile in prompt.chunks(rt.tile) {
        let pos = cursor.pos;
        rt.chunk(&pack, &mut cursor, tile, false, None, guard)?;
        draft.prefill(&rt, pos, tile.len(), guard)?;
        if dump.is_some() {
            let start = (cursor.pos - tile.len().min(HISTORY)) * TAP_WIDTH * 4;
            taps.resize(cursor.pos * TAP_WIDTH * 4, 0u8);
            draft.taps.read(&mut taps[start..])?;
        }
    }
    if let Some(dir) = dump {
        let offset = cursor.pos.saturating_sub(HISTORY) * TAP_WIDTH * 4;
        std::fs::write(Path::new(&dir).join("taps.f32"), &taps[offset..])?;
    }
    // The known first output is used as an anchor. Replay both paths
    // from the same prompt state independently of the drafter.
    let anchor = crate::tokenizer::encode(&pack.inventory.tokenizer, "1")?[0];
    let state = rt.cache.checkpoint(cursor)?;
    let saved = draft.checkpoint()?;
    if std::env::var_os("SPUD_DFLASH_DUMP").is_none() {
        bench_options(&mut draft.graph, &rt, cursor.pos, anchor)?;
    }
    let predictions =
        draft
            .graph
            .propose(&rt.gpu, &rt.weights.global, cursor.pos, anchor, false, 8)?;
    eprintln!("DFlash2 anchor {anchor} draft {predictions:?}");
    let compact = draft
        .graph
        .propose(&rt.gpu, &rt.weights.global, cursor.pos, anchor, true, 8)?;
    assert_eq!(compact, predictions, "shortlist changed the numeric probe");
    let mut next = anchor;
    let mut plain = Vec::new();
    for _ in 0..64 {
        next = rt.greedy_step(&pack, &mut cursor, next)?;
        plain.push(next);
        if terminal(next) {
            break;
        }
    }
    let target = rt.cache.checkpoint(cursor)?;
    // Force every possible accepted prefix, including rejection across a
    // four-token index boundary. A cancelled window must leave no live writes.
    ensure!(plain.len() >= WIDTH);
    let inputs: Vec<_> = std::iter::once(anchor)
        .chain(plain.iter().copied())
        .take(WIDTH)
        .collect();
    for cancel in [4, 42] {
        cursor = rt.cache.restore(&state)?;
        let mut polls = 0;
        let error = rt
            .verify_window(&pack, &mut cursor, &inputs, &mut draft.versions, || {
                polls += 1;
                ensure!(polls != cancel, "cancel window");
                Ok(())
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "cancel window");
        ensure!(rt.gpu.window.is_none() && cursor == state.cursor);
        ensure!(rt.cache.checkpoint(cursor)?.mutable == state.mutable);
    }
    for keep in 1..=WIDTH {
        guard()?;
        cursor = rt.cache.restore(&state)?;
        for &id in &inputs[..keep] {
            rt.greedy_step(&pack, &mut cursor, id)?;
        }
        let expected = rt.cache.checkpoint(cursor)?;
        let mut trial = inputs.clone();
        if keep < WIDTH {
            trial[keep] = if inputs[keep] == 0 { 1 } else { 0 };
        }
        cursor = rt.cache.restore(&state)?;
        let block = rt.verify_window(&pack, &mut cursor, &trial, &mut draft.versions, guard)?;
        ensure!(
            block == plain[..keep] && cursor == expected.cursor,
            "wrong commit {keep}"
        );
        ensure!(
            rt.cache.checkpoint(cursor)?.mutable == expected.mutable,
            "wrong state {keep}"
        );
    }
    for (adaptive, shortlist) in [(false, false), (true, false), (true, true)] {
        draft.shortlist = shortlist;
        draft.window = adaptive.then(|| Window::new(WIDTH));
        cursor = rt.cache.restore(&state)?;
        draft.restore(Some(&saved))?;
        draft.begin_turn(cursor.pos);
        if shortlist {
            for _ in 0..3 {
                draft.observe(PREFIX as u32);
            }
            assert!(!draft.use_shortlist());
            for _ in 0..16 {
                draft.observe(anchor);
            }
            assert!(draft.use_shortlist());
            draft.observe(PREFIX as u32);
            draft.begin_turn(cursor.pos);
            assert_eq!(draft.misses, 0);
        }
        let mut seq = vec![];
        while seq.len() < plain.len() {
            let token = seq.last().copied().unwrap_or(anchor);
            let block = draft.round(
                &mut rt,
                &pack,
                &mut cursor,
                token,
                plain.len() - seq.len(),
                None,
                guard,
            )?;
            for &id in &block {
                draft.observe(id);
            }
            seq.extend_from_slice(&block);
            assert!(plain.starts_with(&seq));
        }
        ensure!(
            target.mutable == rt.cache.checkpoint(cursor)?.mutable,
            "target mutable state mismatch"
        );
        assert_eq!(target.cursor, cursor);
        assert_eq!(draft.stats.adaptive_window, adaptive);
        assert_eq!(draft.stats.shortlist_rounds > 0, shortlist);
        assert_eq!(
            draft.stats.planned_rows.iter().sum::<usize>(),
            draft.stats.rounds
        );
        assert_eq!(
            draft.stats.passes_by_width.iter().sum::<usize>(),
            draft.stats.verify_passes
        );
        if WIDTH == 8 && !adaptive {
            assert_eq!(draft.stats.verify_passes, draft.stats.rounds);
        }
        eprintln!("DFlash2 stats {}", serde_json::to_string(&draft.stats)?);
    }
    guard()
}

// Reuse the same model, context ring and anchor for all variants. Each
// proposal ends with its usual blocking read of the selected token IDs.
fn bench_options(graph: &mut graph::Graph, rt: &Runtime, pos: usize, anchor: u32) -> Result<()> {
    use graph::Options;
    let base = Options::default();
    let all = Options::ALL;
    let variants = [
        ("base", base),
        ("tile", Options { tile: true, ..base }),
        (
            "fuse",
            Options {
                tile: true,
                fuse: true,
                ..base
            },
        ),
        (
            "split",
            Options {
                split: true,
                ..base
            },
        ),
        ("combined", all),
    ];
    let saved = graph.options;
    let call = |graph: &graph::Graph, compact, n| {
        graph.propose(&rt.gpu, &rt.weights.global, pos, anchor, compact, n)
    };
    for compact in [false, true] {
        graph.options = base;
        let ids = call(graph, compact, 8)?;
        let bytes = graph.hidden_bytes()?;
        for n in 2..=8 {
            for (label, opt) in variants {
                graph.options = opt;
                let actual = call(graph, compact, n)?;
                assert_eq!(
                    actual[..n - 1],
                    ids[..n - 1],
                    "{label} n={n} compact={compact}"
                );
                let hidden = graph.hidden_bytes()?;
                let mismatch = hidden
                    .iter()
                    .zip(&bytes)
                    .take(n * 2048 * 4)
                    .position(|(a, b)| a != b);
                assert_eq!(mismatch, None, "hidden {label} n={n} compact={compact}");
            }
        }
    }
    graph.options = saved;
    if std::env::var_os("SPUD_DFLASH_BENCH").is_none() {
        return Ok(());
    }
    for n in [8, 3, 5] {
        let mut times = variants.map(|_| [0.0; 9]);
        for pass in 0..10 {
            for i in 0..variants.len() {
                let j = (i + pass) % variants.len();
                graph.options = variants[j].1;
                let start = Instant::now();
                for _ in 0..5 {
                    call(graph, true, n)?;
                }
                if pass > 0 {
                    times[j][pass - 1] = start.elapsed().as_secs_f64() * 200.0;
                }
            }
        }
        for ((label, _), mut t) in variants.into_iter().zip(times) {
            t.sort_by(f64::total_cmp);
            eprintln!("proposal n={n} variant={label} median_ms={:.4}", t[4]);
        }
    }
    graph.options = saved;
    Ok(())
}
