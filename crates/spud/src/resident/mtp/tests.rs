use super::*;
use crate::{Cli, best, relative, tokenizer};
use clap::Parser;

#[test]
fn rolling_loan_covers_the_entire_next_window() {
    // In serve the pending anchor consumes one position outside the budget.
    // The first such boundary in the IQ4 Rust 70K replay is at 70,767.
    assert!(!RefreshSchedule::expires(70764, 32002, 3, 70767, 102767));
    assert!(RefreshSchedule::expires(70766, 32000, 3, 70767, 102767));
    let end = 4096;
    let protected = 1536;
    for width in [3, 6, 8] {
        let last = protected - width;
        let expires = |pos, budget| RefreshSchedule::expires(pos, budget, width, protected, end);
        assert!(!expires(last, end - last));
        assert!(expires(last + 1, end - last - 1));
        assert!(expires(protected, 64));
        assert!(!expires(protected, 63));
        assert!(!expires(last + 1, end - last));
        assert!(!RefreshSchedule::expires(end - 2, 64, width, end, end));
    }
}

#[test]
fn early_refresh_is_pressure_gated_and_only_advances_the_first_window() {
    let start = residency::LONG_PROMPT;
    let mut plan = RefreshSchedule::new(start);
    let hot = [0, 60 * 20];
    assert!(!plan.due(start + 15, 128, 20, true, &hot));
    assert!(!plan.due(start + 16, 63, 20, true, &hot));
    assert!(!plan.due(start + 16, 128, 20, false, &hot));
    assert!(!plan.due(start + 16, 128, 20, true, &[0, 1199]));
    assert!(plan.due(start + 16, 128, 20, true, &hot));
    assert!(!plan.due(start + 32, 128, 40, true, &[0, 2400]));
    assert!(plan.due(start + 80, 128, 84, true, &[0, 2480]));
    assert!(!plan.due(start + 144, 128, 148, true, &[0, 3759]));
}

#[test]
fn quiet_probe_preserves_normal_window_and_short_prompts_skip_it() {
    for start in [128, residency::LONG_PROMPT] {
        let mut plan = RefreshSchedule::new(start);
        let misses = if start == 128 { 1100 } else { 500 };
        assert!(!plan.due(start + 16, 96, 16, true, &[0, misses]));
        assert!(plan.due(start + 64, 64, 64, true, &[0, 1280]));
    }
}

#[cfg(feature = "replay")]
#[test]
#[ignore = "requires gfx1201, a verified SPUD_TEST_MODEL and SPUD_TEST_EXPERTS"]
fn weight_bandwidth() -> Result<()> {
    let experts = std::env::var("SPUD_TEST_EXPERTS")?;
    let opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "131072",
        "--threads",
        "8",
        "--gpu-mib",
        "13056",
        "--gpu-experts",
        &experts,
        "--prefill-chunk",
        "1024",
        "--kv-k",
        "nvfp4",
        "--kv-v",
        "nvfp4",
        "--rdna4",
        "--packed-kv",
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
        "--mtp-2",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
    plan::check_extra(&opts.limits, &p, 0, 256 << 20)?;
    let mut rt = Runtime::load(gpu, &pack, &p, opts.limits.ctx as usize, threads)?;
    let early = rt.draft_slab.is_some();
    let mtp = Mtp::load(&mut rt, &pack, &p, Vocabulary::Shortlist, opts.depth)?.unwrap();
    let draft = &mtp.draft;
    let headroom = opts.limits.host_headroom_mib << 20;
    let ids = mtp.versions[1].part(0, 4);
    let mut samples = Vec::new();
    let mut winner = None;
    for _ in 0..6 {
        run::guard(&hip::readings()?, headroom)?;
        // Each proposal is at position zero, before any pooled key is live.
        // Reset the pending sum between batches, outside the timed interval.
        draft.cache.pending.clear()?;
        rt.gpu.sync()?;
        let start = Instant::now();
        for _ in 0..64 {
            draft.run(
                &mut rt,
                0,
                &[760],
                mtp.hidden,
                mtp.versions[0],
                DraftOutput::Proposal {
                    ids,
                    index: 0,
                    extra: None,
                    margin: false,
                },
            )?;
            let mut id = [0u32];
            ids.read(&mut id)?;
            ensure!(rt.routing.as_mut().unwrap().0.bytes()[..4] == [0; 4]);
            ensure!(u64::from(id[0]) < VOCAB && *winner.get_or_insert(id[0]) == id[0]);
        }
        samples.push(1000. * start.elapsed().as_secs_f64() / 64.);
    }
    eprintln!(
        "Proposal {}",
        serde_json::json!({
            "experts": p.gpu_experts, "early":early, "id":winner, "ms":samples
        })
    );
    let g = &rt.gpu;
    // No inference follows. Reuse an existing target state as the checksum sink.
    let sink = rt.cache.mutable();
    let gate = "ffn_gate_exps.weight";
    let late = &rt.weights.layers[39];
    let host = late.host[gate]
        .data
        .device()
        .context("missing host alias")?;
    for (label, src) in [
        ("target_head", rt.weights.global.get("output.weight")),
        ("target_first", rt.weights.layers[0].get(gate)),
        ("target_last", late.get(gate)),
        ("draft_gate", draft.block.get(gate)),
        ("draft_up", draft.block.get("ffn_up_exps.weight")),
        ("draft_down", draft.block.get("ffn_down_exps.weight")),
        ("mapped", host),
        ("scratch", rt.scratch),
        ("verifier", mtp.versions[0]),
    ] {
        let blocks = src.size() >> 16;
        ensure!(blocks > 0 && blocks * 1024 <= sink.size() && u64::from(src).is_multiple_of(16));
        let mut samples = Vec::new();
        if matches!(label, "scratch" | "verifier") {
            // Initialize unused workspace before probing it. No live weights
            // or active KV slots are aliased by these spans in this test.
            src.clear()?;
        }
        g.sync()?;
        for _ in 0..6 {
            let r = hip::readings()?;
            run::guard(&r, headroom)?;
            let start = Instant::now();
            for _ in 0..4 {
                launch!(g, c"weight_read_probe", blocks, 256, src, sink);
            }
            g.sync()?;
            samples.push((blocks << 18) as f64 / start.elapsed().as_secs_f64() / 1e9);
        }
        let r = hip::readings()?;
        run::guard(&r, headroom)?;
        eprintln!(
            "Bandwidth {}",
            serde_json::json!({
                "experts": p.gpu_experts, "early":early, "tensor":label, "bytes":blocks<<16,
                "gpu_allocated":g.bytes, "margin":r.dxgi_budget-r.dxgi_used, "gb_s":samples
            })
        );
    }
    Ok(())
}

#[test]
fn depth_and_shortlist_arguments() {
    for command in ["plan", "resident", "serve"] {
        let mut args = vec![
            "spud",
            command,
            "--model",
            "pack",
            "--rdna4",
            "--fused-decode",
            "--device-routing",
        ];
        if command == "resident" {
            args.extend(["--tokens", "16"]);
        }
        let parse = |extra: &[&str]| Cli::try_parse_from(args.iter().chain(extra));
        assert!(parse(&[]).is_ok());
        assert!(parse(&["--mtp-1"]).is_ok());
        assert!(parse(&["--mtp-2"]).is_ok());
        assert!(parse(&["--ngram"]).is_ok());
        assert!(parse(&["--ngram", "--mtp-1"]).is_err());
        assert!(parse(&["--ngram", "--mtp-2"]).is_ok());
        assert!(parse(&["--mtp-5"]).is_ok());
        assert!(parse(&["--ngram-5"]).is_ok());
        assert!(parse(&["--mtp-2", "--ngram-5"]).is_ok());
        assert!(parse(&["--mtp-5", "--ngram-5"]).is_ok());
        assert!(parse(&["--mtp-5", "--mtp-2"]).is_err());
        assert!(parse(&["--ngram-5", "--ngram"]).is_err());
        assert!(parse(&["--ngram-5", "--mtp-1"]).is_err());
        assert!(parse(&["--mtp-1", "--mtp-2"]).is_err());
        if command == "serve" {
            assert!(parse(&["--mtp-2", "--mtp-refresh", "async"]).is_ok());
            assert!(parse(&["--mtp-refresh", "async"]).is_err());
        }
        if command != "plan" {
            assert!(parse(&["--mtp-shortlist"]).is_err());
            assert!(parse(&["--mtp-adaptive-vocab"]).is_err());
            assert!(parse(&["--mtp-vocab", "hk"]).is_err());
            if command == "resident" {
                assert!(parse(&["--mtp-shared-eh"]).is_err());
                assert!(parse(&["--mtp-2", "--mtp-refresh", "async"]).is_err());
                for mode in ["sync", "off", "async"] {
                    assert!(
                        parse(&[
                            "--mtp-2",
                            "--mtp-shared-eh",
                            "--stream-experts",
                            "--promote-experts",
                            "--elastic-experts",
                            "--mtp-refresh",
                            mode
                        ])
                        .is_ok()
                    );
                }
            }
            for depth in ["--mtp-1", "--mtp-2"] {
                assert!(parse(&[depth, "--mtp-shortlist"]).is_ok());
                assert!(parse(&[depth, "--mtp-adaptive-vocab"]).is_ok());
                assert!(parse(&[depth, "--mtp-shortlist", "--mtp-adaptive-vocab"]).is_err());
                for policy in [
                    "full",
                    "shortlist",
                    "hk",
                    "hybrid",
                    "adaptive-two",
                    "adaptive",
                ] {
                    assert!(parse(&[depth, "--mtp-vocab", policy]).is_ok());
                    assert!(parse(&[depth, "--mtp-vocab", policy, "--mtp-shortlist"]).is_err());
                    assert!(
                        parse(&[depth, "--mtp-vocab", policy, "--mtp-adaptive-vocab"]).is_err()
                    );
                }
                if command == "resident" {
                    for conflict in [
                        "--check-restore",
                        "--compare",
                        "--profile-host",
                        "--profile-ops",
                    ] {
                        assert!(parse(&[depth, conflict]).is_err());
                    }
                }
            }
        }
    }
}

fn masked_winner(scores: &[f32], list: Option<Shortlist>) -> u32 {
    let Some(list) = list else {
        return best(scores);
    };
    let mut masked = scores.to_vec();
    for (id, score) in masked.iter_mut().enumerate() {
        if !list.contains(id as u32) {
            *score = f32::NEG_INFINITY;
        }
    }
    best(&masked)
}

#[test]
fn forced_windows() -> Result<()> {
    assert_eq!(chain_len(&[chat::END, 11]), 1);
    assert_eq!(chain_len(&[chat::IM_END, 11]), 1);
    assert_eq!(chain_len(&[11]), 1);
    assert_eq!(chain_len(&[11, 12]), 2);
    assert_eq!(chain_len(&[11, 12, chat::IM_END, 14, 15]), 3);
    for (proposals, budget, expected) in [
        ([99, 12], 3, vec![11]),
        ([11, 99], 3, vec![11, 12]),
        ([11, 12], 3, vec![11, 12, 13]),
        ([11, 12], 1, vec![11]),
    ] {
        let mut consumed = Vec::new();
        let ids = verify(10, &proposals, budget, |id| {
            consumed.push(id);
            Ok(id + 1)
        })?;
        assert_eq!(ids, expected);
        assert_eq!(
            consumed,
            (10..10 + expected.len() as u32).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        verify(1, &[chat::END, 2], 3, |_| Ok(chat::END))?,
        [chat::END]
    );
    assert!(verify(1, &[2, 3], 3, |_| anyhow::bail!("cancelled")).is_err());
    Ok(())
}

fn check_shared_eh(rt: &Runtime, draft: &Draft) -> Result<()> {
    // Use four independent Q5_K MMVQs as the arithmetic control. The
    // default MMQ instead uses a different activation layout and reduction.
    let g = &rt.gpu;
    let q = g.quant.unwrap();
    let w = draft.block.get("nextn.eh_proj.weight");
    let e = rt.scratch.floats(0, 8192);
    let h = rt.scratch.floats(8192, 8192);
    let pairs = rt.scratch.floats(16384, 16384);
    let y = rt.scratch.floats(32768, 8192);
    let values: Vec<_> = (0..16384)
        .map(|i| ((i * 17 % 313) as f32 - 156.) / 157.)
        .collect();
    e.upload(&values[..8192])?;
    h.upload(&values[8192..])?;
    operators::hc::pairs(g, (e, 8192), h, pairs, 2048, 4, 1)?;
    operators::linear::blocks(g, pairs, 4096, 4096, 4, 0, None, q)?;
    grid!(
        g,
        c"mmvq_q5",
        512,
        4,
        128,
        w,
        q,
        y,
        4096u32,
        2048u32,
        crate::resident::gpu::Argument::U64(0),
        0u32
    );
    let mut expected = vec![0f32; 8192];
    y.read(&mut expected)?;
    q.part(0, 5 * 64 * 36).clear()?;
    y.upload(&[f32::NAN; 8192])?;
    grid!(g, c"pack_eh", 80, 1, 128, e, h, q);
    grid!(g, c"shared_eh", 512, 1, 128, w, q, y);
    let mut actual = vec![0f32; 8192];
    y.read(&mut actual)?;
    ensure!(
        actual == expected && actual.iter().all(|x| x.is_finite()),
        "shared Q5_K projection mismatch"
    );
    Ok(())
}

fn check_chain(rt: &mut Runtime, mtp: &mut Mtp) -> Result<()> {
    let mut hidden = vec![0f32; 8192];
    let scratch = mtp.versions[0];
    let ids = mtp.versions[1].part(0, 8);
    let anchor = 760;
    for shortlist in [
        None,
        Some(Shortlist::Hk),
        Some(Shortlist::Hybrid),
        Some(Shortlist::Ordinary),
    ] {
        mtp.draft.shortlist = shortlist;
        mtp.restore(None)?;
        let mut serial = [0u32; 2];
        hidden.fill(0.);
        let mut token = anchor;
        // Independent full logits from the host-fed graph. Mask rows
        // excluded by the selected proposal ranges on the CPU.
        for (i, id) in serial.iter_mut().enumerate() {
            let scores = mtp
                .draft
                .step(rt, i, &[token], &mut hidden, DraftOutput::Logits)?;
            token = masked_winner(&scores, shortlist);
            *id = token;
        }
        let serial_state = mtp.draft.live_bytes(2)?;
        mtp.restore(None)?;
        for index in 0..2 {
            let h = if index == 0 {
                mtp.hidden
            } else {
                scratch.floats(0, 8192)
            };
            mtp.draft.run(
                rt,
                index,
                &[anchor],
                h,
                scratch,
                DraftOutput::Proposal {
                    ids,
                    index,
                    extra: None,
                    margin: false,
                },
            )?;
        }
        let mut got = [0u32; 2];
        ids.read(&mut got)?;
        ensure!(
            got == serial && mtp.draft.live_bytes(2)? == serial_state,
            "proposal chain diverged"
        );
    }
    mtp.restore(None)?;
    Ok(())
}

mod commits;
#[cfg(feature = "wmma-trial")]
mod fixed_window;
mod lookup;
mod measurement;
mod passage;
mod vocabulary;
use commits::check_commits;

// Isolate draft feature consumption from different target placements,
// sampling and verification. Exercise a full tile and two partial tails.
#[test]
#[ignore = "requires gfx1201 and a verified MTP SPUD_TEST_MODEL"]
fn draft_prefill_preserves_target() -> Result<()> {
    let opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "262144",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--prefill-chunk",
        "4096",
        "--threads",
        "8",
        "--gpu-experts",
        "2516",
        "--rdna4",
        "--stream-experts",
        "--gpu-prompt-groups",
        "--packed-kv",
        "--device-routing",
        "--fused-decode",
        "--mtp-2",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
    let mut rt = Runtime::load(gpu, &pack, &p, 262144, threads)?;
    let mut mtp = Mtp::load(&mut rt, &pack, &p, Vocabulary::Adaptive, opts.depth)?.unwrap();
    let guard = || run::guard(&hip::readings()?, opts.limits.host_headroom_mib << 20);
    let text = include_str!("../../../../spud-reference/src/attention.rs");
    let ids = tokenizer::encode(&pack.inventory.tokenizer, text)?;
    let mut cursor = Cursor::START;
    rt.cache.mutable().clear()?;
    rt.gpu.policy.shared_q8_prompt = false;
    for n in [256, 4096, 17] {
        let pos = cursor.pos;
        let tokens: Vec<_> = ids.iter().copied().cycle().skip(pos).take(n).collect();
        let start = rt.cache.checkpoint(cursor)?;
        // Compare against the original prompt kernels in the same allocation.
        #[cfg(feature = "matrix-trial")]
        let schedule = std::mem::take(&mut rt.gpu.policy.matrix.prompt);
        let expected = rt.chunk(&pack, &mut cursor, &tokens, true, None, guard)?;
        #[cfg(feature = "matrix-trial")]
        {
            rt.gpu.policy.matrix.prompt = schedule;
        }
        let before = rt.cache.checkpoint(cursor)?;
        let mut residual = vec![0u8; n * 8192 * 4];
        rt.buffers(n)[0].read(&mut residual)?;
        // Re-run the same suffix at the same position before advancing the draft.
        cursor = rt.cache.restore(&start)?;
        rt.gpu.policy.shared_q8_prompt = true;
        let shared = rt.chunk(&pack, &mut cursor, &tokens, true, None, guard)?;
        rt.gpu.policy.shared_q8_prompt = false;
        ensure!(
            shared
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits())),
            "shared prompt logits changed at {pos}"
        );
        ensure!(
            rt.cache.checkpoint(cursor)?.mutable == before.mutable,
            "shared state changed at {pos}"
        );
        let mut actual = vec![0u8; residual.len()];
        rt.buffers(n)[0].read(&mut actual)?;
        ensure!(actual == residual, "shared residual changed at {pos}");
        mtp.prefill(&mut rt, pos, &tokens, guard)?;
        ensure!(
            rt.cache.checkpoint(cursor)?.mutable == before.mutable,
            "target state changed at {pos}"
        );
        rt.buffers(n)[0].read(&mut actual)?;
        ensure!(actual == residual, "target residual changed at {pos}");
        let mut logits = vec![0f32; expected.len()];
        rt.project(n)?.read(&mut logits)?;
        ensure!(logits == expected, "target logits changed at {pos}");
        guard()?;
    }
    // Reuse the loaded target and its three version buffers. Test a shared
    // prompt pack followed by rejected and cancelled verification windows.
    // The FP16 kernels share their operands without these groups.
    rt.gpu.policy.prompt16 = false;
    rt.gpu.policy.shared_q8_prompt = true;
    rt.gpu.diagnostics.shared_groups.set([0, 0]);
    // check_commits prefills 2048 rows and then two more. Neither single
    // steps nor the verifier windows may contribute a shared prompt group.
    assert!(!rt.gpu.policy.cpu_short_tiles);
    let expected = rt.expected_q8_prompt_groups().map(|count| 2 * count);
    check_commits(&mut rt, &pack, &mut mtp.versions, guard)?;
    assert_eq!(
        rt.gpu.diagnostics.shared_groups.get(),
        expected,
        "MTP target prompt groups"
    );
    rt.recall()?;
    mtp.replay_delta(&mut rt)?;
    // Compare a single upload spanning two draft tiles against the old
    // per-tile path. Both execute [1, DRAFT_TILE, 1] on identical residuals.
    let split = DRAFT_TILE + 1;
    let tokens: Vec<_> = ids.iter().copied().cycle().take(split + 1).collect();
    rt.cache.mutable().clear()?;
    cursor = Cursor::START;
    rt.chunk(&pack, &mut cursor, &tokens, false, None, guard)?;
    let rows = rt.buffers(tokens.len())[0];
    // restore(None) only clears hidden and pending. Distinct sentinels
    // keep stale KV or pooled keys from masking a missing write.
    let cache = mtp.cache();
    let spans = [
        cache.kv[0].part(0, tokens.len() * cache.values.row_bytes()),
        cache.blocks().part(0, tokens.len() / 4 * 512),
    ];
    for span in spans {
        span.clear()?;
    }
    mtp.restore(None)?;
    mtp.prefill_rows(&mut rt, 0, &tokens, rows, guard)?;
    let draft = mtp.draft.live_bytes(tokens.len())?;
    let state = mtp.checkpoint()?;
    for span in spans {
        span.upload(&vec![0xffu8; span.size()])?;
    }
    mtp.restore(None)?;
    mtp.prefill_rows(
        &mut rt,
        0,
        &tokens[..split],
        rows.floats(0, split * 8192),
        guard,
    )?;
    mtp.prefill_rows(
        &mut rt,
        split,
        &tokens[split..],
        rows.floats(split * 8192, 8192),
        guard,
    )?;
    ensure!(
        mtp.draft.live_bytes(tokens.len())? == draft,
        "draft KV across tiles"
    );
    ensure!(mtp.checkpoint()? == state, "draft checkpoint across tiles");
    rt.window_cache = true;
    rt.rolling_experts = true;
    let scores = vec![vec![1; 256]; 40];
    let copies = rt.lend_cached(&scores, cursor.pos + 12, &residency::CacheSlots::new(), 12)?;
    ensure!(copies.draft_cache_slots > 0 && copies.draft_cache_slots <= copies.cache_slots);
    let mut history = tokens.clone();
    history.push(198);
    mtp.begin_turn(cursor.pos);
    mtp.enable_copy(CopyMode::History)?;
    let mut next = cursor;
    let result = mtp
        .round(&mut rt, &pack, &mut next, &history, 5, guard)
        .context("draft cache loan")?;
    ensure!(rt.loan.is_some() && !result.is_empty());
    let pending = mtp.cache().pending.size();
    ensure!(mtp.draft.live_bytes(tokens.len())?[pending..] == draft[pending..]);
    // A final prompt row must not evict a freshly placed loan.
    let streams = rt.buffers(1)[0];
    // Simulate a rolling window ending before the request ceiling. A
    // draft-only extension reaches this guard before any target forward.
    rt.loan.as_mut().unwrap().protected_end = next.pos + 1;
    mtp.prefill_rows(&mut rt, next.pos, &[198], streams, guard)?;
    ensure!(rt.loan.is_some());
    mtp.prefill_rows(&mut rt, next.pos + 1, &[198], streams, guard)?;
    ensure!(rt.loan.is_none());
    // A multi-row prefill can reuse the entire image only after recall.
    rt.lend_cached(&scores, next.pos + 6, &residency::CacheSlots::new(), 4)?;
    let pair = rt.buffers(2)[0];
    pair.clear()?;
    mtp.prefill_rows(&mut rt, next.pos + 2, &[198, 198], pair, guard)?;
    ensure!(rt.loan.is_none());
    check_commits(&mut rt, &pack, &mut mtp.versions, guard).context("rolling loan commits")?;
    Ok(())
}
