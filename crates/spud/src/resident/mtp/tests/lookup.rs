//! Combined prompt lookup and extended draft depths.
use super::*;

// Cross the distributed page-selection threshold with real target rows.
// The same worker must survive a failed allocation and mixed request modes.
#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL with MTP"]
fn sampled_window_storage() -> Result<()> {
    let opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "17000",
        "--gpu-mib",
        "12500",
        "--gpu-experts",
        "2700",
        "--prefill-chunk",
        "2048",
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
        "--mtp-2",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
    let mut rt = Runtime::load(gpu, &pack, &p, 17000, threads)?;
    let mut mtp = Mtp::load(&mut rt, &pack, &p, Vocabulary::Full, opts.depth)?.unwrap();
    let prefix: Vec<_> = [760, 6511, 314, 198, 9338, 369, 16]
        .into_iter()
        .cycle()
        .take(16382)
        .collect();
    let mut cursor = Cursor::START;
    for tile in prefix.chunks(rt.tile) {
        rt.chunk(&pack, &mut cursor, tile, false, None, || Ok(()))?;
    }
    let base = rt.cache.checkpoint(cursor)?;
    let inputs = [198, 16, 13];
    // A non-memory HIP error must propagate without opening a window.
    gpu::NEXT_PIN_ERROR.set(Some(1));
    let error = rt
        .verify_with_sampler(
            &pack,
            &mut cursor,
            &inputs,
            &mut mtp.versions,
            Some(TargetSampler::Host(&mut |_, _| unreachable!())),
            || Ok(()),
        )
        .unwrap_err();
    assert_eq!(error.to_string(), "HIP error 1");
    assert!(rt.gpu.window.is_none() && rt.sampled_rows.is_none());
    assert_eq!(cursor, base.cursor);
    let mut serial = Vec::new();
    for id in inputs {
        serial.push(rt.step(&pack, &mut cursor, id, true, None)?);
    }
    for pageable in [false, true] {
        rt.sampled_rows = None;
        if pageable {
            gpu::NEXT_PIN_ERROR.set(Some(gpu::HIP_ERROR_OUT_OF_MEMORY));
        }
        let mut address = None;
        for sampled in [true, false, true] {
            cursor = rt.cache.restore(&base)?;
            let mut draw = |scores: &mut [f32], prior: &[u32]| {
                assert!(
                    scores
                        .iter()
                        .zip(&serial[prior.len()])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                inputs.get(prior.len() + 1).copied().unwrap_or(16)
            };
            let sampler: Option<TargetSampler<'_>> = if sampled {
                Some(TargetSampler::Host(&mut draw))
            } else {
                None
            };
            let block = rt.verify_with_sampler(
                &pack,
                &mut cursor,
                &inputs,
                &mut mtp.versions,
                sampler,
                || Ok(()),
            )?;
            if sampled {
                assert_eq!(block, [16, 13, 16]);
            }
            assert!(rt.gpu.window.is_none());
            let buffer = rt.sampled_rows.as_mut().context("lost sampled rows")?;
            assert_eq!(matches!(buffer, gpu::HostRows::Pageable(_)), pageable);
            let ptr = buffer.data().as_ptr();
            assert_eq!(*address.get_or_insert(ptr), ptr);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL with MTP"]
fn combined_lookup_commits() -> Result<()> {
    let opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "4096",
        "--gpu-mib",
        "12288",
        "--gpu-experts",
        "4000",
        "--rdna4",
        "--fused-decode",
        "--device-routing",
        "--mtp-2",
        "--ngram",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
    let mut rt = Runtime::load(gpu, &pack, &p, 4096, threads)?;
    let mut mtp = Mtp::load(&mut rt, &pack, &p, Vocabulary::Adaptive, opts.depth)?.unwrap();
    let history = tokenizer::encode(
        &pack.inventory.tokenizer,
        "numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]\nvalues = [1, 2, 3, 4, 5",
    )?;
    let (&anchor, prefix) = history.split_last().unwrap();
    let mut index = ngram::Index::new();
    let [first, second, third] = *index.propose(&history, 3, || Ok(()))? else {
        anyhow::bail!("missing repeated suffix")
    };
    let mut cursor = Cursor::START;
    rt.chunk(&pack, &mut cursor, prefix, false, None, || Ok(()))?;
    mtp.prefill(&mut rt, 0, prefix, || Ok(()))?;
    let base = rt.cache.checkpoint(cursor)?;
    let draft = mtp.checkpoint()?;
    // Cancel at the first poll after proposal 0, and inside verification.
    // Retry directly, without restoring either checkpoint in between.
    mtp.lookup = None;
    for cancel in [1, 3] {
        let mut calls = 0;
        let result = mtp.round(&mut rt, &pack, &mut cursor, &history, 3, || {
            calls += 1;
            ensure!(calls != cancel, "cancelled");
            Ok(())
        });
        assert_eq!(result.unwrap_err().to_string(), "cancelled");
        ensure!(cursor == base.cursor && rt.cache.checkpoint(cursor)?.mutable == base.mutable);
        ensure!(mtp.checkpoint()? == draft);
        let retry = mtp.round(&mut rt, &pack, &mut cursor, &history, 3, || Ok(()))?;
        let state = mtp.checkpoint()?;
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&draft))?;
        ensure!(retry == mtp.round(&mut rt, &pack, &mut cursor, &history, 3, || Ok(()))?);
        ensure!(state == mtp.checkpoint()?);
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&draft))?;
    }
    mtp.lookup = Some(ngram::Index::new());
    // Force rejection at either position, complete acceptance, and a
    // terminal correction. Compare the next step against serial catch-up.
    for (width, draws) in [
        (3, &[first ^ 1][..]),
        (3, &[first, second ^ 1]),
        (3, &[first, second, 17]),
        (3, &[first, chat::IM_END]),
        (4, &[first, second, third ^ 1]),
        (4, &[first, second, third, 17]),
    ] {
        if width == 4 && mtp.copy.is_none() {
            mtp.lookup = None;
            mtp.replay_delta(&mut rt)?;
            mtp.enable_copy(CopyMode::History)?;
        }
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&draft))?;
        let mut serial = Vec::new();
        for &id in [anchor, first, second, third].iter().take(draws.len()) {
            let before = cursor.pos;
            serial.push(rt.step(&pack, &mut cursor, id, true, None)?);
            mtp.prefill(&mut rt, before, &[id], || Ok(()))?;
        }
        let target = rt.cache.checkpoint(cursor)?;
        let state = mtp.checkpoint()?;
        let cache = mtp.draft.live_bytes(cursor.pos)?;
        let retry = rt.step(&pack, &mut cursor, 19, true, None)?;
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&draft))?;
        mtp.begin_turn(cursor.pos);
        assert!(mtp.schedule.loan_heat.is_none());
        if width == 4 {
            // Track the verifier's reads independently of the committed
            // prefix on this short fixture, including the rejection case.
            rt.heat = Some(residency::Heat::new());
            mtp.schedule.loan_heat = rt.heat.clone();
            // Cancel after lookup, before verification. Retry immediately.
            let mut polls = 0;
            let result = mtp.round(&mut rt, &pack, &mut cursor, &history, width, || {
                polls += 1;
                ensure!(polls != 2, "cancelled");
                Ok(())
            });
            ensure!(result.unwrap_err().to_string() == "cancelled");
            ensure!(cursor == base.cursor && mtp.checkpoint()? == draft);
            ensure!(mtp.stats.ngram_proposed == 0 && mtp.stats.proposed == 0);
        }
        let steps = mtp.stats.draft_steps;
        let mut pick = |row: &mut [f32], accepted: &[u32]| {
            assert_eq!(accepted, &draws[..accepted.len()]);
            assert!(row == serial[accepted.len()]);
            draws[accepted.len()]
        };
        let got = mtp.round_with_sampler(
            &mut rt,
            &pack,
            &mut cursor,
            &history,
            width,
            Some(TargetSampler::Host(&mut pick)),
            || Ok(()),
        )?;
        ensure!(
            got == draws
                && mtp.stats.ngram_proposed == 1
                && mtp.stats.draft_steps - steps == width - 2,
            "expected a lookup-assisted proposal at width {width}"
        );
        ensure!(mtp.stats.ngram_accepted == usize::from(draws.len() == width));
        if width == 4 {
            let routes =
                |heat: &residency::Heat| heat.scores().into_iter().flatten().sum::<u32>() as usize;
            // Neither tracker should have counted the cancelled attempt.
            assert_eq!(routes(&rt.heat.take().unwrap()), draws.len() * 40 * 8 * 256);
            assert_eq!(
                routes(mtp.schedule.loan_heat.as_ref().unwrap()),
                width * 40 * 8 * 256
            );
        }
        ensure!(cursor == target.cursor && rt.cache.checkpoint(cursor)?.mutable == target.mutable);
        ensure!(state == mtp.checkpoint()? && cache == mtp.draft.live_bytes(cursor.pos)?);
        ensure!(rt.step(&pack, &mut cursor, 19, true, None)? == retry);
    }
    if rt.weights.global.indexed_draft_head() {
        check_adaptive_retry(&mut rt, &pack, &mut mtp)?;
        super::passage::check(&mut rt, &pack, &mut mtp)?;
    }
    Ok(())
}

fn check_adaptive_retry(rt: &mut Runtime, pack: &Model, mtp: &mut Mtp) -> Result<()> {
    // Find a confident pair with no history continuation. Different
    // quantizations can reach the threshold at different positions.
    let ids = tokenizer::encode(
        &pack.inventory.tokenizer,
        "numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17",
    )?;
    mtp.enable_copy(CopyMode::Adaptive)?;
    for len in (ids.len() / 2)..=ids.len() {
        let history = &ids[..len];
        let (&anchor, prefix) = history.split_last().unwrap();
        let mut cursor = Cursor::START;
        rt.cache.mutable().clear()?;
        mtp.restore(None)?;
        mtp.begin_turn(prefix.len());
        rt.chunk(pack, &mut cursor, prefix, false, None, || Ok(()))?;
        mtp.prefill(rt, 0, prefix, || Ok(()))?;
        let base = rt.cache.checkpoint(cursor)?;
        let draft = mtp.checkpoint()?;
        let kv = mtp.draft.live_bytes(cursor.pos)?;
        let mut calls = 0;
        let cancelled = mtp.round(rt, pack, &mut cursor, history, 4, || {
            calls += 1;
            ensure!(calls != 3, "cancelled before verify");
            Ok(())
        });
        match cancelled {
            Ok(block) => {
                // A terminal first draft goes straight to one target step.
                // That path has no third poll at which to cancel.
                assert_eq!(
                    (
                        calls,
                        mtp.stats.draft_steps,
                        mtp.stats.verified_rows,
                        block.len()
                    ),
                    (2, 2, 1, 1)
                );
                continue;
            }
            Err(error) => assert_eq!(error.to_string(), "cancelled before verify"),
        }
        if mtp.stats.draft_steps != 3 {
            continue;
        }
        assert_eq!(mtp.stats.extra_proposed, 0);
        assert_eq!(cursor, base.cursor);
        ensure!(rt.cache.checkpoint(cursor)?.mutable == base.mutable);
        ensure!(mtp.checkpoint()? == draft && mtp.draft.live_bytes(cursor.pos)? == kv);

        // Read the cancelled proposals before the verifier reuses the image.
        // Retry immediately and force all three acceptances. Check each target
        // logit vector and both final caches against serial execution.
        let mut proposals = [0u32; 3];
        mtp.versions[1].part(0, 12).read(&mut proposals)?;
        let mut logits = vec![];
        let mut draw = |scores: &mut [f32], prior: &[u32]| {
            logits.push(scores.to_vec());
            proposals.get(prior.len()).copied().unwrap_or(17)
        };
        let block = mtp.round_with_sampler(
            rt,
            pack,
            &mut cursor,
            history,
            4,
            Some(TargetSampler::Host(&mut draw)),
            || Ok(()),
        )?;
        let mut expected = proposals.to_vec();
        if !terminal(proposals[2]) {
            expected.push(17);
        }
        assert_eq!(block, expected);
        assert_eq!(logits.len(), expected.len());
        assert_eq!(mtp.stats.verified_rows, expected.len());
        assert_eq!(mtp.stats.accepted, [0, 0, 0, 1]);
        assert_eq!(mtp.stats.ngram_proposed, 0);
        assert_eq!(
            (
                mtp.stats.extra_proposed,
                mtp.stats.extra_tested,
                mtp.stats.extra_accepted
            ),
            (1, 1, 1)
        );
        let target = rt.cache.checkpoint(cursor)?;
        let state = mtp.checkpoint()?;
        let cache = mtp.draft.live_bytes(cursor.pos)?;
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&draft))?;
        for (id, expected) in std::iter::once(anchor).chain(proposals).zip(logits) {
            let pos = cursor.pos;
            ensure!(rt.step(pack, &mut cursor, id, true, None)? == expected);
            mtp.prefill(rt, pos, &[id], || Ok(()))?;
        }
        ensure!(cursor == target.cursor && rt.cache.checkpoint(cursor)?.mutable == target.mutable);
        ensure!(state == mtp.checkpoint()? && cache == mtp.draft.live_bytes(cursor.pos)?);
        if expected.len() == 4 {
            return Ok(());
        }
    }
    anyhow::bail!("no adaptive prediction for the number sequence")
}

#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL with MTP"]
fn five_token_commits() -> Result<()> {
    let opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "4096",
        "--gpu-mib",
        "12288",
        "--gpu-experts",
        "4000",
        "--rdna4",
        "--fused-decode",
        "--device-routing",
        "--mtp-5",
        "--ngram-5",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
    let mut rt = Runtime::load(gpu, &pack, &p, 4096, threads)?;
    let mut mtp = Mtp::load(&mut rt, &pack, &p, Vocabulary::Full, opts.depth)?.unwrap();
    let history = tokenizer::encode(
        &pack.inventory.tokenizer,
        "numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]\nvalues = [1, 2, 3, 4, 5",
    )?;
    let (&anchor, prefix) = history.split_last().unwrap();
    let mut cursor = Cursor::START;
    rt.chunk(&pack, &mut cursor, prefix, false, None, || Ok(()))?;
    mtp.prefill(&mut rt, 0, prefix, || Ok(()))?;
    let base = rt.cache.checkpoint(cursor)?;
    let saved = mtp.checkpoint()?;
    let copied = ngram::Index::new().propose(&history, 5, || Ok(()))?;
    // Build all five guesses independently using host-fed draft logits.
    let mut h = vec![0f32; 8192];
    mtp.hidden.read(&mut h)?;
    let mut chain = vec![];
    let mut token = anchor;
    for i in 0..5 {
        token = best(&mtp.draft.step(
            &mut rt,
            cursor.pos + i,
            &[token],
            &mut h,
            DraftOutput::Logits,
        )?);
        ensure!(!terminal(token));
        chain.push(token);
    }
    ensure!(copied.len() == 5 && chain[0] == copied[0]);
    for lookup in [false, true] {
        mtp.lookup = lookup.then(ngram::Index::new);
        let guesses = if lookup { copied } else { &chain };
        // Cancel during the six-row target pass and discard uncommitted
        // draft state exactly as a fresh request would after disconnect.
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&saved))?;
        mtp.begin_turn(cursor.pos);
        let mut polls = 0;
        let cancelled = mtp
            .round(&mut rt, &pack, &mut cursor, &history, 6, || {
                polls += 1;
                ensure!(polls != 12, "cancelled wide window");
                Ok(())
            })
            .unwrap_err();
        ensure!(cancelled.to_string() == "cancelled wide window" && cursor == base.cursor);
        ensure!(rt.gpu.window.is_none() && rt.cache.checkpoint(cursor)?.mutable == base.mutable);
        for keep in 1..=6 {
            cursor = rt.cache.restore(&base)?;
            mtp.restore(Some(&saved))?;
            let mut logits = vec![];
            for id in std::iter::once(&anchor).chain(guesses).take(keep) {
                let pos = cursor.pos;
                logits.push(rt.step(&pack, &mut cursor, *id, true, None)?);
                mtp.prefill(&mut rt, pos, &[*id], || Ok(()))?;
            }
            let expected = rt.cache.checkpoint(cursor)?;
            let cache = mtp.draft.live_bytes(cursor.pos)?;
            let state = mtp.checkpoint()?;
            let retry = rt.step(&pack, &mut cursor, 19, true, None)?;
            cursor = rt.cache.restore(&base)?;
            mtp.restore(Some(&saved))?;
            mtp.begin_turn(cursor.pos);
            let mut draw = |scores: &mut [f32], prior: &[u32]| {
                assert_eq!(prior, &guesses[..prior.len()]);
                assert!(scores == logits[prior.len()]);
                if prior.len() + 1 == keep {
                    chat::IM_END
                } else {
                    guesses[prior.len()]
                }
            };
            let output = mtp.round_with_sampler(
                &mut rt,
                &pack,
                &mut cursor,
                &history,
                6,
                Some(TargetSampler::Host(&mut draw)),
                || Ok(()),
            )?;
            ensure!(output.len() == keep && output.last() == Some(&chat::IM_END));
            ensure!(
                mtp.stats.accepted[keep - 1] == 1
                    && mtp.stats.draft_steps == if lookup { 1 } else { 5 }
            );
            ensure!(
                cursor == expected.cursor
                    && rt.cache.checkpoint(cursor)?.mutable == expected.mutable
            );
            ensure!(mtp.checkpoint()? == state && mtp.draft.live_bytes(cursor.pos)? == cache);
            ensure!(rt.step(&pack, &mut cursor, 19, true, None)? == retry);
        }
    }
    Ok(())
}
