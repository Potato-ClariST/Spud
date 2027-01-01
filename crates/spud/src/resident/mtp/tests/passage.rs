use super::*;

// The caller has enabled adaptive copy on the compact Delta verifier.
pub(super) fn check(rt: &mut Runtime, pack: &Model, mtp: &mut Mtp) -> Result<()> {
    let mut history = (100..112).collect::<Vec<_>>();
    let triple = [282, 301, 205];
    history.extend(triple);
    history.extend(100..112);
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
    let mut held = vec![anchor];
    held.extend(triple);
    for keep in 1..=4 {
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&draft))?;
        let mut logits = Vec::new();
        for &id in &held[..keep] {
            let pos = cursor.pos;
            logits.push(rt.step(pack, &mut cursor, id, true, None)?);
            mtp.prefill(rt, pos, &[id], || Ok(()))?;
        }
        let target = rt.cache.checkpoint(cursor)?;
        let state = mtp.checkpoint()?;
        let cache = mtp.draft.live_bytes(cursor.pos)?;
        cursor = rt.cache.restore(&base)?;
        mtp.restore(Some(&draft))?;
        mtp.begin_turn(cursor.pos);
        let mut calls = 0;
        let cancelled = mtp.round(rt, pack, &mut cursor, &history, 4, || {
            calls += 1;
            ensure!(calls != 2, "cancel passage");
            Ok(())
        });
        assert_eq!(cancelled.unwrap_err().to_string(), "cancel passage");
        ensure!(cursor == base.cursor && rt.cache.checkpoint(cursor)?.mutable == base.mutable);
        ensure!(mtp.checkpoint()? == draft && mtp.draft.live_bytes(cursor.pos)? == kv);
        ensure!(mtp.stats.repeated_windows == 0 && mtp.stats.ngram_proposed == 0);
        let mut expected = triple[..keep - 1].to_vec();
        expected.push(chat::IM_END);
        let mut pick = |row: &mut [f32], accepted: &[u32]| {
            assert_eq!(accepted, &expected[..accepted.len()]);
            assert!(row == logits[accepted.len()]);
            expected[accepted.len()]
        };
        let got = mtp.round_with_sampler(
            rt,
            pack,
            &mut cursor,
            &history,
            4,
            Some(TargetSampler::Host(&mut pick)),
            || Ok(()),
        )?;
        assert_eq!(got, expected);
        assert_eq!(mtp.stats.draft_steps, 0);
        assert_eq!(mtp.stats.proposal_reads, 0);
        assert_eq!(mtp.stats.accepted[keep - 1], 1);
        assert_eq!(mtp.stats.repeated_windows, 1);
        assert_eq!(mtp.stats.repeated_accepted, usize::from(keep == 4));
        assert_eq!(mtp.stats.ngram_proposed, 1);
        assert_eq!(mtp.stats.ngram_tested, usize::from(keep >= 3));
        assert_eq!(mtp.stats.ngram_accepted, usize::from(keep == 4));
        ensure!(cursor == target.cursor && rt.cache.checkpoint(cursor)?.mutable == target.mutable);
        ensure!(state == mtp.checkpoint()? && cache == mtp.draft.live_bytes(cursor.pos)?);
    }
    Ok(())
}
