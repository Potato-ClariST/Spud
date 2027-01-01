//! Hong Kong vocabulary shortlist scores.
use super::*;

#[test]
#[ignore = "requires gfx1201 and the verified UD pack"]
fn hong_kong_proposal_scores() -> Result<()> {
    let opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "4096",
        "--gpu-mib",
        "12288",
        "--gpu-experts",
        "4450",
        "--rdna4",
        "--fused-decode",
        "--device-routing",
        "--mtp-2",
    ])?;
    let pack = Model::open(&opts.limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, Some(4096))?;
    let mut rt = Runtime::load(gpu, &pack, &p, 4096, threads)?;
    let mut mtp = Mtp::load(&mut rt, &pack, &p, Vocabulary::Full, opts.depth)?.unwrap();
    let assets = &pack.inventory.tokenizer;
    // Include cases with agreement, a missing candidate and a target correction.
    let encoder = chat::Encoder::new(assets)?;
    let mut found = false;
    for (text, as_chat) in [
        ("香港，香港，香港，香港，香港，香港，", false),
        ("城市：香港\n城市：香港\n城市：香港\n城市：", false),
        (
            "Reply with the two Traditional Chinese characters for Hong Kong. Output only those two characters.",
            true,
        ),
        ("請只重複以下句子：香港是我的家。", true),
        ("香港特別行政", false),
    ] {
        eprintln!("prefix {text:?}");
        rt.cache.mutable().clear()?;
        mtp.restore(None)?;
        let ids = if as_chat {
            let mut request = serde_json::from_value(serde_json::json!({
                "messages":[{"role":"user","content":text}], "reasoning_effort":"off"
            }))?;
            encoder.encode(&mut request)?.ids
        } else {
            tokenizer::encode(assets, text)?
        };
        let (&anchor, prefix) = ids.split_last().unwrap();
        let mut h = vec![0f32; 8192];
        let mut cursor = Cursor::START;
        for &token in prefix {
            mtp.draft
                .step(&mut rt, cursor.pos, &[token], &mut h, DraftOutput::Cache)?;
            rt.step(&pack, &mut cursor, token, true, None)?;
            rt.buffers(1)[0].read(&mut h)?;
        }
        // Compute the two choices from one vector, then check the actual GPU
        // projection paths from exactly the same hidden state and draft prefix.
        let saved = mtp.draft.cache.checkpoint(cursor)?;
        let scores = mtp.draft.step(
            &mut rt,
            cursor.pos,
            &[anchor],
            &mut h.clone(),
            DraftOutput::Logits,
        )?;
        let full = best(&scores);
        // Include the full winner if it lies outside the dense prefix.
        // Compare every gathered logit, including duplicate padding, before
        // another proposal overwrites the temporary projection buffer.
        if rt.weights.global.indexed_draft_head() {
            for prefix in [
                16384,
                32768,
                Shortlist::Ordinary.ranges()[0].1,
                65536,
                Shortlist::Hk.ranges()[1].0,
            ] {
                let mut ids = [prefix as u32, full.max(prefix as u32), 248319, 248319];
                ids.sort_unstable();
                let extra = mtp.versions[1].part(16, 16);
                extra.upload(&ids)?;
                let dst = mtp.versions[1].part(0, 12);
                mtp.draft.cache.restore(&saved)?;
                mtp.draft.shortlist = Some(Shortlist::Ordinary);
                mtp.draft.step(
                    &mut rt,
                    cursor.pos,
                    &[anchor],
                    &mut h.clone(),
                    DraftOutput::Proposal {
                        ids: dst,
                        index: 0,
                        extra: Some((prefix, extra)),
                        margin: true,
                    },
                )?;
                let mut winner = [0u32; 3];
                dst.read(&mut winner)?;
                assert_eq!(winner[0], full);
                let mut logits = vec![0u32; prefix + ids.len()];
                rt.buffers(1)[4].read(&mut logits)?;
                let mut sorted = logits
                    .iter()
                    .copied()
                    .map(f32::from_bits)
                    .collect::<Vec<_>>();
                sorted.select_nth_unstable_by(1, |a, b| b.total_cmp(a));
                assert_eq!(winner[2], (sorted[0] - sorted[1]).to_bits());
                for (got, id) in logits.into_iter().zip((0..prefix as u32).chain(ids)) {
                    assert_eq!(got, scores[id as usize].to_bits(), "draft token {id}");
                }
            }
        }
        for shortlist in [
            None,
            Some(Shortlist::Ordinary),
            Some(Shortlist::Hk),
            Some(Shortlist::Hybrid),
        ] {
            let expected = masked_winner(&scores, shortlist);
            mtp.draft.cache.restore(&saved)?;
            mtp.draft.shortlist = shortlist;
            let dst = mtp.versions[1].part(0, 4);
            mtp.draft.step(
                &mut rt,
                cursor.pos,
                &[anchor],
                &mut h,
                DraftOutput::Proposal {
                    ids: dst,
                    index: 0,
                    extra: None,
                    margin: false,
                },
            )?;
            let mut got = [0u32];
            dst.read(&mut got)?;
            assert_eq!(got[0], expected);
            eprintln!(
                "{shortlist:?}: {expected} {:?}, draft logit {}",
                String::from_utf8_lossy(&tokenizer::piece(assets, expected)?),
                scores[expected as usize]
            );
        }
        let target = rt.greedy_step(&pack, &mut cursor, anchor)?;
        eprintln!(
            "target: {target} {:?}",
            String::from_utf8_lossy(&tokenizer::piece(assets, target)?)
        );
        found |= full == target
            && !Shortlist::Ordinary.contains(target)
            && Shortlist::Hk.contains(target);
    }
    assert!(
        found,
        "missing HK-specific winner in the reference fixtures"
    );
    Ok(())
}
