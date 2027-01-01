//! Accepted prefix and cancellation checks.
use super::*;

// Exercise the first sparse query and a pooled-key boundary, including
// speculative writes to rows that a retry must overwrite. Only inspect
// bytes inside the committed prefix.
pub(super) fn check_commits(
    rt: &mut Runtime,
    pack: &Model,
    versions: &mut [Span],
    guard: impl Fn() -> Result<()>,
) -> Result<()> {
    rt.recall()?;
    rt.cache.mutable().clear()?;
    let mut cursor = Cursor::START;
    let prefix: Vec<_> = [760, 6511, 314, 198, 9338, 369, 16]
        .into_iter()
        .cycle()
        .take(2048)
        .collect();
    rt.heat = Some(residency::Heat::new());
    rt.track_experts()?;
    rt.chunk(pack, &mut cursor, &prefix, false, None, &guard)?;
    rt.chunk(pack, &mut cursor, &[13, chat::END], false, None, &guard)?;
    let mut heat = rt.heat.take().unwrap();
    rt.route_counts = None;
    // Only the final four rows remain. Passing the whole context as
    // remaining would let a rolling loan overwrite the 2,050-row prefix.
    let previous = residency::CacheSlots::new();
    let copies = rt.lend_cached(&heat.scores(), cursor.pos + 4, &previous, 4)?;
    ensure!(rt.loan.as_ref().unwrap().protected_end >= cursor.pos + 4);
    ensure!(copies.kv > 0 && copies.index > 0);
    heat.cap();
    let base = rt.cache.checkpoint(cursor)?;
    let end = cursor.pos;
    let max_width = if rt.gpu.policy.delta_tails.is_some() {
        4
    } else {
        3
    };
    let tail = |rt: &Runtime, n: usize| -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for (i, kv) in rt.cache.kv.iter().enumerate() {
            let stride = rt.cache.values.row_bytes();
            let mut rows = vec![0u8; n * stride];
            kv.part(end * stride, rows.len()).read(&mut rows)?;
            bytes.extend(rows);
            if end / 4 < (end + n) / 4 {
                let mut key = [0u8; 512];
                rt.cache
                    .blocks()
                    .part((i * (rt.cache.ctx / 4) + end / 4) * 512, 512)
                    .read(&mut key)?;
                bytes.extend(key);
            }
        }
        Ok(bytes)
    };
    // A restore keeps the appended rows. Without other bytes there, a row that
    // the window never writes would still match.
    let spoil = |rt: &Runtime| -> Result<()> {
        let row = rt.cache.values.row_bytes();
        for (i, kv) in rt.cache.kv.iter().enumerate() {
            let key = (i * (rt.cache.ctx / 4) + end / 4) * 512;
            for span in [
                kv.part(end * row, max_width * row),
                rt.cache.blocks().part(key, 512),
            ] {
                let mut bytes = vec![0u8; span.size()];
                span.read(&mut bytes)?;
                bytes.iter_mut().for_each(|b| *b = !*b);
                span.upload(&bytes)?;
            }
        }
        Ok(())
    };
    let mut correct = [198, 0, 0, 0];
    let correct = &mut correct[..max_width];
    for i in 0..max_width - 1 {
        correct[i + 1] = rt.greedy_step(pack, &mut cursor, correct[i])?;
        ensure!(!terminal(correct[i + 1]));
    }
    // Force eviction, then test the transitional map, completed map and
    // immediate recall with work still queued. The mutable prefix survives.
    let stream = gpu::Refresh::new()?;
    rt.recall()?;
    rt.lend_cached(&vec![vec![1; 256]; 40], end + 4, &previous, 4)?;
    rt.heat = Some(heat.clone());
    let copied = rt.refresh_on(Some(&stream), 4)?;
    ensure!(copied.uploads() > 0);
    rt.heat = None;
    for publish in [false, true] {
        cursor = rt.cache.restore(&base)?;
        if publish {
            rt.gpu.sync()?;
            ensure!(!rt.loan.as_mut().unwrap().publish(&stream)?);
        }
        for i in 0..2 {
            ensure!(rt.greedy_step(pack, &mut cursor, correct[i])? == correct[i + 1]);
        }
    }
    rt.recall()?;
    rt.lend_cached(&vec![vec![1; 256]; 40], end + 4, &previous, 4)?;
    rt.heat = Some(heat.clone());
    rt.refresh_on(Some(&stream), 4)?;
    rt.recall()?;
    rt.heat = None;
    rt.lend_cached(&heat.scores(), end + 4, &previous, 4)?;
    if std::env::var_os("SPUD_MTP_COSTS").is_some() {
        // Same incremental method as measure_plain_decode. Never repeat a
        // state update or an in-place reduction. Exclude restore from timing.
        let groups: &[&'static [&'static str]] = &[
            &[],
            &["loan_gu", "loan_down"],
            &["project.output.Q6_K"],
            &["project.attn_qkv_gate.Q5_K"],
            &["project.ssm_out.Q8_0"],
            &[
                "project.hc_attn_down_inject.Q8_0",
                "project.hc_ffn_down_inject.Q8_0",
                "project.hc_attn_up.Q6_K",
                "project.hc_ffn_up.Q6_K",
            ],
            &["gqa8_packed", "merge_splits"],
            &[
                "decode_argmax",
                "window_argmax_parts",
                "window_argmax_merge",
            ],
        ];
        for sweep in 0..groups.len() {
            for j in 0..groups.len() {
                let group = groups[(j + sweep) % groups.len()];
                guard()?;
                cursor = rt.cache.restore(&base)?;
                rt.gpu.sync()?;
                rt.gpu.diagnostics.repeat = group;
                rt.mapped_histogram.fill(0);
                let start = Instant::now();
                let block = rt.verify_window(pack, &mut cursor, correct, versions, || Ok(()))?;
                let ms = start.elapsed().as_secs_f64() * 1000.;
                rt.gpu.diagnostics.repeat = &[];
                ensure!(block.len() == max_width);
                eprintln!(
                    "window_cost {}",
                    serde_json::json!({
                        "group":group,"sweep":sweep,"ms":ms,"misses":rt.mapped_histogram
                    })
                );
            }
        }
    }
    for cancel in [4, 42] {
        cursor = rt.cache.restore(&base)?;
        let mut polls = 0;
        let error = rt
            .verify_window(pack, &mut cursor, correct, versions, || {
                polls += 1;
                ensure!(polls != cancel, "cancel fixture");
                Ok(())
            })
            .unwrap_err();
        ensure!(
            error.to_string() == "cancel fixture"
                && cursor == base.cursor
                && rt.gpu.window.is_none()
        );
        ensure!(rt.cache.checkpoint(cursor)?.mutable == base.mutable);
    }
    for (width, keep) in (2..=max_width)
        .rev()
        .flat_map(|w| (1..=w).map(move |k| (w, k)))
    {
        guard()?;
        cursor = rt.cache.restore(&base)?;
        rt.heat = Some(heat.clone());
        let mut expected = Vec::new();
        for &id in &correct[..keep] {
            expected.push(rt.greedy_step(pack, &mut cursor, id)?);
        }
        let mut last = vec![0u32; 8192];
        rt.buffers(1)[0].read(&mut last)?;
        let state = rt.cache.checkpoint(cursor)?;
        let appended = tail(rt, keep)?;
        let counts = rt.heat.take().unwrap().scores();
        let logits = rt.step(pack, &mut cursor, 16, true, None)?;
        let mut inputs = correct.to_vec();
        if keep < width {
            inputs[keep] = if expected[keep - 1] == 17 { 18 } else { 17 };
        }
        cursor = rt.cache.restore(&base)?;
        spoil(rt)?;
        rt.heat = Some(heat.clone());
        let trace = keep == 1
            && rt.gpu.policy.delta_tails.is_none()
            && std::env::var_os("SPUD_TEST_GRAPH").is_some();
        if trace {
            rt.gpu.record_window();
        }
        let got = rt.verify_window(pack, &mut cursor, &inputs[..width], versions, || Ok(()))?;
        if trace {
            let [streams, code, ..] = rt.buffers(width);
            // The old live state is now in versions[keep-1]. All captured
            // pointers remain valid until the next restore or placement change.
            rt.gpu.replay_window(
                &[streams, code.part(0, width * 4), rt.cache.mutable()],
                width,
            )?;
        }
        let mut retained = vec![0u32; 8192];
        rt.buffers(width)[0]
            .floats((keep - 1) * 8192, 8192)
            .read(&mut retained)?;
        ensure!(retained == last, "wrong residual for {width}/{keep}");
        ensure!(
            got == expected && cursor == state.cursor,
            "wrong prefix for {width}/{keep}"
        );
        let actual = rt.cache.checkpoint(cursor)?;
        if actual.mutable != state.mutable {
            let diff = actual
                .mutable
                .iter()
                .zip(&state.mutable)
                .position(|(a, b)| a != b)
                .unwrap()
                & !3;
            let mismatches = actual
                .mutable
                .as_chunks::<4>()
                .0
                .iter()
                .zip(state.mutable.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            anyhow::bail!(
                "wrong state for {width}/{keep} replay={} words={mismatches} first offset {diff} got {:02x?} expected {:02x?}",
                rt.gpu.policy.delta_tails.is_some(),
                &actual.mutable[diff..diff + 4],
                &state.mutable[diff..diff + 4]
            );
        }
        ensure!(
            tail(rt, keep)? == appended && counts == rt.heat.take().unwrap().scores(),
            "wrong cache or heat for {width}/{keep}"
        );
        let retry = rt.step(pack, &mut cursor, 16, true, None)?;
        ensure!(
            logits
                .iter()
                .zip(retry)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "wrong retry logits"
        );
    }
    guard()
}
