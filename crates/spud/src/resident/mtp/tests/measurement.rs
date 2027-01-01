//! MTP replay and timing.
use super::*;

fn replay(
    rt: &mut Runtime,
    pack: &Model,
    mtp: &mut Mtp,
    folder: std::path::PathBuf,
    guard: impl Fn() -> Result<()>,
) -> Result<()> {
    use std::{env, fs};
    // Exercise the same release fixture IDs with one warm-up. The
    // reference continuation is read only for validation after timing.
    let rounds: usize = env::var("SPUD_MTP_ROUNDS").unwrap_or("3".into()).parse()?;
    ensure!(rounds > 0);
    for case in ["rust", "python"] {
        let prompt = tokenizer::encode(
            &pack.inventory.tokenizer,
            &fs::read_to_string(folder.join(format!("{case}.txt")))?,
        )?;
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(folder.join(format!("plain-{case}.json")))?)?;
        let plain: Vec<u32> = serde_json::from_value(report["generated"].clone())?;
        let limit = plain.len();
        ensure!(
            limit == 256
                && report["prompt_tokens"] == prompt.len()
                && report["speculation"] == "off"
                && report["ctx"] == rt.cache.ctx
                && report["placement"]["reserve"]["prefill_tile"] == rt.tile
                && report["placement"]["gpu_experts"] == 3270,
            "incompatible replay report"
        );
        rt.recall()?;
        rt.undo_promotions()?;
        rt.cache.mutable().clear()?;
        mtp.draft.cache.mutable().clear()?;
        mtp.hidden.clear()?;
        let mut cursor = Cursor::START;
        rt.track_experts()?;
        rt.heat = Some(residency::Heat::new());
        for tile in prompt.chunks(rt.tile) {
            let pos = cursor.pos;
            let last = pos + tile.len() == prompt.len();
            let logits = rt.chunk(pack, &mut cursor, tile, last, None, &guard)?;
            if last {
                ensure!(best(&logits) == plain[0]);
            }
            mtp.prefill(rt, pos, tile, &guard)?;
        }
        let mut heat = rt.heat.take().unwrap();
        let scores = heat.scores();
        rt.promote_elastic(&scores, cursor, plain.len())?;
        heat.cap();
        let target = rt.cache.checkpoint(cursor)?;
        let draft = mtp.draft.cache.checkpoint(cursor)?;
        let mut hidden = vec![0f32; 8192];
        mtp.hidden.read(&mut hidden)?;
        let mut reference = None;
        for round in 0..=rounds {
            rt.recall()?;
            rt.lend(&scores, prompt.len() + plain.len())?;
            rt.heat = Some(heat.clone());
            rt.mapped_histogram.fill(0);
            cursor = rt.cache.restore(&target)?;
            mtp.draft.cache.restore(&draft)?;
            mtp.hidden.upload(&hidden)?;
            mtp.begin_turn(cursor.pos);
            rt.ple
                .as_mut()
                .context("missing Qwen4 PLE pipeline")?
                .reader()
                .cold();
            let reads = rt
                .ple
                .as_mut()
                .context("missing Qwen4 PLE pipeline")?
                .reader()
                .reads;
            let wait = rt
                .ple
                .as_mut()
                .context("missing Qwen4 PLE pipeline")?
                .reader()
                .wait_ns;
            let mut ids = vec![plain[0]];
            mtp.observe(plain[0]);
            guard()?;
            rt.gpu.sync()?;
            let start = Instant::now();
            while ids.len() < limit {
                let before = cursor.pos;
                let block = mtp.round(rt, pack, &mut cursor, &ids, limit - ids.len(), || Ok(()))?;
                for id in block {
                    mtp.observe(id);
                    std::hint::black_box(tokenizer::piece(&pack.inventory.tokenizer, id)?);
                    ids.push(id);
                }
                if before / 128 != cursor.pos / 128 {
                    guard()?;
                }
            }
            let seconds = start.elapsed().as_secs_f64();
            ensure!(ids == plain[..limit], "mismatched {case} continuation");
            let state = rt.cache.checkpoint(cursor)?;
            let saved = reference.get_or_insert_with(|| state.mutable.clone());
            ensure!(*saved == state.mutable);
            eprintln!(
                "trial {}",
                serde_json::json!({
                    "case":case, "round":round, "reads":rt.ple.as_mut().context("missing Qwen4 PLE pipeline")?.reader().reads-reads,
                    "wait_ms":(rt.ple.as_mut().context("missing Qwen4 PLE pipeline")?.reader().wait_ns-wait) as f64/1e6,
                    "tps":(limit-1) as f64/seconds,"stats":mtp.stats,
                    "ms":1000.*seconds/mtp.stats.accepted.iter().sum::<usize>() as f64
                })
            );
        }
    }
    Ok(())
}

/// Relative errors of the pending key, the KV rows and the completed keys
/// between the `live_bytes` of two draft caches with `rows` positions.
fn cache_errors(a: &[u8], b: &[u8], rows: usize) -> Result<[f64; 3]> {
    let parts = |bytes: &[u8]| -> Result<[Vec<f32>; 3]> {
        let floats = |b: &[u8]| {
            let words = b.as_chunks::<4>().0.iter();
            words.map(|v| f32::from_le_bytes(*v)).collect::<Vec<_>>()
        };
        let (pending, rest) = bytes.split_at(512);
        let (codes, keys) = rest.split_at(rows * plan::KvValue::Q8.row_bytes());
        let mut kv = vec![0f32; codes.len() / 34 * 32];
        for (src, dst) in codes
            .as_chunks::<34>()
            .0
            .iter()
            .zip(kv.as_chunks_mut::<32>().0)
        {
            spud_reference::quant::block(spud_format::layout::Encoding::Q8_0, src, dst)?;
        }
        Ok([floats(pending), kv, floats(keys)])
    };
    let (a, b) = (parts(a)?, parts(b)?);
    Ok(std::array::from_fn(|i| relative(&a[i], &b[i])))
}

#[test]
#[ignore = "requires gfx1201 and a verified SPUD_TEST_MODEL with Q5_K MTP"]
fn measure_mtp2() -> Result<()> {
    let format = std::env::var("SPUD_TEST_KV_V").unwrap_or("q8".into());
    let mut opts = crate::resident::tests::resident_options(&[
        "--ctx",
        "262144",
        "--threads",
        "8",
        "--gpu-mib",
        "12288",
        "--prefill-chunk",
        if format == "q8" { "2048" } else { "4096" },
        "--kv-k",
        if format == "nvfp4" { "nvfp4" } else { "q8" },
        "--kv-v",
        &format,
        "--rdna4",
        "--packed-kv",
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
        "--mtp-2",
    ])?;
    let folder = std::env::var_os("SPUD_MTP_REPLAY");
    if folder.is_some() {
        // The placement of the saved reports. Mixed quants fit fewer experts.
        opts.limits.gpu_experts = Some(3270);
    }
    let mut pack = Model::open(&opts.limits.model, false)?;
    ensure!(pack.inventory.features.mtp);
    let ctx = opts.limits.ctx as usize;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, Some(ctx))?;
    plan::check_extra(&opts.limits, &p, 0, 256 << 20)?;
    let mut rt = Runtime::load(gpu, &pack, &p, ctx, threads)?;
    let mut mtp = Mtp::load(&mut rt, &pack, &p, Vocabulary::Shortlist, opts.depth)?
        .context("expected MTP")?;
    ensure!(mtp.draft.cache.values == plan::KvValue::Q8);
    mtp.draft.shared_eh = std::env::var_os("SPUD_MTP_SHARED_EH").is_some();
    let guard = || run::guard(&hip::readings()?, opts.limits.host_headroom_mib << 20);
    guard()?;
    if let Some(folder) = folder {
        return replay(&mut rt, &pack, &mut mtp, folder.into(), guard);
    }
    check_shared_eh(&rt, &mtp.draft)?;
    check_chain(&mut rt, &mut mtp)?;
    let draft = &mtp.draft;
    let prompt = tokenizer::encode(&pack.inventory.tokenizer, "def fibonacci(n):")?;
    let mut h = vec![0f32; 8192];
    let mut cursor = Cursor::START;
    let mut anchor = 0;
    rt.heat = Some(residency::Heat::new());
    for &token in &prompt {
        draft.step(&mut rt, cursor.pos, &[token], &mut h, DraftOutput::Cache)?;
        anchor = best(&rt.step(&pack, &mut cursor, token, true, None)?);
        rt.buffers(1)[0].read(&mut h)?;
    }
    const STEPS: usize = 96;
    let scores = rt.heat.take().unwrap().scores();
    rt.promote_elastic(&scores, cursor, STEPS + 1)?;
    let prefix = rt.cache.checkpoint(cursor)?;
    let draft_prefix = draft.cache.checkpoint(cursor)?;
    let last_hidden = h.clone();
    let mut plain = vec![anchor];
    let start = Instant::now();
    while plain.len() <= STEPS && !terminal(*plain.last().unwrap()) {
        plain.push(rt.greedy_step(&pack, &mut cursor, *plain.last().unwrap())?);
    }
    let plain_s = start.elapsed().as_secs_f64();
    let expected = rt.cache.checkpoint(cursor)?;
    ensure!(plain.len() > 2);
    cursor = rt.cache.restore(&prefix)?;
    let mut ids = vec![anchor];
    mtp.observe(anchor);
    mtp.hidden.upload(&last_hidden)?;
    rt.mapped_histogram.fill(0);
    let start = Instant::now();
    while ids.len() <= STEPS && !terminal(*ids.last().unwrap()) {
        guard()?;
        let budget = STEPS + 1 - ids.len();
        let block = mtp.round(&mut rt, &pack, &mut cursor, &ids, budget, || Ok(()))?;
        ensure!(
            plain.get(ids.len()..ids.len() + block.len()) == Some(&block[..]),
            "target diverged at {}",
            ids.len()
        );
        for id in block {
            mtp.observe(id);
            ids.push(id);
        }
    }
    rt.gpu.sync()?;
    let draft = &mtp.draft;
    let seconds = start.elapsed().as_secs_f64();
    ensure!(
        ids == plain
            && cursor == expected.cursor
            && rt.cache.checkpoint(cursor)?.mutable == expected.mutable
    );
    guard()?;
    eprintln!(
        "mtp2 {}",
        serde_json::json!({
            "ctx":ctx,"gpu_bytes":rt.gpu.bytes,"intervals":ids.len()-1,
            "stats":mtp.stats,"mapped":rt.mapped_histogram,
            "seconds":seconds,"delivered_tps":(ids.len()-1) as f64/seconds,
            "plain_tps":(ids.len()-1) as f64/plain_s
        })
    );
    // Replay only the committed path from the same prompt, including a
    // partial group. This catches draft rollback errors even when a bad
    // proposal was masked by the target. Use full target logits here.
    let live = draft.live_bytes(cursor.pos)?;
    let mut retained = vec![0f32; 8192];
    mtp.hidden.read(&mut retained)?;
    cursor = rt.cache.restore(&prefix)?;
    draft.cache.restore(&draft_prefix)?;
    let mut h = last_hidden;
    for pair in ids.windows(2) {
        draft.step(&mut rt, cursor.pos, &pair[..1], &mut h, DraftOutput::Cache)?;
        ensure!(best(&rt.step(&pack, &mut cursor, pair[0], true, None)?) == pair[1]);
        rt.buffers(1)[0].read(&mut h)?;
        if cursor.pos.is_multiple_of(32) {
            guard()?;
        }
    }
    ensure!(
        draft.live_bytes(cursor.pos)? == live,
        "draft cache diverged"
    );
    ensure!(
        h.iter()
            .zip(&retained)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "committed residual diverged"
    );
    drop(expected);
    drop(prefix);
    // Check the shifts at a 128-row boundary, including a one-row tail.
    // Use independent, nonzero residuals to catch cross-row aliasing.
    let inputs = [760, 6511, 314, 198, chat::END]
        .into_iter()
        .cycle()
        .take(130)
        .collect::<Vec<_>>();
    let mut rows: Vec<_> = (0..131 * 8192)
        .map(|i| ((i * 37 % 709) as f32 - 354.) / 357.)
        .collect();
    draft.cache.mutable().clear()?;
    for (pos, token) in inputs.iter().enumerate() {
        draft.step(
            &mut rt,
            pos,
            std::slice::from_ref(token),
            &mut rows[pos * 8192..(pos + 1) * 8192],
            DraftOutput::Cache,
        )?;
    }
    let serial = draft.live_bytes(inputs.len())?;
    // The input for token zero is the preceding tile's final residual. Target
    // tiles of 32 rows then supply draft batches of 31, which keep the serial
    // dot order. A 129-row tile supplies a full 128-row batch. It takes the
    // prompt kernels, which round differently. Shifted rows exceed the limit.
    for (ends, exact) in [
        (&[0, 32, 64, 96, 128, 129, 130][..], true),
        (&[0, 129, 130], false),
    ] {
        let cache = &mtp.draft.cache;
        cache.mutable().clear()?;
        cache.kv[0]
            .part(0, inputs.len() * cache.values.row_bytes())
            .clear()?;
        cache.blocks().part(0, inputs.len() / 4 * 512).clear()?;
        rt.recall()?;
        mtp.hidden.upload(&rows[..8192])?;
        for range in ends.windows(2).map(|w| w[0]..w[1]) {
            rt.buffers(range.len())[0]
                .upload(&rows[(range.start + 1) * 8192..(range.end + 1) * 8192])?;
            mtp.prefill(&mut rt, range.start, &inputs[range], &guard)?;
        }
        mtp.hidden.read(&mut retained)?;
        ensure!(
            retained == rows[inputs.len() * 8192..],
            "final prompt residual diverged"
        );
        let batched = mtp.draft.live_bytes(inputs.len())?;
        if exact {
            ensure!(batched == serial, "draft prompt cache diverged");
        } else {
            // About twice the largest error measured on UD-IQ4_XS and UD-Q4_K_XL,
            // 0.021 for the KV rows. One wrong row of the 130 gives 0.14.
            const LIMIT: f64 = 0.04;
            let errors = cache_errors(&serial, &batched, inputs.len())?;
            eprintln!("draft prompt batch: pending, KV and index errors {errors:?}");
            ensure!(
                errors.iter().all(|&e| e < LIMIT),
                "draft prompt batch is off by {errors:?}"
            );
        }
    }
    let draft = &mtp.draft;
    // Same exact inputs to both draft graphs. A different projection
    // precision makes the residual/logit error a diagnostic.
    draft.cache.mutable().clear()?;
    let mut oracle = spud_reference::Mtp::q8();
    let mut hidden = vec![0f32; 8192];
    for (pos, &id) in prompt.iter().take(2).enumerate() {
        let (reference, logits) =
            oracle.step(&mut pack, &mut spud_reference::Scalar, id, &hidden)?;
        let actual = draft.step(&mut rt, pos, &[id], &mut hidden, DraftOutput::Logits)?;
        eprintln!(
            "draft row {pos} relative hidden {} logits {}, best {} vs {}",
            relative(&reference, &hidden),
            relative(&logits, &actual),
            best(&logits),
            best(&actual)
        );
        hidden = reference;
        guard()?;
    }
    check_commits(&mut rt, &pack, &mut mtp.versions, guard)
}
