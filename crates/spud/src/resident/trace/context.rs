//! Stress checkpoint and replay at full context.
use super::*;

/// Replay the last prompt tile and 512 predictions on a live 256K allocation.
/// Consume the last prediction too, completing the final four-token group.
/// Use short prompts in development. Only the full probe reaches all KV rows.
#[test]
#[ignore = "requires native gfx1201, verified pack and Measure-Long results"]
fn sustained_context() -> Result<()> {
    use std::time::{Duration, Instant};
    let folder = PathBuf::from(env::var("SPUD_SOAK_DIR")?);
    let seconds = env::var("SPUD_SOAK_SECONDS")
        .unwrap_or_else(|_| "60".into())
        .parse::<u64>()?;
    let baseline: serde_json::Value =
        serde_json::from_reader(File::open(folder.join("resident.json"))?)?;
    let tile = baseline["placement"]["reserve"]["prefill_tile"]
        .as_u64()
        .context("missing prefill tile")?;
    ensure!(
        matches!(tile, 2048 | 4096 | 8192) && tile <= plan::MAX_TILE,
        "unsupported replay tile"
    );
    let mut limits = replay_limits("soak", 262144, 3270, tile)?;
    let kernels = &baseline["placement"]["kernels"];
    ensure!(
        baseline["ctx"] == 262144
            && baseline["kv_k"] == "q8"
            && baseline["kv_v"] == "q8"
            && baseline["threads"] == 8
            && baseline["placement"]["cpu_activations"] == "q8-k"
            && kernels["rdna4"] == true
            && kernels["stream_experts"] == true
            && kernels["device_routing"] != true
            && kernels["fused_decode"] != true
            && baseline["promotion"]["elastic"] != true
            && baseline["mtp"].is_null(),
        "expected a streamed Q8/Q8 plain control with CPU overflow"
    );
    limits.kernels.packed_kv = kernels["packed_kv"] == true;
    limits.kernels.wide_experts = kernels["wide_experts"] == true;
    limits.kernels.fp32_scan = kernels["fp32_scan"] == true;
    restore_prompt(&mut limits, kernels)?;
    let pack = Model::open(&limits.model, false)?;
    let prompt = crate::tokenizer::encode(
        &pack.inventory.tokenizer,
        &fs::read_to_string(folder.join("prompt.txt"))?,
    )?;
    let expected: Vec<u32> = serde_json::from_value(baseline["generated"].clone())?;
    ensure!(
        matches!(prompt.len(), 8192 | 32768 | 131072 | 261632)
            && baseline["prompt_tokens"] == prompt.len()
            && baseline["placement"]["gpu_experts"] == 3270
            && baseline["mapped_decode"] == true
            && expected.len() == 512
            && baseline["text"]
                .as_str()
                .is_some_and(|s| s.trim_start().starts_with("Marigold"))
    );
    let gpu = Gpu::open()?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let headroom = limits.host_headroom_mib << 20;
    // Saved prefix, reference state, comparison snapshot and token buffers.
    ensure!(hip::readings()?.host_free >= headroom + p.host_required + (256 << 20));
    let mut rt = Runtime::load(gpu, &pack, &p, limits.ctx as usize, threads)?;
    ensure!(rt.pinned.address().is_some() && rt.quantized && rt.tile as u64 == tile);
    let promote = baseline["promotion"]["requested"] == true;
    if promote {
        rt.track_experts()?;
    }
    let mut results = File::create(folder.join("soak.jsonl"))?;
    let mut cursor = Cursor::START;
    // Stop lookahead at the checkpoint. Every replay, including the first,
    // starts with an idle reader and charges the tail's reads to that cycle.
    let (warmup, tail) = prompt.split_at((prompt.len() - 1) / rt.tile * rt.tile);
    eprintln!(
        "Warming {} tokens on PID {}",
        warmup.len(),
        std::process::id()
    );
    let mut tiles = warmup.chunks(rt.tile).peekable();
    while let Some(tile) = tiles.next() {
        let next = tiles.peek().copied().unwrap_or_default();
        rt.chunk_with_next(&pack, &mut cursor, (tile, next), false, None, || Ok(()))?;
        run::guard(&hip::readings()?, headroom)?;
    }
    let prefix = rt.cache.checkpoint(cursor)?;
    ensure!(cursor.pos == warmup.len() && tail.len() >= 128);
    let mut reference = None;
    let start = Instant::now();
    let mut cycle = 0;
    while cycle < 2 || start.elapsed() < Duration::from_secs(seconds) {
        let mut peak_dxgi = 0;
        let mut dxgi_margin = u64::MAX;
        let mut free = u64::MAX;
        let mut sample = || -> Result<()> {
            let r = hip::readings()?;
            run::guard(&r, headroom)?;
            peak_dxgi = peak_dxgi.max(r.dxgi_used);
            dxgi_margin = dxgi_margin.min(r.dxgi_budget - r.dxgi_used);
            free = free.min(r.host_free);
            Ok(())
        };
        let begin = Instant::now();
        let ple_start = rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .reader()
            .wait_ns;
        cursor = rt.cache.restore(&prefix)?;
        let mut logits = rt.chunk(&pack, &mut cursor, tail, true, None, &mut sample)?;
        // The first pass changes placement once. Subsequent replays use the
        // new slots through the streamed GPU tail and mixed CPU/GPU decode.
        if promote && cycle == 0 {
            let moved = rt.promote_experts()?;
            ensure!(moved > 0 && baseline["promotion"]["triples"] == moved);
        }
        let mut waits = Vec::with_capacity(512);
        for (i, &token) in expected.iter().enumerate() {
            ensure!(
                crate::best(&logits) == token,
                "cycle {cycle}, prediction {i} diverged"
            );
            let tick = Instant::now();
            logits = rt.step(&pack, &mut cursor, token, i + 1 < expected.len(), None)?;
            waits.push(tick.elapsed().as_secs_f64() * 1000.);
            if i % 32 == 0 {
                sample()?;
            }
        }
        let snapshot = rt.cache.checkpoint(cursor)?;
        ensure!(cursor.pos == prompt.len() + expected.len() && cursor.pos <= rt.cache.ctx);
        ensure!(
            snapshot
                .mutable
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&b| f32::from_le_bytes(b).is_finite())
        );
        if let Some(saved) = &reference {
            ensure!(
                saved == &snapshot.mutable,
                "cycle {cycle} final state diverged"
            );
        } else {
            reference = Some(snapshot.mutable);
        }
        sample()?;
        waits.sort_by(f64::total_cmp);
        cycle += 1;
        let memory = hip::readings()?;
        let ple = rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .reader();
        let report = serde_json::json!({
            "cycle":cycle, "seconds":start.elapsed().as_secs_f64(), "cycle_s":begin.elapsed().as_secs_f64(),
            "predictions":expected.len(), "filled":cursor.pos, "gpu_bytes":rt.gpu.bytes,
            "promotion":promote, "kernels":limits.kernels, "tile":tile,
            "peak_dxgi":peak_dxgi, "min_dxgi_margin":dxgi_margin, "min_host_free":free,
            "peak_working_set":memory.peak_working_set, "private_bytes":memory.private_bytes,
            "ple_reads":ple.reads, "ple_wait_ns":ple.wait_ns - ple_start,
            "step_p95_ms":waits[486], "max_step_ms":waits[511],
        });
        writeln!(results, "{report}")?;
        eprintln!("{report}");
    }
    Ok(())
}
