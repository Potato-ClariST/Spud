//! Replay a frozen decode workload at fixed placement.
use super::*;

/// One load, one placement and one saved prompt. Charge every generated
/// interval to the measured mode. Validate IDs and state outside the timer.
#[test]
#[ignore = "requires gfx1201 and a verified same-prompt resident report"]
fn measure_plain_decode() -> Result<()> {
    use std::time::Instant;
    let baseline: serde_json::Value =
        serde_json::from_reader(File::open(env::var("SPUD_DECODE_REPORT")?)?)?;
    let tile = baseline["placement"]["reserve"]["prefill_tile"]
        .as_u64()
        .context("tile")?;
    let experts = baseline["placement"]["gpu_experts"]
        .as_u64()
        .context("experts")?;
    let ctx = baseline["ctx"].as_u64().context("capacity")?;
    let loan = env::var("SPUD_DECODE_RESIDENCY").unwrap_or_default();
    let elastic = !loan.is_empty();
    let adapt = loan == "adaptive";
    let score_trial = loan == "scores";
    let routes_path = env::var_os("SPUD_DECODE_ROUTES")
        .map(std::path::absolute)
        .transpose()?;
    if let Some(path) = &routes_path {
        ensure!(
            loan == "full",
            "capture requires prompt-only elastic placement"
        );
        ensure!(
            path.parent().is_some_and(|dir| dir.is_dir()) && !path.try_exists()?,
            "choose a new route file in an existing directory: {}",
            path.display()
        );
    }
    ensure!(
        !score_trial
            || baseline["prompt_tokens"]
                .as_u64()
                .is_some_and(|n| n >= 131072)
    );
    let routing = elastic || env::var("SPUD_DECODE_ROUTING").is_ok_and(|v| v == "1");
    let packed = env::var("SPUD_DECODE_PACKED_KV").is_ok_and(|v| v == "1");
    let rounds = env::var("SPUD_DECODE_ROUNDS")
        .unwrap_or_else(|_| "5".into())
        .parse::<usize>()?;
    ensure!(rounds >= 1);
    let mut limits = replay_limits("decode", ctx, experts, tile)?;
    restore_prompt(&mut limits, &baseline["placement"]["kernels"])?;
    limits.kernels.cpu_short_tiles = baseline["placement"]["kernels"]["cpu_short_tiles"] != false;
    limits.kernels.fused_decode = routing;
    limits.kernels.device_routing = routing;
    let pack = Model::open(&limits.model, false)?;
    let prompt = crate::tokenizer::encode(
        &pack.inventory.tokenizer,
        &fs::read_to_string(env::var("SPUD_DECODE_PROMPT")?)?,
    )?;
    let mut expected: Vec<u32> = serde_json::from_value(baseline["generated"].clone())?;
    let count = env::var("SPUD_DECODE_TOKENS")
        .unwrap_or_else(|_| expected.len().to_string())
        .parse()?;
    ensure!((2..=expected.len()).contains(&count));
    expected.truncate(count);
    ensure!(
        baseline["prompt_tokens"] == prompt.len()
            && baseline["speculation"] == "off"
            && baseline["kv_k"] == "q8"
            && baseline["kv_v"] == "q8"
            && baseline["threads"] == 8
            && baseline["placement"]["cpu_activations"] == "q8-k"
            && baseline["placement"]["kernels"]["rdna4"] == true
            && baseline["placement"]["kernels"]["stream_experts"] == true
            && baseline["placement"]["kernels"]["device_routing"] != true
            && ["fused_decode", "packed_kv", "wide_experts", "fp32_scan"]
                .into_iter()
                .all(|k| baseline["placement"]["kernels"][k] != true)
            && baseline["mapped_decode"] == true
            && baseline["timing"]["diagnostic"] == false
            && expected[..count - 1].iter().all(|&id| !chat::terminal(id))
            && !prompt.is_empty()
            && prompt.len() + count <= ctx as usize
    );
    let gpu = Gpu::open()?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let headroom = limits.host_headroom_mib << 20;
    // Count the promotion map and saved snapshots before loading the model.
    ensure!(
        hip::readings()?.host_free
            >= headroom
                + p.host_required
                + (256 << 20)
                + u64::from(elastic) * residency::HOST_RESERVE,
        "insufficient host memory for replay snapshots"
    );
    let mut rt = Runtime::load(gpu, &pack, &p, ctx as usize, threads)?;
    // Preserve the saved control's prompt path even for a one-token tail.
    let mut status = rt.routing.take();
    rt.gpu.policy.fused_decode = false;
    ensure!(rt.pinned.address().is_some() && rt.quantized && rt.tile as u64 == tile);
    let guard = || run::guard(&hip::readings()?, headroom);
    guard()?;
    let promote = baseline["promotion"]["requested"] == true;
    if elastic {
        ensure!(
            promote
                && matches!(
                    loan.as_str(),
                    "full" | "scratch" | "recent" | "frequency" | "adaptive" | "scores"
                )
        );
        rt.heat = Some(residency::Heat::new());
    }
    if promote {
        rt.track_experts()?;
    }
    let mut cursor = Cursor::START;
    let mut tiles = prompt.chunks(rt.tile).peekable();
    while let Some(tile) = tiles.next() {
        let next = tiles.peek().copied().unwrap_or_default();
        let logits = rt.chunk_with_next(
            &pack,
            &mut cursor,
            (tile, next),
            next.is_empty(),
            None,
            guard,
        )?;
        if next.is_empty() {
            ensure!(crate::best(&logits) == expected[0]);
        }
    }
    let raw = if elastic {
        rt.route_counts.clone()
    } else {
        None
    };
    let prompt_heat = rt.heat.take();
    let recent = prompt_heat.as_ref().map(residency::Heat::scores);
    if promote {
        ensure!(baseline["promotion"]["triples"] == rt.promote_experts()?);
    }
    ensure!(hip::readings()?.host_free >= headroom + (256 << 20));
    let prefix = rt.cache.checkpoint(cursor)?;
    let mut reference = [None, None];
    let mut active = false;
    let mut route_bins = [None; 2];
    for round in 0..=rounds {
        for step in 0..2 {
            let mode = (step + round) % 2;
            rt.gpu.policy.fused_decode = routing || mode == 1;
            rt.gpu.policy.packed_kv = packed;
            let device = routing && (elastic || mode == 1);
            let candidate = elastic && (adapt || score_trial || mode == 1);
            rt.gpu.policy.single_scores = score_trial && mode == 1;
            let adaptive = adapt && mode == 1;
            if device != rt.routing.is_some() {
                std::mem::swap(&mut status, &mut rt.routing);
            }
            if active != candidate {
                guard()?;
                rt.recall()?;
                rt.undo_promotions()?;
                let start = Instant::now();
                let scores = if candidate && loan != "frequency" {
                    &recent
                } else {
                    &raw
                };
                let counts = scores.as_ref().unwrap().clone();
                if candidate && loan != "recent" {
                    let budget = if loan == "scratch" {
                        rt.cache.ctx - prompt.len()
                    } else {
                        count
                    };
                    let (moved, copies) = rt.promote_elastic(&counts, prefix.cursor, budget)?;
                    eprintln!(
                        "promoted {moved}, copies {}, took {:.4}s",
                        serde_json::to_string(&copies)?,
                        start.elapsed().as_secs_f64()
                    );
                } else {
                    rt.route_counts = Some(counts);
                    rt.promote_experts()?;
                }
                active = candidate;
                guard()?;
            }
            if adapt {
                // Start both modes with the identical prompt-only loan.
                rt.recall()?;
                rt.lend(recent.as_ref().unwrap(), prefix.cursor.pos + count)?;
                rt.heat = prompt_heat.clone().filter(|_| adaptive);
                if let Some(heat) = &mut rt.heat {
                    heat.cap();
                }
            }
            rt.mapped_histogram.fill(0);
            let mut cursor = rt.cache.restore(&prefix)?;
            rt.gpu.sync()?;
            let mut times = Vec::with_capacity(count - 1);
            let capture = routes_path.as_ref().filter(|_| round == 0 && mode == 1);
            let mut routes = Vec::<[u8; 8]>::new();
            if capture.is_some() {
                // The single-row router writes logical IDs only while heat or
                // route counts are tracked. Never use this heat to update
                // placement.
                rt.heat = Some(residency::Heat::new());
                routes.reserve_exact((count - 1) * 40);
            }
            let mut tokens = vec![expected[0]];
            let before = rt.cpu_calls;
            let mut r = hip::readings()?;
            run::guard(&r, headroom)?;
            let mut free = r.host_free;
            let mut margin = r.dxgi_budget - r.dxgi_used;
            let mut prev = Instant::now();
            let mut refilled = 0;
            let mut refresh_s = 0.;
            for i in 1..count {
                if adaptive && i % 64 == 1 && i > 1 && count - i >= 16 {
                    let start = Instant::now();
                    let copies = rt.refresh_on(None, count - i)?;
                    refilled += copies.uploads();
                    refresh_s += start.elapsed().as_secs_f64();
                }
                let id = rt.greedy_step(&pack, &mut cursor, tokens[i - 1])?;
                if capture.is_some() {
                    // Status is coherent after the prediction readback. Record
                    // logical IDs only, before the next step reuses the page.
                    let status = rt.routing.as_mut().unwrap().0.bytes();
                    for row in &status.as_chunks::<12>().0[..40] {
                        routes.push(row[4..].try_into()?);
                    }
                }
                if !chat::terminal(id) {
                    std::hint::black_box(crate::tokenizer::piece(&pack.inventory.tokenizer, id)?);
                }
                tokens.push(id);
                let now = Instant::now();
                times.push((now - prev).as_secs_f64() * 1000.);
                prev = now;
                if chat::terminal(id) {
                    break;
                }
                if i % 128 == 0 {
                    r = hip::readings()?;
                    run::guard(&r, headroom)?;
                    free = free.min(r.host_free);
                    margin = margin.min(r.dxgi_budget - r.dxgi_used);
                }
            }
            r = hip::readings()?;
            run::guard(&r, headroom)?;
            free = free.min(r.host_free);
            margin = margin.min(r.dxgi_budget - r.dxgi_used);
            ensure!(
                device || tokens == expected,
                "greedy replay diverged at mode {mode} round {round}"
            );
            let state = rt.cache.checkpoint(cursor)?;
            ensure!(state.cursor.pos == prompt.len() + times.len());
            ensure!(
                state
                    .mutable
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|v| f32::from_ne_bytes(*v).is_finite()),
                "nonfinite restored state"
            );
            let calls = rt.cpu_calls - before;
            let histogram = rt.mapped_histogram;
            ensure!(
                route_bins[mode].get_or_insert(histogram) == &histogram,
                "mapped route histogram changed at mode {mode} round {round}"
            );
            if device {
                ensure!(calls == 0 && histogram.iter().sum::<usize>() == times.len() * 40);
            }
            // Intentional Q8_K -> Q8_1 changes can change the continuation.
            // Both residency policies run Q8_1. Compare their state and
            // IDs directly, while checking placement-dependent bins per mode.
            let saved = &mut reference[usize::from(device)];
            if let Some((bytes, hits, bins, ids)) = saved {
                ensure!(
                    *bytes == state.mutable
                        && *hits == calls
                        && (elastic || *bins == histogram)
                        && *ids == tokens,
                    "decode state, routes or tokens changed"
                );
            } else {
                *saved = Some((state.mutable, calls, histogram, tokens.clone()));
            }
            guard()?;
            if let Some(path) = capture {
                rt.heat = None;
                ensure!(tokens == expected && routes.len() == 40 * (count - 1));
                ensure!(
                    routes
                        .iter()
                        .all(|ids| ids.iter().enumerate().all(|(i, id)| !ids[..i].contains(id))),
                    "missing or duplicate expert IDs"
                );
                let misses: usize = histogram.iter().enumerate().map(|(i, n)| i * n).sum();
                let mut out = BufWriter::new(File::create_new(path)?);
                serde_json::to_writer(
                    &mut out,
                    &serde_json::json!({
                        "prompt": prompt.len(), "outputs": count, "ctx": ctx,
                        "experts": experts, "tile": tile, "gpu_bytes": p.gpu_required,
                        "scores": recent, "routes": routes, "misses": misses,
                        "replicas": rt.loan.as_ref().context("missing replicas")?.replica_count(),
                    }),
                )?;
                out.flush()?;
            }
            times.sort_by(f64::total_cmp);
            let latency = |p: usize| times[(p * times.len()).div_ceil(100) - 1];
            eprintln!(
                "decode {}",
                serde_json::json!({
                    "round":round,"mode":mode,"steps":times.len(),"cpu_calls":calls,
                    "single_scores": rt.gpu.policy.single_scores, "adaptive": adaptive, "refilled": refilled, "refresh_s": refresh_s,
                    "device":device, "residency":candidate,"packed_kv":packed, "histogram":histogram, "matches":tokens == expected,
                    "stopped":tokens.last().copied().is_some_and(chat::terminal),
                    "tokens_s":1000.*times.len() as f64/times.iter().sum::<f64>(),
                    "p50":latency(50),"p95":latency(95),"p99":latency(99),
                    "free_host":free,"dxgi_margin":margin
                })
            );
            // Repeat only pure projections that overwrite their own output.
            // This estimates incremental cost under live dependencies, without
            // a fence per launch. The repeated reads may hit cache.
            if round == rounds && mode == 0 && env::var_os("SPUD_DECODE_COSTS").is_some() {
                ensure!(candidate && !adaptive && packed);
                let groups: &[&'static [&'static str]] = &[
                    &[],
                    &["loan_gu", "loan_down"],
                    &["gqa8_packed", "merge_splits"],
                    &["index_scores"],
                ];
                for sweep in 0..4 {
                    for j in 0..groups.len() {
                        let group = groups[(j + sweep) % groups.len()];
                        let mut cursor = rt.cache.restore(&prefix)?;
                        rt.mapped_histogram.fill(0);
                        rt.gpu.diagnostics.repeat = group;
                        rt.gpu.sync()?;
                        let steps = (tokens.len() - 1).min(128);
                        let start = Instant::now();
                        for pair in tokens.windows(2).take(steps) {
                            ensure!(rt.greedy_step(&pack, &mut cursor, pair[0])? == pair[1]);
                        }
                        let ms = start.elapsed().as_secs_f64() * 1000. / steps as f64;
                        rt.gpu.diagnostics.repeat = &[];
                        guard()?;
                        eprintln!(
                            "cost {}",
                            serde_json::json!({
                                "sweep":sweep, "repeat":group, "steps":steps,
                                "extra":3, "ms":ms, "histogram":rt.mapped_histogram
                            })
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
