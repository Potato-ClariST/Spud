//! Teacher-forced loss, coding and retrieval checks.
use super::*;
use crate::resident::weights::quant::Hc;

fn loss(logits: &[f32], target: u32) -> f64 {
    let max = f64::from(logits[crate::best(logits) as usize]);
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    sum.ln() + max - f64::from(logits[target as usize])
}

// Keep the production tile, including routing, streaming and scan arithmetic.
// Each row predicts the next ID. Reuse the one-row output head so the test
// never needs a tile of vocabulary logits. Check its last row against the
// prediction actually returned by chunk().
fn prefill_loss(rt: &mut Runtime, pack: &Model, ids: &[u32]) -> Result<f64> {
    score_rows(rt, pack, ids, None, |_, _| {})
}

pub(super) fn score_rows(
    rt: &mut Runtime,
    pack: &Model,
    ids: &[u32],
    tap: Option<&mut dyn FnMut(usize, Span) -> Result<()>>,
    observe: impl FnMut(f64, &[f32]),
) -> Result<f64> {
    rt.cache.mutable().clear()?;
    score_after(rt, pack, Cursor::START, ids, tap, observe)
}

// Score one tile after whatever prefix the cache already holds.
fn score_after(
    rt: &mut Runtime,
    pack: &Model,
    mut cursor: Cursor,
    ids: &[u32],
    tap: Option<&mut dyn FnMut(usize, Span) -> Result<()>>,
    mut observe: impl FnMut(f64, &[f32]),
) -> Result<f64> {
    let n = ids.len() - 1;
    ensure!((1..=rt.tile).contains(&n));
    let before = rt.stream.as_ref().map(|s| s.pairs);
    let last = rt.chunk(pack, &mut cursor, &ids[..n], true, tap, || Ok(()))?;
    if let (Some(before), Some(stream)) = (before, rt.stream.as_ref())
        && plan::stage_tile(n as u64, rt.gpu.policy.cpu_short_tiles, false)
    {
        ensure!(stream.pairs > before, "no overflow pairs exercised");
    }
    // The first n * 8192 floats are still the final residual streams.
    let s = rt.scratch;
    let work = s.floats(n * 8192 + 4096, VOCAB as usize);
    let mut logits = vec![0f32; VOCAB as usize];
    let mut nll = 0.;
    for (row, &target) in ids[1..].iter().enumerate() {
        let op = Ops {
            gpu: &rt.gpu,
            layer: &rt.weights.global,
            streams: s.floats(row * 8192, 8192),
            code: s.floats(n * 8192, 260),
            input: s.floats(n * 8192 + 512, 2048),
            output: s.part(0, 0),
            work,
            pos: 0,
            n: 1,
        };
        op.read(Hc::Output)?;
        op.layer.mv(op.gpu, "output.weight", op.input, work)?;
        work.read(&mut logits)?;
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "nonfinite prefill logits"
        );
        let value = loss(&logits, target);
        observe(value, &logits);
        nll += value;
    }
    ensure!(
        logits
            .iter()
            .zip(last)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "prefill head mismatch"
    );
    ensure!(nll.is_finite());
    Ok(nll)
}

// Teacher-forced loss on the last 8K rows of long held-out text, with exact
// and FP16 WMMA index scores. The short quality panels never reach a sparse
// row. Each mode prefills its own prefix, so earlier selection changes count.
#[test]
#[ignore = "requires native gfx1201, the verified pack and SPUD_LONG_TEXT"]
fn long_index_loss() -> Result<()> {
    let tokens: usize = env::var("SPUD_LONG_TOKENS").map_or(Ok(65536), |v| v.parse())?;
    let mut limits = replay_limits("long", 262144, 1800, 8192)?;
    limits.kernels.gpu_prompt_groups = true;
    limits.kernels.packed_kv = true;
    limits.kernels.wide_experts = true;
    limits.kernels.stage_16 = true;
    let pack = Model::open(&limits.model, false)?;
    let tokenizer = crate::tokenizer::Tokenizer::new(&pack.inventory.tokenizer)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &p, limits.ctx as usize, threads)?;
    let tile = rt.tile;
    ensure!(tokens.is_multiple_of(tile) && tokens > tile);
    for path in env::var("SPUD_LONG_TEXT")?.split(';') {
        let mut ids = vec![];
        let text = fs::read_to_string(path)?;
        tokenizer.append(
            &text.trim_start_matches('\u{feff}').replace("\r\n", "\n"),
            &mut ids,
        );
        ensure!(ids.len() > tokens, "{path} holds only {} tokens", ids.len());
        let (prefix, tail) = ids[..=tokens].split_at(tokens - tile);
        for wmma in [false, true] {
            rt.gpu.policy.wmma_scores = wmma;
            rt.cache.mutable().clear()?;
            let mut cursor = Cursor::START;
            let mut tiles = prefix.chunks(tile).peekable();
            while let Some(t) = tiles.next() {
                let next = tiles.peek().copied().unwrap_or_default();
                rt.chunk_with_next(&pack, &mut cursor, (t, next), false, None, || Ok(()))?;
            }
            let (mut row, mut hits) = (0, 0);
            let nll = score_after(&mut rt, &pack, cursor, tail, None, |_, logits| {
                row += 1;
                hits += usize::from(crate::best(logits) == tail[row]);
            })?;
            run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
            println!(
                "{}",
                serde_json::json!({"text": path, "tokens": tokens, "scored": tile,
                    "wmma_scores": wmma, "nll": nll, "ppl": (nll / tile as f64).exp(),
                    "greedy_hits": hits, "gpu_experts": p.gpu_experts})
            );
        }
    }
    Ok(())
}

// Teacher-forced loss when every prompt tile is short. The nonresident
// experts of each tile run on the GPU with Q8_1 activations, or on the CPU
// with Q8_K or FP32 activations. All modes share one runtime and placement.
#[test]
#[ignore = "requires native gfx1201, the verified pack and SPUD_SHORT_TEXT"]
fn short_tile_loss() -> Result<()> {
    let tokens: usize = env::var("SPUD_SHORT_TOKENS").map_or(Ok(4096), |v| v.parse())?;
    let experts: u64 = env::var("SPUD_SHORT_EXPERTS").map_or(Ok(2700), |v| v.parse())?;
    let mut limits = replay_limits("short", 8192, experts, 4096)?;
    limits.kernels.packed_kv = true;
    let pack = Model::open(&limits.model, false)?;
    let tokenizer = crate::tokenizer::Tokenizer::new(&pack.inventory.tokenizer)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &p, limits.ctx as usize, threads)?;
    for path in env::var("SPUD_SHORT_TEXT")?.split(';') {
        let mut ids = vec![];
        let text = fs::read_to_string(path)?;
        tokenizer.append(
            &text.trim_start_matches('\u{feff}').replace("\r\n", "\n"),
            &mut ids,
        );
        ensure!(ids.len() > tokens, "{path} holds only {} tokens", ids.len());
        let ids = &ids[..=tokens];
        for rows in [16, 64] {
            ensure!(tokens.is_multiple_of(rows));
            for (mode, cpu, quantized) in [
                ("gpu-q8_1", false, true),
                ("cpu-q8_k", true, true),
                ("cpu-fp32", true, false),
            ] {
                rt.gpu.policy.cpu_short_tiles = cpu;
                rt.quantized = quantized;
                rt.cache.mutable().clear()?;
                let mut cursor = Cursor::START;
                let (mut nll, mut hits) = (0., 0);
                for start in (0..tokens).step_by(rows) {
                    let tile = &ids[start..=start + rows];
                    let mut row = 0;
                    nll += score_after(&mut rt, &pack, cursor, tile, None, |_, logits| {
                        row += 1;
                        hits += usize::from(crate::best(logits) == tile[row]);
                    })?;
                    for &id in &tile[..rows] {
                        cursor.consume(id);
                    }
                }
                run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
                println!(
                    "{}",
                    serde_json::json!({"text": path, "tokens": tokens, "rows": rows, "mode": mode,
                        "nll": nll, "ppl": (nll / tokens as f64).exp(), "greedy_hits": hits,
                        "gpu_experts": p.gpu_experts})
                );
            }
        }
    }
    Ok(())
}

// Cross the two attention reductions with both recurrence implementations
// on exactly the same weights, placement, token IDs and 256-row tile.
#[test]
#[ignore = "requires native gfx1201 and the verified UD-IQ4_XS SPUD_TEST_MODEL"]
fn rust_attention_controls() -> Result<()> {
    let mut limits = replay_limits("rust", 262144, 3270, 4096)?;
    limits.kernels.gpu_prompt_groups = true;
    limits.kernels.packed_kv = true;
    let pack = Model::open(&limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &p, limits.ctx as usize, threads)?;
    ensure!(rt.cache.values == plan::KvValue::Q8 && rt.quantized && rt.gpu.policy.scan);
    for line in include_str!("../../../../../tests/fixtures/phase-e-rust.txt").lines() {
        let mut fields = line.split_whitespace();
        let name = fields.next().context("missing window")?;
        ensure!(fields.next() == Some("0") && fields.next() == Some("257"));
        let ids = fields
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(ids.len() == 257 && ids.iter().all(|&x| u64::from(x) < VOCAB));
        for scan in [true, false] {
            rt.gpu.policy.scan = scan;
            for scalar in [false, true] {
                rt.gpu.policy.scalar_attention = scalar;
                let nll = prefill_loss(&mut rt, &pack, &ids)?;
                run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
                println!("Rust {name} scan={scan} scalar={scalar} nll={nll:.10}");
            }
        }
    }
    Ok(())
}

// Same 256 next-token targets per window for all three UD packs.
// The draft is deliberately absent: measure the target distribution.
#[test]
#[ignore = "requires native gfx1201 and an unchanged verified SPUD_TEST_MODEL"]
fn xl_target_loss() -> Result<()> {
    let mut limits = replay_limits("xl", 65536, 0, 2048)?;
    limits.gpu_experts = None;
    limits.kernels.gpu_prompt_groups = true;
    limits.kernels.packed_kv = true;
    limits.kernels.fused_decode = true;
    limits.kernels.device_routing = true;
    let pack = Model::open(&limits.model, false)?;
    let gpu = Gpu::open()?;
    let (placement, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &placement, limits.ctx as usize, threads)?;
    let tokenizer = crate::tokenizer::Tokenizer::new(&pack.inventory.tokenizer)?;
    let mut total = 0.;
    for (name, source, offset) in [
        (
            "attention",
            include_str!("../../../../spud-reference/src/attention.rs"),
            512,
        ),
        (
            "lib",
            include_str!("../../../../spud-reference/src/lib.rs"),
            512,
        ),
        (
            "quant",
            include_str!("../../../../spud-reference/src/quant.rs"),
            512,
        ),
        (
            "prose",
            include_str!("../../../../../tests/fixtures/prose-5ada87c.txt"),
            256,
        ),
        (
            "python",
            include_str!("../../../../../tests/check_pack.py"),
            256,
        ),
        (
            "powershell",
            include_str!("../../../../../tests/fixtures/optimizer-5ada87c.txt"),
            512,
        ),
    ] {
        let mut ids = vec![];
        tokenizer.append(
            &source.trim_start_matches('\u{feff}').replace("\r\n", "\n"),
            &mut ids,
        );
        let tokens = &ids[offset..offset + 257];
        let nll = prefill_loss(&mut rt, &pack, tokens)?;
        run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
        total += nll;
        println!("XL {name} nll={nll:.8} ppl={:.5}", (nll / 256.).exp());
    }
    println!("XL pooled ppl={:.5}", (total / 1536.).exp());
    Ok(())
}

// One process per precision so Windows peak counters are comparable.
#[test]
#[ignore = "requires the S8 quality fixtures, UD pack and native gfx1201"]
fn s8_quality() -> Result<()> {
    use std::time::Instant;
    let base = PathBuf::from(env::var("SPUD_QUALITY_DIR")?);
    let mode = env::var("SPUD_QUALITY_MODE")?;
    let mut limits = Fixture::try_parse_from([
        "quality",
        "--model",
        &env::var("SPUD_TEST_MODEL")?,
        "--ctx",
        "8192",
        "--gpu-mib",
        "12288",
        "--gpu-experts",
        "5800",
        "--threads",
        "8",
        "--cpu-activations",
        &mode,
    ])?
    .limits;
    // Keep the parsed page-scoring default in the wide RDNA4 runs.
    // Kernels::default() alone selects a different path than resident.
    let wmma_scores = limits.kernels.wmma_scores;
    limits.kernels = plan::Kernels::default();
    let variant = env::var("SPUD_QUALITY_GPU").ok();
    let wide = matches!(
        variant.as_deref(),
        Some(
            "wide"
                | "wide-serial"
                | "wide-groups"
                | "wide-groups-serial"
                | "wide-softmax"
                | "wide-softmax-serial"
        )
    );
    if let Ok(format) = env::var("SPUD_QUALITY_KV_V") {
        ensure!(wide || variant.as_deref() == Some("device"));
        limits.kernels.kv_v = match format.as_str() {
            "q4" => plan::KvValue::Q4,
            "q8" => plan::KvValue::Q8,
            "nvfp4" => plan::KvValue::Nvfp4,
            _ => anyhow::bail!("unknown value format"),
        };
        limits.kv_k = limits.kernels.kv_v.key().into();
        limits.kernels.packed_kv = true;
    }
    let promote = wide || variant.as_deref() == Some("promote");
    if let Some(variant) = variant {
        ensure!(
            wide || matches!(
                variant.as_str(),
                "rdna4" | "stream" | "serial" | "long" | "promote" | "device"
            )
        );
        limits.kernels.rdna4 = true;
        // These variants differ in schedules of the Q8 kernels. The FP16 ones
        // always normalize routes on the GPU, which some of them compare.
        limits.kernels.q8_prompt = true;
        limits.kernels.wmma_scores = wide && wmma_scores;
        limits.kernels.stream_experts = variant != "rdna4";
        limits.kernels.fp32_scan = variant == "serial" || variant.ends_with("-serial");
        limits.kernels.gpu_prompt_softmax = variant.starts_with("wide-softmax");
        limits.kernels.gpu_prompt_groups =
            limits.kernels.gpu_prompt_softmax || variant.starts_with("wide-groups");
        limits.kernels.device_routing = variant == "device";
        limits.kernels.fused_decode = variant == "device";
        if variant == "long" || promote {
            limits.ctx = 262144;
            limits.gpu_experts = Some(3270);
            limits.prefill_chunk = if wide { 4096 } else { 2048 };
        }
    }
    let pack = Model::open(&limits.model, true)?;
    let gpu = Gpu::open()?;
    let (placement, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &placement, limits.ctx as usize, threads)?;
    let mut report = File::create(base.join(format!("{mode}.jsonl")))?;
    let mut state = vec![0f32; rt.cache.mutable().size() / 4];
    for line in fs::read_to_string(base.join("cases.txt"))?.lines() {
        let mut fields = line.split_whitespace();
        let name = fields.next().context("missing case")?;
        let generate: usize = fields
            .next()
            .context("missing generation length")?
            .parse()?;
        let n: usize = fields.next().context("missing input length")?.parse()?;
        let ids = fields
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            n == ids.len()
                && n >= 2
                && generate <= rt.cache.ctx.saturating_sub(n)
                && n <= rt.cache.ctx
                && ids.iter().all(|&x| u64::from(x) < VOCAB)
        );
        let mut cursor = Cursor::START;
        rt.cache.mutable().clear()?;
        rt.gpu.sync()?;
        let mut peak_dxgi = 0;
        let mut sample = || -> Result<()> {
            let r = hip::readings()?;
            run::guard(&r, limits.host_headroom_mib << 20)?;
            peak_dxgi = peak_dxgi.max(r.dxgi_used);
            Ok(())
        };
        sample()?;
        let mut nll = 0f64;
        let mut ttft = 0.;
        let mut generated = Vec::new();
        let mut promoted = 0;
        if promote {
            rt.track_experts()?;
        }
        let start = Instant::now();
        if generate == 0 {
            for pair in ids.windows(2) {
                let l = rt.step(&pack, &mut cursor, pair[0], true, None)?;
                nll += loss(&l, pair[1]);
                // Keep scoring the same targets. Only the first half of
                // each teacher-forced window may influence the assignment.
                if promote && cursor.pos == n / 2 {
                    promoted = rt.promote_experts()?;
                }
                if cursor.pos.is_multiple_of(32) {
                    sample()?;
                }
            }
        } else {
            let mut logits = vec![];
            let mut tiles = ids.chunks(rt.tile).peekable();
            while let Some(tile) = tiles.next() {
                let ahead = tiles.peek().copied().unwrap_or_default();
                logits = rt.chunk_with_next(
                    &pack,
                    &mut cursor,
                    (tile, ahead),
                    ahead.is_empty(),
                    None,
                    || Ok(()),
                )?;
                sample()?;
            }
            if promote {
                promoted = rt.promote_experts()?;
            }
            for i in 0..generate {
                let id = crate::best(&logits);
                generated.push(id);
                if i == 0 {
                    ttft = start.elapsed().as_secs_f64();
                }
                if i + 1 == generate || chat::terminal(id) {
                    break;
                }
                logits = rt.step(&pack, &mut cursor, id, true, None)?;
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        sample()?;
        rt.cache.mutable().read(&mut state)?;
        ensure!(
            nll.is_finite() && state.iter().all(|x| x.is_finite()),
            "nonfinite loss or state in {name}"
        );
        if promote {
            ensure!(promoted > 0);
            rt.undo_promotions()?;
        }
        let prefill_nll = if generate == 0 && placement.kernels.rdna4 {
            let value = prefill_loss(&mut rt, &pack, &ids)?;
            sample()?;
            rt.cache.mutable().read(&mut state)?;
            ensure!(
                state.iter().all(|x| x.is_finite()),
                "nonfinite prefill state in {name}"
            );
            Some(value)
        } else {
            None
        };
        let r = hip::readings()?;
        writeln!(
            report,
            "{}",
            serde_json::json!({
                "name":name,"tokens":n,"nll":nll,"prefill_nll":prefill_nll,"seconds":seconds,"ttft":ttft,
                "generated":generated,"peak_dxgi_sampled":peak_dxgi,"peak_working_set":r.peak_working_set,
                "gpu_bytes":rt.gpu.bytes,"cpu_activations":placement.cpu_activations,"kernels":placement.kernels,
                "ctx":rt.cache.ctx,"prefill_tile":rt.tile,"gpu_experts":placement.gpu_experts,
                "mapped_decode":rt.pinned.address().is_some(),"promoted":promoted
            })
        )?;
        eprintln!("{mode} {name} {seconds:.3}s");
    }
    Ok(())
}

// Paired per-token loss of the previous and the matrix-unit prompt kernels on
// one runtime and placement. The controls keep the previous kernels and halve
// the tile or take FP32 recurrence updates, changes that serving accepts.
// SPUD_MODES selects some of the modes.
/// The texts of `SPUD_TEXTS` with the names of their output files. Windows
/// ignores case in names, and only for ASCII is that the same rule as in Rust.
pub(in crate::resident) fn scored_texts() -> Result<Vec<(String, String)>> {
    named(&env::var("SPUD_TEXTS")?)
}
fn named(paths: &str) -> Result<Vec<(String, String)>> {
    let mut seen = std::collections::BTreeSet::new();
    let name = |path: &str| -> Result<(String, String)> {
        let stem = std::path::Path::new(path).file_stem();
        let stem = stem.and_then(|s| s.to_str()).context("unnamed text")?;
        ensure!(stem.is_ascii(), "text names must be ASCII");
        ensure!(
            seen.insert(stem.to_ascii_uppercase()),
            "two texts share the file name {stem}"
        );
        Ok((stem.into(), path.into()))
    };
    paths.split(';').map(name).collect()
}

#[test]
fn scored_texts_never_share_an_output() {
    let names = |paths| named(paths).map(|v| v.into_iter().map(|(n, _)| n).collect::<Vec<_>>());
    assert_eq!(names("a/lib.rs;b/main.rs").unwrap(), ["lib", "main"]);
    for bad in [
        "a/lib.rs;b/lib.rs",
        "a/lib.rs;b/LIB.txt",
        "a/\u{e9}.rs",
        "",
        "a/x.rs;",
    ] {
        assert!(names(bad).is_err(), "{bad}");
    }
}

#[test]
#[ignore = "requires native gfx1201, the verified pack and SPUD_TEXTS"]
fn projection_loss() -> Result<()> {
    use rayon::prelude::*;
    let experts: u64 = env::var("SPUD_EXPERTS")?.parse()?;
    let out = PathBuf::from(env::var("SPUD_OUT")?);
    let modes = env::var("SPUD_MODES");
    // FP32 activations and sums everywhere, for packs without other kernels.
    let exact = modes.as_deref() == Ok("exact");
    let mixed = |m: &String| !exact && m.split(';').any(|m| m == "exact");
    ensure!(!modes.as_ref().is_ok_and(mixed), "exact needs its own run");
    let texts = scored_texts()?;
    let mut limits = replay_limits("units", 262144, experts, if exact { 512 } else { 8192 })?;
    if exact {
        limits.kernels = plan::Kernels::default();
        limits.cpu_activations = plan::CpuActivations::Fp32;
    } else {
        limits.kernels.gpu_prompt_groups = true;
        limits.kernels.packed_kv = true;
        limits.kernels.wide_experts = true;
        limits.kernels.stage_16 = true;
        limits.kernels.wmma_scores = true;
    }
    let pack = Model::open(&limits.model, false)?;
    let tokenizer = crate::tokenizer::Tokenizer::new(&pack.inventory.tokenizer)?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(Gpu::open()?, &pack, &p, limits.ctx as usize, threads)?;
    for (name, path) in &texts {
        let mut ids = vec![];
        tokenizer.append(&fs::read_to_string(path)?, &mut ids);
        let tokens = if name.starts_with("long") {
            65536
        } else {
            8192
        };
        ensure!(ids.len() > tokens, "{path} holds only {} tokens", ids.len());
        let (prefix, tail) = ids[..=tokens].split_at(tokens - 8192);
        let controls = env::var("SPUD_CONTROLS").unwrap_or_default();
        let mut measured = 0;
        for (mode, on, size) in [
            ("fp32", false, 8192),
            ("units", true, 8192),
            // Tile lengths of real requests, which start at any position.
            ("fp32-odd", false, 0),
            ("units-odd", true, 0),
            ("fp32-4k", false, 4096),
            ("serial", false, 8192),
            ("exact", false, 512),
        ] {
            let wanted = match mode {
                "fp32-4k" => name.starts_with("long"),
                "exact" => exact,
                "serial" => controls.split(';').any(|c| c == name),
                _ => true,
            };
            if !wanted
                || modes
                    .as_ref()
                    .is_ok_and(|m| !m.split(';').any(|m| m == mode))
            {
                continue;
            }
            // FP32 state updates instead of the FP16 operands of the default scan.
            rt.gpu.policy.scan = mode != "serial" && !exact;
            rt.gpu.policy.prompt16 = on;
            rt.cache.mutable().clear()?;
            let mut cursor = Cursor::START;
            let mut lengths = [2874usize, 1037, 4463, 131, 6001, 8191].into_iter().cycle();
            let mut cut = |mut left: usize| {
                let mut sizes = vec![];
                while left > 0 {
                    let next = if size > 0 {
                        size
                    } else {
                        lengths.next().unwrap()
                    };
                    sizes.push(next.min(left));
                    left -= next.min(left);
                }
                sizes
            };
            let mut rest = prefix;
            let mut tiles = cut(prefix.len())
                .into_iter()
                .map(|n| rest.split_off(..n).unwrap())
                .peekable();
            while let Some(t) = tiles.next() {
                let next = tiles.peek().copied().unwrap_or_default();
                rt.chunk_with_next(&pack, &mut cursor, (t, next), false, None, || Ok(()))?;
            }
            let mut rows: Vec<u8> = Vec::with_capacity(8192 * 8);
            let mut start = 0;
            for size in cut(8192) {
                let tile = &tail[start..=start + size];
                start += size;
                score_logits(&mut rt, &pack, cursor, tile, |row, logits| {
                    let best = crate::best(logits);
                    let max = f64::from(logits[best as usize]);
                    let sum: f64 = logits
                        .par_chunks(16384)
                        .map(|v| v.iter().map(|&x| (f64::from(x) - max).exp()).sum::<f64>())
                        .sum();
                    let nll = sum.ln() + max - f64::from(logits[tile[row + 1] as usize]);
                    rows.extend_from_slice(&(nll as f32).to_le_bytes());
                    rows.extend_from_slice(&best.to_le_bytes());
                })?;
                for &id in &tile[..size] {
                    cursor.consume(id);
                }
            }
            run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
            fs::write(out.join(format!("{name}.{mode}.bin")), &rows)?;
            let nll: f64 = rows
                .as_chunks::<8>()
                .0
                .iter()
                .map(|r| f64::from(f32::from_le_bytes(r[..4].try_into().unwrap())))
                .sum();
            println!("{name} {mode} ppl {:.5}", (nll / 8192.).exp());
            measured += 1;
        }
        ensure!(measured > 0, "no selected mode applies to {name}");
    }
    Ok(())
}

fn score_logits(
    rt: &mut Runtime,
    pack: &Model,
    mut cursor: Cursor,
    ids: &[u32],
    mut observe: impl FnMut(usize, &[f32]),
) -> Result<()> {
    let n = ids.len() - 1;
    rt.chunk(pack, &mut cursor, &ids[..n], true, None, || Ok(()))?;
    let s = rt.scratch;
    let work = s.floats(n * 8192 + 4096, VOCAB as usize);
    let mut logits = vec![0f32; VOCAB as usize];
    for row in 0..n {
        let op = Ops {
            gpu: &rt.gpu,
            layer: &rt.weights.global,
            streams: s.floats(row * 8192, 8192),
            code: s.floats(n * 8192, 260),
            input: s.floats(n * 8192 + 512, 2048),
            output: s.part(0, 0),
            work,
            pos: 0,
            n: 1,
        };
        op.read(Hc::Output)?;
        op.layer.mv(op.gpu, "output.weight", op.input, work)?;
        work.read(&mut logits)?;
        ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite logits");
        observe(row, &logits);
    }
    Ok(())
}
