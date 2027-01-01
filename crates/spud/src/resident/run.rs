use super::*;
use crate::{best, relative, tokenizer};
use serde_json::json;
use spud_reference::{Scalar, State};
use std::time::Instant;

mod cli;
pub use cli::Options;

mod memory;
pub(super) use memory::{MemoryPressure, guard, guard_host};

pub fn run(mut options: Options, supplied: &clap::ArgMatches) -> Result<()> {
    let start = Instant::now();
    options.limits.kernels.reject_conflicts()?;
    ensure!(
        !options.limits.balance_experts || options.elastic_experts,
        "--balance-experts requires --elastic-experts"
    );
    let mut pack = options.limits.open_model(!options.trust_verified)?;
    options.limits.family_defaults(&pack.spec, supplied);
    let limits = &options.limits;
    let ctx = limits.ctx as usize;
    let text = options
        .prompt_file
        .map(std::fs::read_to_string)
        .transpose()?
        .or(options.prompt);
    let projector = limits
        .mmproj
        .as_deref()
        .map(|path| vision::Projector::open(path, &pack.spec))
        .transpose()?;
    ensure!(
        projector.is_none()
            || options.image.is_some() && options.vision_device != vision::Device::Cpu,
        "external --mmproj requires --image and HIP vision"
    );
    let (mut tokens, images) = if let Some(path) = options.image {
        ensure!(
            hip::readings()?
                .host_free
                .saturating_sub(limits.host_headroom_mib.saturating_mul(1 << 20))
                >= plan::VISION_HOST,
            "insufficient free RAM for vision"
        );
        vision::prompt(
            &pack,
            &path,
            text.as_deref().context("missing image question")?,
            projector.as_ref(),
        )?
    } else if let Some(text) = text {
        (tokenizer::encode(&pack.inventory.tokenizer, &text)?, vec![])
    } else {
        (options.tokens, vec![])
    };
    let prompt = tokens.len();
    ensure!(
        prompt > 0 && options.generate > 0 && prompt <= ctx && options.generate <= ctx - prompt,
        "input and requested output must fit context {ctx}"
    );
    ensure!(
        !images.is_empty() || tokens.iter().copied().all(chat::is_text_token),
        "unsupported text token"
    );
    ensure!(
        !options.check_restore || prompt >= 4,
        "restore fixture requires four input tokens"
    );
    ensure!(
        !options.compare || prompt + options.generate <= 4096,
        "comparison limited to short fixtures"
    );
    if pack.spec.is_nemochonk() {
        ensure!(
            (images.is_empty() || projector.is_some())
                && !options.depth.enabled()
                && !limits.ngram5
                && !options.check_restore
                && !options.compare,
            "unsupported nemochonk resident option"
        );
        return super::nemochonk::resident(
            &pack,
            &tokens,
            options.generate,
            limits,
            projector.as_ref(),
            images,
        );
    }
    if pack.spec.dense_rules.is_some() {
        ensure!(
            (images.is_empty() || projector.is_some())
                && !options.depth.enabled()
                && !limits.ngram5
                && !options.check_restore,
            "unsupported dense option"
        );
        return super::transformer::resident(
            &pack,
            &tokens,
            options.generate,
            options.compare,
            limits,
            projector.as_ref(),
            images,
        );
    }
    let gpu = Gpu::open()?;
    let before = hip::readings()?;
    let (plan, threads) = plan::for_request(
        &pack,
        limits,
        options.depth,
        Some(prompt + options.generate),
    )?;
    if options.profile_groups.is_some() {
        ensure!(
            prompt >= 128 && plan.reserve.prefill_tile >= 128,
            "group profiling requires at least 128 prompt and tile rows"
        );
    }
    // 40 x 256 u32 counts, slot maps and per-layer sorting temporaries.
    let extra = u64::from(options.promote_experts) * 65536
        + u64::from(options.elastic_experts) * residency::HOST_RESERVE
        + u64::from(options.compare) * 384 * 1024 * 1024
        + u64::from(options.check_restore) * 64 * 1024 * 1024;
    let required = plan.host_required + extra;
    let headroom = limits.host_headroom_mib << 20;
    ensure!(
        limits.host_available(before.host_free, 0)? >= required,
        "insufficient host memory for requested runtime options"
    );
    eprintln!(
        "Loading {} GPU experts and {} host-resident experts",
        plan.gpu_experts, plan.cpu_experts
    );
    let mut rt = Runtime::load(gpu, &pack, &plan, ctx, threads)?;
    let mut draft = mtp::Mtp::load(&mut rt, &pack, &plan, options.vocab.policy(), options.depth)?;
    let mut lookup = (limits.lookup() && draft.is_none())
        .then(|| ngram::Ngram::load(&mut rt, &plan))
        .transpose()?;
    if let Some(lookup) = &mut lookup {
        lookup.begin_turn(prompt);
    }
    if let Some(draft) = &mut draft {
        draft.experiments(
            options.mtp_shared_eh,
            options.mtp_refresh.unwrap_or_default(),
        )?;
    }
    if options.promote_experts {
        rt.track_experts()?;
    }
    if options.elastic_experts {
        rt.heat = Some(residency::Heat::for_model(&pack.spec));
    }
    let mut replicas = residency::Copies::default();
    let mut promoted = 0;
    let mut promotion_s = 0.;
    if options.profile_ops || options.profile_host || options.profile_groups.is_some() {
        let trace = options
            .profile_groups
            .map(std::fs::File::create_new)
            .transpose()
            .context("creating new group trace")?;
        rt.gpu.diagnostics.profile = Some(profile::Profile::new(options.profile_ops, trace).into());
    }
    let loaded = hip::readings()?;
    guard(&loaded, headroom)?;
    let load_s = start.elapsed().as_secs_f64();
    eprintln!(
        "Loaded in {load_s:.3}s, DXGI usage {} bytes",
        loaded.dxgi_used
    );
    let mut cursor = Cursor::START;
    let equivalent = !rt.quantized && rt.gpu.quant.is_none();
    let mut oracle = options.compare.then(State::q8);
    let mut errors = Vec::new();
    let mut bytes = vec![];
    let mut decode_ms = vec![];
    let mut prefill_s = 0.;
    let mut prev = Instant::now();
    let ready = prev;
    rt.gpu.images = images;
    let vision = rt.encode_images(&pack, options.vision_device, || {
        guard(&hip::readings()?, headroom)
    })?;
    let mut peak_dxgi = loaded.dxgi_used;
    let mut min_host_free = loaded.host_free;
    let mut sample = || -> Result<hip::Readings> {
        let r = hip::readings()?;
        guard(&r, headroom)?;
        peak_dxgi = peak_dxgi.max(r.dxgi_used);
        min_host_free = min_host_free.min(r.host_free);
        Ok(r)
    };
    let mut i = 0;
    let mut prefill_tiles = 0;
    let mut prefill_triples = 0;
    while i < prompt + options.generate - 1 {
        if i >= prompt && (lookup.is_some() || draft.is_some()) {
            let block = if let Some(lookup) = &mut lookup {
                lookup.round(
                    &mut rt,
                    &pack,
                    &mut cursor,
                    &tokens,
                    prompt + options.generate - tokens.len(),
                    None,
                    || Ok(()),
                )?
            } else {
                draft.as_mut().unwrap().round(
                    &mut rt,
                    &pack,
                    &mut cursor,
                    &tokens,
                    prompt + options.generate - tokens.len(),
                    || Ok(()),
                )?
            };
            let before = i;
            for id in block {
                tokens.push(id);
                if !chat::terminal(id) {
                    if let Some(draft) = &mut draft {
                        draft.observe(id);
                    }
                    bytes.extend(tokenizer::piece(&pack.inventory.tokenizer, id)?);
                }
                let now = Instant::now();
                decode_ms.push((now - prev).as_secs_f64() * 1e3);
                prev = now;
                i += 1;
            }
            ensure!(cursor.pos == i && tokens.len() == i + 1);
            if before / 128 != i / 128 {
                sample()?;
            }
            if tokens.last().copied().is_some_and(chat::terminal) {
                break;
            }
            continue;
        }
        let mut count = rt.tile.min(prompt.saturating_sub(i).max(1));
        if options.compare {
            // Bound the 40-layer diagnostic capture to 20 MiB.
            count = count.min(16);
        }
        if options.check_restore && i < 3 {
            count = count.min(3 - i);
        }
        let end = i + count;
        let predict = end >= prompt;
        if i < prompt {
            prefill_tiles += 1;
        }
        let id = tokens[i];
        if i == 3 && options.check_restore {
            let checkpoint = rt.cache.checkpoint(cursor)?;
            let expected = rt.step(&pack, &mut cursor, id, true, None)?;
            // Exercise a different completion of the same index block and a
            // different n-gram boundary before decoding the accepted path.
            cursor = rt.cache.restore(&checkpoint)?;
            rt.step(&pack, &mut cursor, 248044, false, None)?;
            rt.step(&pack, &mut cursor, 16, false, None)?;
            cursor = rt.cache.restore(&checkpoint)?;
            let replay = rt.step(&pack, &mut cursor, id, true, None)?;
            ensure!(
                expected
                    .iter()
                    .zip(&replay)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "rollback logits disagree"
            );
            cursor = rt.cache.restore(&checkpoint)?;
        }
        let mut trace = Vec::new();
        let mut capture = |_: usize, span: Span| {
            let mut layer = vec![0f32; 8192 * count];
            span.read(&mut layer)?;
            trace.push(layer);
            Ok(())
        };
        if let Some(p) = &rt.gpu.diagnostics.profile {
            p.borrow_mut().begin(i >= prompt, count);
        }
        let before_triples = rt.overflow_triples;
        let mut polls = 0;
        let ahead = if !predict && !options.check_restore && !options.compare {
            &tokens[end..prompt.min(end + rt.tile)]
        } else {
            &[]
        };
        let mut greedy = None;
        let logits = if i >= prompt && !options.compare && !options.check_restore {
            greedy = Some(rt.greedy_step(&pack, &mut cursor, id)?);
            Vec::new()
        } else {
            rt.chunk_with_next(
                &pack,
                &mut cursor,
                (&tokens[i..end], ahead),
                predict,
                if options.compare {
                    Some(&mut capture)
                } else {
                    None
                },
                || {
                    polls += 1;
                    if count >= 128 && polls % 10 == 0 {
                        sample()?;
                    }
                    Ok(())
                },
            )?
        };
        if i < prompt {
            prefill_triples += rt.overflow_triples - before_triples;
            if let Some(draft) = &mut draft {
                draft.prefill(&mut rt, i, &tokens[i..end], || sample().map(drop))?;
            }
            if predict {
                // A single prompt row counts its misses like a decode step.
                // The report and the expert refresh only cover decode.
                rt.mapped_histogram.fill(0);
                rt.mapped_bytes = 0;
            }
        }
        if let Some(oracle) = &mut oracle {
            for (t, &token) in tokens[i..end].iter().enumerate() {
                let pos = i + t;
                let predict = pos + 1 >= prompt;
                let mut layers = Vec::new();
                let cpu = oracle.step(&mut pack, &mut Scalar, token, predict, |layer, y| {
                    let err = relative(y, &trace[layer][t * 8192..(t + 1) * 8192]);
                    ensure!(
                        err.is_finite() && (!equivalent || err <= 1e-3),
                        "token {pos} layer {layer} relative L2 {err}"
                    );
                    layers.push(err);
                    Ok(())
                })?;
                let error = predict.then(|| relative(&cpu, &logits));
                ensure!(
                    error.is_none_or(|e| e.is_finite()
                        && (!equivalent || (best(&cpu) == best(&logits) && e <= 1e-3))),
                    "token {pos} logit mismatch {error:?}"
                );
                eprintln!(
                    "Compared token {pos}, max layer L2 {}, logit L2 {error:?}",
                    layers.iter().copied().fold(0., f64::max)
                );
                errors.push(json!({"layers":layers,"logits":error}));
            }
        }
        if predict {
            let next = greedy.unwrap_or_else(|| best(&logits));
            if end == prompt
                && options.generate > 1
                && !chat::terminal(next)
                && options.promote_experts
            {
                let swap = Instant::now();
                if let Some(mut heat) = rt.heat.take() {
                    (promoted, replicas) =
                        rt.promote_elastic(&heat.scores(), cursor, options.generate)?;
                    if options.depth.enabled() || limits.lookup() {
                        heat.cap();
                        rt.heat = Some(heat);
                    }
                } else {
                    promoted = rt.promote_experts()?;
                }
                promotion_s = swap.elapsed().as_secs_f64();
                guard(&hip::readings()?, headroom)?;
            }
            tokens.push(next);
            if !chat::terminal(next) {
                if let Some(draft) = &mut draft {
                    draft.observe(next);
                }
                bytes.extend(tokenizer::piece(&pack.inventory.tokenizer, next)?);
            }
            let now = Instant::now();
            if end == prompt {
                prefill_s = (now - ready).as_secs_f64();
            } else {
                decode_ms.push((now - prev).as_secs_f64() * 1e3);
            }
            prev = now;
            if chat::terminal(next) {
                break;
            }
        }
        let sample_due = i / 128 != end / 128;
        i = end;
        if sample_due {
            sample()?;
        }
    }
    if let Some(p) = &rt.gpu.diagnostics.profile {
        p.borrow_mut().flush()?;
    }
    let after = sample()?;
    let mut ordered = decode_ms.clone();
    ordered.sort_by(f64::total_cmp);
    let percentile =
        |p: usize| (!ordered.is_empty()).then(|| ordered[(p * ordered.len()).div_ceil(100) - 1]);
    let tps = (!decode_ms.is_empty())
        .then(|| 1000. * decode_ms.len() as f64 / decode_ms.iter().sum::<f64>());
    let expert_cycle: Vec<usize> = rt
        .weights
        .layers
        .iter()
        .map(|layer| {
            layer
                .expert_layout()
                .map(|layout| layout.strides().iter().sum())
        })
        .collect::<Result<_>>()?;
    let ple = rt
        .ple
        .as_mut()
        .context("missing Qwen4 PLE pipeline")?
        .reader();
    println!(
        "{}",
        json!({
            "schema":1,"ctx":ctx,"kv_k":rt.cache.values.key(),"kv_v":rt.cache.values,"speculation":options.depth.mode(limits),
            "ngram":lookup.as_ref().map(|l|&l.stats),
            "mtp":draft.as_ref().map(|d| &d.stats),
            "mtp_refresh":options.mtp_refresh, "mtp_shared_eh":options.mtp_shared_eh,
            "prompt_tokens":prompt,"generated":&tokens[prompt..],"text":String::from_utf8_lossy(&bytes),
            "relative_l2":errors,"equivalent_precision":equivalent,"restore_checked":options.check_restore,
            "placement":plan,"threads":threads,"avx2_fma":cpu::simd(),"vision":vision,
            "mapped_decode":rt.pinned.address().is_some(),
            "promotion":{"requested":options.promote_experts,"triples":promoted,"seconds":promotion_s,"elastic":options.elastic_experts,"replicas":replicas},
            "calls":{"cpu":rt.cpu_calls,"gpu":rt.gpu_calls,"device_routing_by_misses":rt.mapped_histogram},
            "stream":rt.stream.as_ref().map(|s|json!({"triples":s.triples,"pairs":s.pairs,"weight_bytes":s.bytes,"transfers":s.transfers,"copies":s.copies,"expert_cycle_bytes":expert_cycle})),
            "prefill_tiles":prefill_tiles, "prefill_host_triples":prefill_triples,
            "memory":{"before":before,"loaded":loaded,"after":after,"peak_dxgi_sampled":peak_dxgi,"host_headroom":headroom,
                "gpu_allocated":rt.gpu.bytes,"host_experts":rt.weights.host_bytes,"min_host_free_sampled":min_host_free},
            "ple":{"pages_read":ple.reads,"wait_ns":ple.wait_ns},
            "profile":rt.gpu.diagnostics.profile,
            "timing":{"diagnostic":options.compare||options.check_restore||rt.gpu.diagnostics.profile.is_some(),"load_s":load_s,
                "loaded_ttft_s":prefill_s,"prefill_tps":prompt as f64/prefill_s,
                "decode_tps":tps,"inter_token_ms":decode_ms,
                "p50_ms":percentile(50),"p95_ms":percentile(95),"p99_ms":percentile(99)}
        })
    );
    Ok(())
}
