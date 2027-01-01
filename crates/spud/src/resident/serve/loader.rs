use super::*;
use anyhow::Context;
mod retry;
pub(super) use retry::next_placement;

impl Worker {
    #[cfg(test)]
    pub(super) fn load(options: Options, supplied: &clap::ArgMatches) -> Result<Self> {
        let pack = options.limits.open_model(false)?;
        Self::load_open(options, supplied, pack)
    }
    pub(super) fn load_open(
        mut options: Options,
        supplied: &clap::ArgMatches,
        mut pack: Model,
    ) -> Result<Self> {
        ensure!(pack.spec.is_qwen4(), "unsupported HIP model family");
        #[cfg(feature = "dflash-eval")]
        options.inspect_draft()?;
        // Capture user intent before profile resolution or a retry sets a count.
        let unlocked = options.can_replan();
        plan::startup_capacity(&options.limits)?;
        let opened = Instant::now();
        options
            .profile
            .resolve(&pack, &mut options.limits, &mut options.depth, supplied)?;
        let mut verify = !options.trust_verified;
        if options.tune_on_start {
            // Explicit full tuning starts child processes that trust this verification.
            if verify {
                crate::resident::ple::verify_for_serving(&mut pack)?;
                verify = false;
            }
            #[cfg(feature = "dflash-eval")]
            let draft = options.dflash2.as_deref();
            #[cfg(not(feature = "dflash-eval"))]
            let draft = None;
            options.profile.tune_missing(
                &pack,
                &mut options.limits,
                &mut options.depth,
                supplied,
                draft,
            )?;
        }
        plan::tune::default_on_miss(&pack, &mut options.limits, &mut options.depth, supplied)?;
        if !unlocked && options.auto_gpu_experts.is_some() {
            eprintln!("Keeping fixed GPU expert count instead of automatic bandwidth adjustment.");
            options.auto_gpu_experts = None;
        } else if unlocked && options.limits.profile.active() {
            options
                .auto_gpu_experts
                .get_or_insert(u32::try_from(pack.spec.expert_count())?);
        }
        options.resolve_prefill(supplied);
        let elastic = options.elastic_experts || options.limits.profile.active();
        if verify {
            // Reject impossible configurations before reading the weight payloads.
            // The actual allocation still replans after the potentially long hash.
            options.elastic_experts = elastic;
            options.validate_resolved()?;
            options.startup_plan(|o| o.placement(&pack, false))?;
            if !pack.is_gguf() {
                eprintln!("Verifying model and sidecar ...");
                let start = Instant::now();
                crate::resident::ple::verify_for_serving(&mut pack)?;
                eprintln!(
                    "Pack verification {}",
                    serde_json::json!({"verify_s":start.elapsed().as_secs_f64()})
                );
            }
        }
        let prepared = Instant::now();
        let minimum = options.min_vram_gb_s;
        let verify_costs = options.verify_costs;
        let prefill_costs = options.prefill_costs;
        let sync_kernel_costs = options.sync_kernel_costs;
        let kernel_costs = options.kernel_costs || sync_kernel_costs;
        let profile = options.limits.profile.status;
        let mut worker = Self::load_configured(options, pack, unlocked)?;
        eprintln!(
            "Startup timing {}",
            serde_json::json!({
                "prepare_s":(prepared-opened).as_secs_f64(),"load_and_probe_s":prepared.elapsed().as_secs_f64()
            })
        );
        worker.bandwidth.require(minimum)?;
        if let Some(step) = verify_costs {
            crate::resident::gpu::VerifyCosts::install(&mut worker.rt.gpu, step)?;
        }
        if prefill_costs {
            crate::resident::gpu::VerifyCosts::install_prefill(&mut worker.rt.gpu)?;
        }
        worker.rt.gpu.diagnostics.sync_kernel_costs = sync_kernel_costs;
        worker.rt.gpu.diagnostics.submissions = kernel_costs.then(Default::default);
        worker.rt.gpu.diagnostics.host_costs = kernel_costs.then(Default::default);
        worker.publish_settings(profile);
        Ok(worker)
    }

    pub(super) fn load_configured(
        mut options: Options,
        mut pack: Model,
        allow_replan: bool,
    ) -> Result<Self> {
        options.configure()?;
        #[cfg(feature = "matrix-trial")]
        let mut options = options.with_history(&pack);
        let limits = &options.limits;
        ensure!(
            !options.dynamic_experts || options.elastic_experts,
            "dynamic experts require elastic placement"
        );
        ensure!(
            !options.expert_history || options.elastic_experts,
            "expert history requires elastic placement"
        );
        let mut history = history::History::for_serve(&pack, &options)?;
        ensure!(
            !limits.balance_experts || options.elastic_experts,
            "--balance-experts requires --elastic-experts"
        );
        // Memory-only retries must not turn on bandwidth probing for plain serve.
        let probe = options.auto_gpu_experts.is_some()
            || options.check_bandwidth
            || options.min_vram_gb_s > 0;
        let mut reloads = 0;
        #[cfg(feature = "matrix-trial")]
        let mut resume =
            history::resume::Resume::start(&mut options, &pack, allow_replan, &mut reloads);
        let mut pressure = plan::GpuPressure::default();
        let mut adjusted_head = false;
        loop {
            let (mut worker, spare, mut live) =
                Self::load_attempt(&mut options, pack, history, &mut reloads)?;
            pressure.observe(live.dxgi_budget);
            if !allow_replan || live.host_free < worker.headroom {
                guard(&live, worker.headroom)?;
            }
            if (!probe || worker.rt.gpu.spill.is_some()) && live.dxgi_used <= live.dxgi_budget {
                return Ok(worker);
            }
            let count = worker.gpu_experts;
            // Never run another GPU operation on an over-budget placement.
            let mut healthy = true;
            if probe && live.dxgi_used <= live.dxgi_budget {
                worker.bandwidth = crate::resident::bandwidth::check(
                    &mut worker.rt,
                    worker.draft.as_ref(),
                    count,
                    options.check_bandwidth,
                )?;
                healthy = worker.bandwidth.slow_regions.is_empty();
                live = hip::readings()?;
                pressure.observe(live.dxgi_budget);
            }
            let deficit = live.dxgi_used.saturating_sub(live.dxgi_budget);
            let available = spare.min(live.host_free.saturating_sub(worker.headroom));
            if !allow_replan || live.host_free < worker.headroom {
                guard(&live, worker.headroom)?;
            }
            let margin = live.dxgi_budget.saturating_sub(live.dxgi_used);
            let mut tight = pressure.startup_release(live.dxgi_budget, live.dxgi_used);
            let soft = allow_replan
                && options.auto_gpu_experts.is_some()
                && !adjusted_head
                && healthy
                && tight.is_none()
                && reloads < 3
                && worker.bandwidth.mapped_gb_s.is_some();
            if soft
                && let Some(bytes) = pressure.head_release(margin, worker.bandwidth.head_ratio)
                && bytes <= available
            {
                tight = Some(bytes);
                adjusted_head = true;
            }
            if healthy && tight.is_none() {
                #[cfg(feature = "matrix-trial")]
                if let Some(hint) = &resume {
                    hint.healthy(reloads, count);
                }
                return Ok(worker);
            }
            let reason = match tight {
                Some(bytes) if soft => format!(
                    "Output head below 75% of peak near DXGI reserve, targeting {bytes} bytes of relief"
                ),
                Some(bytes) if deficit > 0 => format!(
                    "DXGI budget shortfall {deficit} bytes, targeting {bytes} bytes of relief"
                ),
                Some(_) if healthy => format!(
                    "Low DXGI margin ({} MiB, reserve {} MiB)",
                    margin >> 20,
                    pressure.floor() >> 20
                ),
                _ => "Low GPU read bandwidth".to_string(),
            };
            if !allow_replan {
                eprintln!("{reason}. Try fewer GPU experts and compare decode speed.");
                return Ok(worker);
            }
            let tensors = &worker.pack.inventory.tensors;
            let floor = plan::host_floor(tensors, count, available)?;
            // Near a full context the KV tails can no longer widen a prompt or
            // hold many decode experts. Preserve the wide scratch used by both.
            // A slow probe makes reported headroom unreliable, so try restoring
            // the full reserve once, priced in whole expert triples.
            let wide_retry = if !healthy
                && deficit == 0
                && reloads == 0
                && options.allow_smaller_tile
                && worker.rt.tile > plan::BASE_TILE as usize
                && let Some(bytes) = pressure.reload_bytes(0)
            {
                let next = plan::release(tensors, count, bytes)?;
                (next > 0 && next >= floor && next < count).then_some(next)
            } else {
                None
            };
            if reloads < 3
                && wide_retry.is_none()
                && ((!healthy && deficit == 0) || tight.is_some_and(|bytes| bytes > available))
                && options.try_smaller_tile()
            {
                eprintln!(
                    "{reason}. Reloading with {}-row prefill tiles and {count} permanent GPU experts.",
                    options.limits.prefill_chunk
                );
                #[cfg(feature = "matrix-trial")]
                if let Some(hint) = &mut resume {
                    hint.retry(!healthy, reloads, count);
                }
                options.auto_gpu_experts = Some(count as u32);
                reloads += 1;
                pack = worker.pack;
                history = worker.history;
                continue;
            }
            if deficit > available {
                guard(&live, worker.headroom)?;
            }
            let next = match tight {
                // A small margin alone keeps the tile and releases just enough experts.
                Some(bytes) if healthy || deficit > 0 => {
                    let next = plan::release(tensors, count, bytes)?.max(floor);
                    (reloads < 3 && next < count).then_some(next)
                }
                _ => wide_retry.or_else(|| next_placement(count, floor, reloads)),
            };
            let Some(next) = next else {
                eprintln!(
                    "{reason} persists at {count} experts. No further retries within the RAM and reload limits."
                );
                guard(&live, worker.headroom)?;
                return Ok(worker);
            };
            eprintln!("{reason}. Reloading with {next} permanent GPU experts (was {count}).");
            options.auto_gpu_experts = Some(next as u32);
            options.limits.gpu_experts = None;
            reloads += 1;
            // Retain the verified handles and the single history session. Drop
            // all HIP allocations and host weights before taking a fresh plan.
            pack = worker.pack;
            history = worker.history;
        }
    }

    /// The caller must check the DXGI budget before using the GPU. Only it
    /// knows whether fewer experts are allowed.
    pub(super) fn load_attempt(
        options: &mut Options,
        pack: Model,
        history: Option<history::History>,
        reloads: &mut usize,
    ) -> Result<(Self, u64, hip::Readings)> {
        // Permanent slabs survive requests, so size them for a full cache.
        // Each turn lends the actual unused tails after reserving its suffix.
        let (mut rt, mut plan, encoder, spare) = loop {
            let gpu = Gpu::open()?;
            let (mut plan, threads, spare) =
                options.startup_plan(|o| o.placement(&pack, *reloads == 0))?;
            if options.skew_experts {
                plan.use_skew(&pack.inventory.tensors, history.as_ref().unwrap().counts())?;
                eprintln!(
                    "Permanent expert slots {:?}",
                    (0..40).map(|i| plan.layer_experts(i)).collect::<Vec<_>>()
                );
            }
            let limits = &options.limits;
            let tuned = limits.profile.active();
            if tuned {
                eprintln!(
                    "Using {} profile with {} GPU experts",
                    options.depth.mode(limits),
                    plan.gpu_experts
                );
            }
            let encoder = Encoder::for_model(&pack.spec, &pack.inventory.tokenizer)?;
            eprintln!(
                "Loading {} GPU experts, {} host-resident experts, {threads} threads, {} context, {} prefill tile",
                plan.gpu_experts, plan.cpu_experts, limits.ctx, plan.reserve.prefill_tile
            );
            #[cfg(feature = "matrix-trial")]
            if options.preload_experts
                && let Some(h) = &history
            {
                h.preload(&mut plan, options, &pack, *reloads != 0)?;
            }
            match Runtime::load(gpu, &pack, &plan, limits.ctx as usize, threads) {
                Ok(rt) => break (rt, plan, encoder, spare),
                Err(e)
                    if plan.reserve.basin_host != 0
                        && e.is::<crate::resident::gpu::PinExhausted>() =>
                {
                    options.limits.no_basin = true;
                    eprintln!("Cannot pin KV suffix. Retrying with resident KV. {e:#}");
                }
                Err(e)
                    if e.is::<crate::resident::gpu::PinExhausted>()
                        && *reloads < 3
                        && options.shed_pinned_weights() =>
                {
                    *reloads += 1;
                    eprintln!("Pinned RAM exhausted. Replanning with pageable experts. {e:#}");
                }
                Err(e) => return Err(e),
            }
        };
        if plan.has_spill() {
            options.apply_spill_fallback();
            eprintln!(
                "Pageable expert staging enabled, {} bytes, elastic loans and expert caching off",
                plan.weight_tiers.pageable
            );
        }
        let limits = &options.limits;
        let serving = options.serving();
        let tuned = limits.profile.active();
        rt.rolling_experts = options.rolling_experts;
        ensure!(
            !serving.gpu_sampling || rt.gpu.quant.is_some(),
            "GPU sampling requires the RDNA 4 packed workspace"
        );
        ensure!(
            !serving.window_cache || rt.rolling_experts,
            "window cache requires rolling expert placement"
        );
        #[cfg(feature = "matrix-trial")]
        options.install_schedule(&pack, &mut rt)?;
        rt.window_cache = serving.window_cache;
        rt.gpu.policy.reuse_prefill = options.reuse_prefill;
        rt.gpu.policy.paired_mmq = options.paired_mmq;
        rt.gpu.policy.split_mmq = options.split_mmq;
        rt.gpu.policy.indexed_mmq = options.indexed_mmq;
        let headroom = limits.host_headroom_mib << 20;
        let policy = if tuned {
            crate::resident::mtp::Vocabulary::Adaptive
        } else {
            options.vocab.policy()
        };
        let mut draft = Mtp::load(&mut rt, &pack, &plan, policy, options.depth)?;
        ensure!(
            options.mtp_copy.is_none() || (serving.replay_delta && rt.tile >= 4),
            "--mtp-copy requires Delta replay and a tile of at least four rows"
        );
        if serving.replay_delta {
            let mtp = draft
                .as_mut()
                .context("--replay-delta requires an active three-image MTP verifier")?;
            ensure!(
                options.elastic_experts,
                "factor replay needs elastic placement"
            );
            mtp.replay_delta(&mut rt)?;
            if let Some(mode) = options.mtp_copy {
                mtp.enable_copy(mode)?;
            }
        }
        if let Some(mtp) = &mut draft {
            mtp.experiments(false, options.refresh_mode())?;
            mtp.configure_vocabulary(&pack)?;
        }
        let ngram = (limits.lookup() && draft.is_none())
            .then(|| crate::resident::ngram::Ngram::load(&mut rt, &plan))
            .transpose()?;
        #[cfg(feature = "dflash-eval")]
        let flash = options
            .draft_source
            .as_ref()
            .map(|source| {
                let mut flash = crate::resident::dflash::Flash::load(
                    &mut rt,
                    &pack,
                    &plan,
                    source,
                    options.adaptive_window,
                )?;
                flash.shortlist = options.dflash_shortlist;
                Ok::<_, anyhow::Error>(flash)
            })
            .transpose()?;
        let live = hip::readings()?;
        guard_host(&live, headroom)?;
        let room = spare.min(live.host_free.saturating_sub(headroom));
        let reader = rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .reader();
        let extra = reader.expand(room);
        let spare = plan.charge_ple_cache(spare, extra)?;
        let live = if extra != 0 {
            eprintln!(
                "Extra PLE cache {extra} bytes, total planned host {} bytes",
                plan.host_required
            );
            hip::readings()?
        } else {
            live
        };
        guard_host(&live, headroom)?;
        if options.check_bandwidth {
            crate::resident::bandwidth::allocations(&rt, &plan, options.elastic_experts, &live)?;
        }
        // Tuning changes the physical split between trials. Leave its placement
        // alone, along with balanced splits and CPU short-tile precision.
        // Plain decoding can also use the target's reversible slot map.
        // Keep adaptive lookup, tuning, images and balanced splits on their
        // existing paths. A cache hit must retain the exact permutation.
        let has_verifier = draft.is_some();
        #[cfg(feature = "dflash-eval")]
        let has_verifier = has_verifier || flash.is_some();
        #[cfg(feature = "matrix-trial")]
        let reuse_plain = rt.gpu.policy.matrix.reuse
            && !has_verifier
            && !options.depth.enabled()
            && !limits.lookup()
            && rt.rolling_experts
            && !options.dynamic_experts
            && !limits.profile.active();
        #[cfg(not(feature = "matrix-trial"))]
        let reuse_plain = false;
        let allow_reversible_placement = options.elastic_experts
            && limits.mirror_from.is_none()
            && !limits.balance_experts
            && rt.routing.is_some()
            && !rt.gpu.policy.cpu_short_tiles
            && (has_verifier || reuse_plain);
        if allow_reversible_placement && reuse_plain {
            eprintln!("Matrix experiment: plain expert placement reuse");
        }
        #[cfg(feature = "matrix-trial")]
        if rt.gpu.policy.matrix.read_ways != 0 {
            // No changes to saved placements, verification or explicit opt-outs.
            if reuse_plain && allow_reversible_placement && options.window_cache != Some(false) {
                rt.window_cache = true;
            } else {
                rt.gpu.policy.matrix.read_ways = 0;
            }
        }
        let mut worker = Self {
            #[cfg(test)]
            fail_restore: false,
            vision_max_tokens: options.vision_max_tokens as usize,
            gpu_top20: options.gpu_top20,
            gpu_sampling: serving.gpu_sampling,
            bandwidth: Default::default(),
            ngram,
            encoder,
            pack,
            rt,
            draft,
            #[cfg(feature = "dflash-eval")]
            flash,
            mode: match options.mtp_copy {
                Some(mtp::CopyMode::History) => "mtp-2+copy",
                Some(mtp::CopyMode::Adaptive) => "mtp-2+adaptive",
                None => options.depth.mode(limits),
            },
            vision_device: options.vision_device,
            model: options.model_id.clone(),
            gpu_experts: plan.gpu_experts,
            weight_tiers: plan.weight_tiers,
            headroom,
            prefix: None,
            workspace: None,
            elastic: options.elastic_experts,
            decode_promote: serving.decode_promote,
            dynamic_experts: options.dynamic_experts,
            gpu_mib: limits.gpu_mib,
            history,
            allow_reversible_placement,
            #[cfg(feature = "matrix-trial")]
            startup_placement: !plan.startup.is_empty(),
            reusable_placement: false,
            decode_prior: Default::default(),
            moving: false,
            decode_cap: None,
        };
        // Only what this worker runs with. A failed attempt prints nothing, and
        // a spill has already turned the loan and the expert caches off.
        let mut kernels = plan.kernels;
        kernels.prefill_loan = worker.rt.lends_prompts();
        eprintln!("Kernel settings {}", serde_json::to_string(&kernels)?);
        eprintln!(
            "Serving settings {}",
            serde_json::json!({
                "paired_mmq":worker.rt.gpu.policy.paired_mmq, "rolling_experts":worker.rt.rolling_experts,
                "mapped_embedding_bytes":plan.mapped_embedding,
                "ple_queue_depth":plan.ple_queue_depth,"speculation":worker.mode,
                "window_cache":worker.rt.window_cache, "replay_delta":serving.replay_delta,
                "gpu_sampling":worker.gpu_sampling, "decode_promote":worker.decode_promote,
            })
        );
        Ok((worker, spare, live))
    }
}
