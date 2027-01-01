//! Resolve the model, Auto settings and verification before loading the worker.
use super::*;

impl Worker {
    #[cfg(test)]
    pub(in crate::resident::serve) fn load(
        options: Options,
        supplied: &clap::ArgMatches,
    ) -> Result<Self> {
        let pack = options.limits.open_model(false)?;
        Self::load_open(options, supplied, pack)
    }
    pub(in crate::resident::serve) fn load_open(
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
}
