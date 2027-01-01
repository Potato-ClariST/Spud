//! Check the requested configuration, report deficits and suggest feasible alternatives.
use super::*;

// An active profile enables elastic serving. CLI overrides can reduce
// either dimension below the minimum validated in the saved profile.
fn check_elastic_tile(options: &Limits) -> Result<()> {
    let rows = options.ctx.min(options.prefill_chunk);
    if options.balance_experts {
        ensure!(rows >= 128, "balancing requires at least 128 prompt rows");
    } else if options.profile.active() {
        ensure!(
            rows >= 128,
            "elastic experts require at least 128 staging rows"
        );
    }
    Ok(())
}

pub(super) fn calculate(
    pack: &dyn spud_reference::WeightSource,
    options: &Limits,
    output: Option<(&Options, &mut Value)>,
    depth: DraftDepth,
    protected: Option<u64>,
    serving: bool,
) -> Result<(Placement, usize)> {
    let print = output.as_ref().map(|(args, _)| *args);
    ensure!(
        options.kv_k == options.kernels.kv_v.key(),
        "NVFP4 requires both --kv-k nvfp4 and --kv-v nvfp4"
    );
    ensure!(pack.spec().is_qwen4(), "expected Qwen4 HIP plan");
    ensure!(
        options
            .gpu_experts
            .is_none_or(|n| n as usize <= pack.spec().expert_count()),
        "expert count exceeds model capacity"
    );
    let mut weights = Weights::from_tensors(&pack.inventory().tensors)?;
    if options.map_embedding && options.mapped_mib != Some(0) {
        ensure!(
            options.kernels.device_routing,
            "mapped embeddings require device routing"
        );
        weights.price_embedding(&pack.inventory().tensors, true)?;
    }
    #[cfg(feature = "dflash-eval")]
    if depth.dflash.is_some() {
        ensure!(
            !depth.enabled()
                && options.kernels.device_routing
                && (options.gpu_experts.is_some() || options.profile.active())
                && options.prefill_chunk >= 128
                && (2048..=262144).contains(&options.ctx)
                && options.kernels.kv_v == KvValue::Q8
                && !options.balance_experts,
            "DFlash2 evaluation requires 2K to 256K context, Q8/Q8, device routing and a saved or fixed placement"
        );
        weights.dflash = depth.dflash;
    }
    weights.wide_draft = depth.five || options.ngram5;
    if weights.wide_draft {
        ensure!(
            options.ctx >= 6 && options.prefill_chunk >= 6,
            "five proposals need six tile and context rows"
        );
    }
    if options.lookup() {
        ensure!(
            !depth.one
                && options.kernels.device_routing
                && options.ctx >= 3
                && options.prefill_chunk >= 3,
            "n-gram verification requires device routing and three tile and context rows"
        );
        #[cfg(feature = "dflash-eval")]
        ensure!(
            depth.dflash.is_none(),
            "n-gram and DFlash2 are separate draft modes"
        );
        weights.ngram = true;
    }
    if depth.enabled() {
        ensure!(
            weights.inactive_mtp != 0 && options.kernels.device_routing,
            "MTP needs block 40 and device routing"
        );
        ensure!(
            options.ctx >= 4 && options.prefill_chunk >= 3,
            "MTP needs context >= 4 and at least three tile rows"
        );
        weights.active_mtp = std::mem::take(&mut weights.inactive_mtp);
    }
    check_elastic_tile(options)?;
    options.kernels.reject_conflicts()?;
    if options.kernels.prefill_loan {
        ensure!(
            options.kernels.device_routing && options.kernels.gpu_prompt_groups,
            "--prefill-loan requires --device-routing and --gpu-prompt-groups (or an automatic profile)"
        );
    }
    #[cfg(feature = "hip")]
    if print.is_none_or(|x| x.simulate_gpu_mib.is_none()) {
        crate::resident::check_decoder(
            pack,
            options.kernels.rdna4,
            options.kernels.device_routing,
        )?;
        if depth.enabled() {
            crate::resident::check_mtp(pack)?;
        }
        let detected;
        let info = if let Some(info) = options.profile.hardware.as_ref() {
            info
        } else {
            detected = crate::hardware::identity(&crate::hip::readings()?, Some(pack))?;
            &detected
        };
        crate::hardware::check(
            info,
            options.kernels.device_routing,
            options.cpu_activations == CpuActivations::Q8K,
        )?;
    }
    let main_bytes = pack.main_bytes()?;
    let mut budget = Budgets::new(
        options,
        print.and_then(|x| x.simulate_gpu_mib.zip(x.simulate_host_mib)),
    )?;
    let simulated_shared = print
        .and_then(|o| o.simulate_shared_mib)
        .map(mib)
        .transpose()?;
    let end = protected.unwrap_or(options.ctx);
    ensure!(end <= options.ctx, "protected range exceeds context");
    let extra_reserve = if options.balance_experts {
        ensure!(
            weights
                .prefix
                .windows(2)
                .all(|p| p[1] - p[0] == balance::TRIPLE as u64),
            "balancing requires uniform UD expert triples"
        );
        // The loader checks only its own host allocations. Leave room for
        // the same extra data checked by the resident and server callers.
        balance::host_overhead(serving)
    } else if options.profile.active() {
        // The saved preset starts the elastic server, so plan its host overhead too.
        balance::host_overhead(true)
    } else {
        0
    };
    budget.host_available = budget.host_available.saturating_sub(extra_reserve);
    weights.shared = Some(spill::Shared::new(&budget, options, simulated_shared)?);
    let threads = options.threads.unwrap_or_else(default_threads);
    let mut planner = Planner {
        kernels: options.kernels,
        cpu_activations: options.cpu_activations,
        weights: &weights,
        budget: &budget,
        chunk: options.prefill_chunk,
        threads,
        fixed: options
            .gpu_experts
            .or(options.profile.experts)
            .map(|n| n as usize),
    };
    let place = |planner: &mut Planner| {
        let p = planner.place(options.ctx);
        let automatic = options.profile.automatic_loan && planner.kernels.prefill_loan;
        if !automatic || p.host_deficit == 0 && !p.has_spill() {
            return p;
        }
        if p.host_deficit > 0 {
            eprintln!("RAM is short. Planning without the prompt loan.");
        }
        planner.kernels.prefill_loan = false;
        planner.place(options.ctx)
    };
    let mut p = place(&mut planner);
    if !p.fits() && options.profile.experts.is_some() && options.gpu_experts.is_none() {
        eprintln!("Saved expert count no longer fits. Replanning with current memory limits.");
        // Fewer GPU experts need more RAM, which the loan may have to give up.
        planner.fixed = None;
        p = place(&mut planner);
    }
    p = basin::select(&planner, options, depth, p);
    p = planner.finish(p, options, options.ctx, end, serving)?;
    // Only the plan CLI and rejected requests consume the JSON report.
    if print.is_none() && p.fits() {
        return Ok((p, threads as usize));
    }
    let alternatives = if p.fits() || options.dedicated_experts.is_some() {
        vec![]
    } else {
        planner.alternatives(options, protected, serving)
    };
    let mut report = json!({"schema":1,"units":"bytes","fits":p.fits(),"ctx":options.ctx,
        "kv_k":options.kv_k,"kv_v":options.kernels.kv_v,"speculation":depth.mode(options),
        "threads":threads,"prefill_chunk":options.prefill_chunk,"ple_queue_depth":options.ple_queue_depth,"main_bytes":main_bytes,
        "graph_sha256":pack.inventory().graph_sha256,"weights":weights,"budget":budget,"placement":p,"alternatives":alternatives});
    // The adapter owns the layout. Controllers consume only count and prices.
    report["weights"]["expert_count"] = json!(weights.prefix.len() - 1);
    // GPU placement visits layer 0..39 for each successive expert ID.
    // Export one cycle so tuners can price any prefix without averaging.
    let cycle: Vec<_> = weights
        .prefix
        .windows(2)
        .take(40)
        .map(|pair| pair[1] - pair[0])
        .collect();
    if !cycle.iter().all(|size| *size == cycle[0]) {
        report["weights"]["expert_cycle_bytes"] = json!(cycle);
    }
    report["weights"]["ple_encoding"] = json!(pack.ple_encoding());
    if print.is_some_and(|args| args.audit_memory) {
        planner.attach_audit(
            &mut report,
            &pack.inventory().tensors,
            options,
            &p,
            depth,
            extra_reserve,
        )?;
    }
    #[cfg(feature = "hip")]
    if let Some(hw) = &options.profile.hardware {
        report["hardware"] = hw.clone();
    }
    if let Some(key) = &options.profile.key {
        report["profile_key"] = json!(key);
        report["profile_status"] = json!(planner.profile_status(options));
    }
    if let Some(tuning) = &options.profile.tuning {
        report["tuning"] = tuning.clone();
        report["expert_range"] = json!(options.profile.expert_range);
        #[cfg(feature = "hip")]
        if let Some(trial) = &options.profile.tuning_budget {
            report["tuning_budget"] = json!(trial);
        }
    }
    match output {
        None => eprintln!("{report}"),
        Some((_, destination)) => *destination = report,
    }
    if !p.fits() {
        return Err(p.shortage());
    }
    Ok((p, threads as usize))
}

impl Placement {
    pub(super) fn shortage(&self) -> anyhow::Error {
        let error = anyhow::Error::new(CapacityExceeded(format!(
            "requested plan exceeds GPU by {} bytes and host by {} bytes, shared deficit {} bytes",
            self.gpu_deficit, self.host_deficit, self.shared_deficit
        )));
        if self.host_deficit == 0 && self.shared_deficit == 0 {
            error.context(GpuShort(self.gpu_deficit))
        } else {
            error
        }
    }
}

mod diagnostics;
impl Planner<'_> {
    fn profile_status(&self, options: &Limits) -> &'static str {
        if self.fixed.is_none() && options.profile.experts.is_some() {
            "replanned"
        } else {
            options.profile.status
        }
    }

    // Use the same budget and placement that produced the report. A tuning
    // failure may have reserved additional GPU space for the trial worker.
    fn attach_audit(
        &self,
        report: &mut Value,
        tensors: &[Tensor],
        options: &Limits,
        p: &Placement,
        depth: DraftDepth,
        extra_reserve: u64,
    ) -> Result<()> {
        report["memory_audit"] = shadow::audit(tensors, options.ctx, self.weights, p)?;
        report["diagnostics"] = self.diagnostics(
            options,
            p,
            self.profile_status(options),
            depth,
            extra_reserve,
        )?;
        Ok(())
    }

    #[cfg(any(feature = "hip", test))]
    pub(super) fn tuning_memory_report(
        &self,
        options: &Limits,
        depth: DraftDepth,
        args: &clap::ArgMatches,
        baseline: &Placement,
        tensors: &[Tensor],
        alternatives: &[Value],
    ) -> Result<Value> {
        let mut report = json!({"schema":1,"profile_key":options.profile.key,"fits":false,
            "error":"tuning_memory","units":"bytes","ctx":options.ctx,"kv_k":options.kv_k,
            "kv_v":options.kernels.kv_v,"budget":self.budget,
            "placement":baseline,"alternatives":alternatives});
        // The benchmark command shares this failure path but has no --audit-memory.
        if args
            .try_get_one::<bool>("audit_memory")
            .is_ok_and(|flag| flag == Some(&true))
        {
            self.attach_audit(
                &mut report,
                tensors,
                options,
                baseline,
                depth,
                balance::host_overhead(true),
            )?;
        }
        Ok(report)
    }

    fn finish(
        &self,
        mut p: Placement,
        options: &Limits,
        ctx: u64,
        end: u64,
        serving: bool,
    ) -> Result<Placement> {
        if options.balance_experts {
            p = self.balanced(ctx, end, serving, p);
            if let Some(count) = options.dedicated_experts {
                p.reserve_dedicated(count as usize)?;
            }
        }
        if self.weights.shared.is_some() {
            ensure!(
                p.weight_tiers.total()?
                    == self.weights.decoder + self.weights.experts + p.reserve.mtp_weights,
                "weight tiers do not match the decoder inventory"
            );
        }
        ensure!(
            !p.has_spill() || p.balance.is_none(),
            "balanced loans require a fully mapped suffix"
        );
        p.ple_queue_depth = options.ple_queue_depth;
        if let Some(low) = options.mirror_from {
            ensure!(low <= p.gpu_experts);
            let mirror = p.gpu_expert_bytes - self.weights.prefix[low];
            if p.kernels.device_routing && self.weights.shared.is_some() {
                ensure!(
                    !p.has_spill() && p.weight_tiers.mapped + mirror <= p.shared_weight_limit,
                    "tuning mirror exceeds shared budget"
                );
                p.shared_required += mirror;
            }
            p.mirror_from = Some(low);
            p.host_required += mirror;
            p.host_deficit = p.host_required.saturating_sub(self.budget.host_available);
        }
        Ok(p)
    }

    /// Only propose single-flag edits. Keep the other limits and reprice
    /// the result with the same balancing and host mirrors as the request.
    fn alternatives(&self, options: &Limits, protected: Option<u64>, serving: bool) -> Vec<Value> {
        let (min_ctx, tile) = if options.balance_experts || options.profile.active() {
            (128, 128)
        } else if self.weights.wide_draft {
            (6, 6)
        } else if self.weights.active_mtp != 0 {
            (4, 3)
        } else if self.weights.ngram {
            (3, 3)
        } else {
            (1, 1)
        };
        #[cfg(feature = "dflash-eval")]
        let (min_ctx, tile) = if self.weights.dflash.is_some() {
            (options.ctx, 128)
        } else {
            (min_ctx, tile)
        };
        let min_ctx = min_ctx.max(protected.unwrap_or(0));
        let fits = |plan: &Self, ctx| {
            ctx >= min_ctx
                && plan.chunk >= tile
                && plan
                    .finish(
                        plan.place(ctx),
                        options,
                        ctx,
                        protected.unwrap_or(ctx),
                        serving,
                    )
                    .is_ok_and(|p| p.fits())
        };
        let mut out = vec![];
        if min_ctx < options.ctx {
            let ctx = self.largest_fit(options.ctx - 1);
            if fits(self, ctx) {
                out.push(json!({"ctx":ctx}));
            }
        }
        if let Some(current) = self.fixed {
            // A numeric suggestion is replayed as a fixed prefix, even
            // when --balance-experts would otherwise move its boundary.
            let n = Self {
                fixed: None,
                ..*self
            }
            .place(options.ctx)
            .gpu_experts;
            if n != current
                && fits(
                    &Self {
                        fixed: Some(n),
                        ..*self
                    },
                    options.ctx,
                )
            {
                out.push(json!({"gpu_experts":n}));
            }
        }
        if self.chunk > tile
            && fits(
                &Self {
                    chunk: tile,
                    ..*self
                },
                options.ctx,
            )
        {
            out.push(json!({"prefill_chunk":tile}));
        }
        out
    }
}

#[cfg(test)]
mod tests;
