use super::*;

mod checks;

fn vision_limit(s: &str) -> std::result::Result<usize, String> {
    use crate::resident::vision::{NATIVE, QWEN_NATIVE};
    if s.eq_ignore_ascii_case("1080p") {
        return Ok(crate::resident::vision::FULL_HD);
    }
    if s.eq_ignore_ascii_case("native") {
        return Ok(NATIVE);
    }
    s.parse()
        .ok()
        .filter(|n| (8..=QWEN_NATIVE).contains(n))
        .ok_or_else(|| "expected 1080p, native or 8..16384".to_string())
}

#[derive(Args)]
pub struct Options {
    /// Expert refresh scheduling for embedded MTP verification.
    #[arg(long, value_enum, requires = "mtp")]
    pub(super) mtp_refresh: Option<crate::resident::mtp::RefreshMode>,
    /// Allow loading CPU-only reference fixtures without a HIP backend.
    #[arg(long)]
    pub(super) allow_cpu_reference: bool,
    /// Use GPU image encoding unless CPU is explicitly selected.
    #[arg(long, value_enum, default_value = "auto")]
    pub(super) vision_device: crate::resident::vision::Device,
    /// Image sizing: 1080p (fit landscape or portrait), native, or 8..16384 merged tokens.
    #[arg(long,default_value="1080p",value_parser=vision_limit)]
    pub(super) vision_max_tokens: usize,
    /// JSON body limit in MiB when a vision model is registered.
    #[arg(long, default_value_t=64, value_parser=clap::value_parser!(u16).range(1..=256))]
    pub(super) vision_request_mib: u16,
    #[command(flatten)]
    pub(super) profile: plan::profile::Options,
    /// Keep the guarded planner path on a missing profile (legacy spelling).
    #[arg(long)]
    pub(super) no_auto_tune: bool,
    /// Run the full placement sweep on an unconfigured first launch.
    #[arg(long, conflicts_with = "no_auto_tune")]
    pub(super) tune_on_start: bool,
    #[command(flatten)]
    pub(super) limits: plan::Limits,
    #[command(flatten)]
    pub(super) trusted: access::Trusted,
    /// Non-loopback addresses require SPUD_API_KEY in the environment.
    #[arg(long, default_value = "127.0.0.1")]
    pub(super) host: IpAddr,
    #[arg(long, default_value_t = 8081)]
    pub(super) port: u16,
    /// Completions allowed to wait behind the single worker. Zero rejects overlaps.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(0..=8))]
    pub(super) queue_size: u8,
    /// Cap the sum of requested output tokens waiting behind the active request.
    #[arg(long)]
    pub(super) queue_output_tokens: Option<usize>,
    #[arg(long, default_value = "spud")]
    pub(super) model_id: String,
    /// Additional packs. Without --model the first registration is loaded at startup.
    #[arg(long, value_name = "ID=PATH")]
    pub(super) register: Vec<String>,
    /// Skip hashing only for a previously verified, unchanged local pair.
    #[arg(long)]
    pub(super) trust_verified: bool,
    /// Report effective GPU read bandwidth after loading, without changing placement.
    #[arg(long)]
    pub(super) check_bandwidth: bool,
    /// Require each GPU region to sustain this many GB/s across four reads per sync. Zero disables the floor.
    #[arg(long, default_value_t = 0)]
    pub(super) min_vram_gb_s: u32,
    /// Start with at most MAX permanent GPU experts and reduce on slow reads.
    /// A fixed --gpu-experts value or environment lock takes priority.
    #[arg(long, value_name = "MAX", value_parser = clap::value_parser!(u32),
        conflicts_with_all = ["check_bandwidth", "balance_experts"])]
    pub(super) auto_gpu_experts: Option<u32>,
    /// Try 8K, 4K then 2K with automatic experts. Explicit or locked tiles win.
    #[arg(long, requires = "stream_experts")]
    pub(super) auto_prefill: bool,
    #[arg(skip)]
    pub(super) allow_smaller_tile: bool,
    /// Switches of the active profile, as far as this worker supports them.
    #[arg(skip)]
    tuned: plan::automatic::Serving,
    /// This layout has a pageable suffix. Reset by `configure`.
    #[arg(skip)]
    spilled: bool,
    /// Promote experts for long prompts or substantial MTP replies, reusing
    /// compatible placements. Lend unused cache and scratch for decode.
    #[arg(long, requires_all = ["stream_experts", "device_routing"])]
    pub(super) elastic_experts: bool,
    /// Experimentally lend idle staging and distant output KV pages to experts during decode.
    #[arg(long, conflicts_with = "balance_experts")]
    pub(super) rolling_experts: bool,
    /// Reserve a bounded share of borrowed VRAM for read-through expert caching.
    /// Set by a tuned profile, or by the same rule when serve finds none, unless
    /// given. Turn it off with --window-cache=false.
    #[arg(long, value_name = "BOOL", num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub(super) window_cache: Option<bool>,
    /// Retune permanent GPU experts during a long MTP reply and revisit idle slots once.
    /// Set by a tuned profile, or by the same rule when serve finds none, unless
    /// given. Turn it off with --decode-promote=false.
    #[arg(long, value_name = "BOOL", num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub(super) decode_promote: Option<bool>,
    /// Share staged expert weights across prompt tiles when KV space allows (experimental).
    /// Long prompts then run on the Q8 kernels, as with --q8-prompt.
    #[arg(long,num_args=0..=1,require_equals=true,default_missing_value="2",value_enum,
        requires_all = ["wide_experts", "gpu_prompt_groups"], conflicts_with_all = ["split_mmq","indexed_mmq","paired_mmq"])]
    pub(super) reuse_prefill: Option<crate::resident::reuse::Schedule>,
    /// Pair IQ4_XS or K-quant gate/up in one static 64-column kernel (experimental).
    #[arg(long, requires_all = ["wide_experts", "gpu_prompt_groups"], conflicts_with_all = ["split_mmq","indexed_mmq"])]
    pub(super) paired_mmq: bool,
    /// Report per-kernel submission time and launch counts without GPU fences.
    #[arg(long)]
    pub(super) kernel_costs: bool,
    /// Diagnose per-kernel completion time with stream fences. Distorts throughput.
    #[arg(long, conflicts_with = "kernel_costs")]
    pub(super) sync_kernel_costs: bool,
    /// Sample verification GPU timestamps every N windows and count mapped expert reads.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..), conflicts_with_all = ["kernel_costs","sync_kernel_costs"])]
    pub(super) verify_costs: Option<u32>,
    /// Timestamp compute kernels per prompt tile. Adds a readback after each tile.
    #[arg(long, conflicts_with_all = ["verify_costs","kernel_costs","sync_kernel_costs"])]
    pub(super) prefill_costs: bool,
    /// Group 16/32/64-column K-quant expert tiles by width (experimental).
    #[arg(long, requires_all = ["wide_experts", "gpu_prompt_groups"])]
    pub(super) split_mmq: bool,
    /// Read packed token blocks directly for IQ4_XS or K-quant gate/up (experimental).
    #[arg(long, requires_all = ["wide_experts", "gpu_prompt_groups"])]
    pub(super) indexed_mmq: bool,
    /// Experimentally lend spare GPU memory to extra temporary experts during decode.
    #[arg(long)]
    pub(super) dynamic_experts: bool,
    /// Use and update per-model aggregate prompt expert counts in LOCALAPPDATA.
    #[arg(long)]
    pub(super) expert_history: bool,
    #[cfg(feature = "matrix-trial")]
    #[arg(skip)]
    pub(super) implicit_preload: bool,
    /// Load the hottest logical experts straight into the current GPU allocation.
    #[cfg(feature = "matrix-trial")]
    #[arg(long, requires = "expert_history")]
    pub(super) preload_experts: bool,
    /// Overlap independent reads from the same verified file during startup.
    #[cfg(feature = "matrix-trial")]
    #[arg(long, requires = "preload_experts")]
    pub(super) preload_parallel: bool,
    /// Stage complete mapped expert tensors during full single-shard verification.
    #[cfg(feature = "matrix-trial")]
    #[arg(long, requires = "preload_parallel")]
    pub(super) preload_stream: bool,
    /// Retry a recently successful smaller tile immediately, then verify live bandwidth.
    #[cfg(feature = "matrix-trial")]
    #[arg(long, requires = "preload_experts")]
    pub(super) preload_resume: bool,
    /// Also learn committed decode routes. Cap their influence at this many prompt rows.
    #[cfg(feature = "matrix-trial")]
    #[arg(long, requires = "preload_experts", value_parser = clap::value_parser!(u32).range(1..=4096))]
    pub(super) preload_decode_rows: Option<u32>,
    /// Experimentally distribute same-size permanent expert slots using saved routing counts.
    #[arg(long, requires = "expert_history")]
    pub(super) skew_experts: bool,
    /// Select 20 scaled target candidates on-device for penalty-free sampled windows.
    #[arg(long, requires = "mtp")]
    pub(super) gpu_top20: bool,
    /// Sample target logits in VRAM for single rows and verification windows.
    /// Set by a tuned profile, or by the same rule when serve finds none, unless
    /// given. Other models than Qwen4 have it on. Turn it off with
    /// --gpu-sampling=false.
    #[arg(long, value_name = "BOOL", num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub(super) gpu_sampling: Option<bool>,
    /// Record DeltaNet factors and replay only the accepted updates.
    /// Requires a three-image MTP verifier (--mtp-1, --mtp-2, or an automatic
    /// MTP profile) and elastic placement.
    /// Set by a tuned profile, or by the same rule when serve finds none, unless
    /// given. Turn it off with --replay-delta=false.
    #[arg(long, value_name = "BOOL", num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub(super) replay_delta: Option<bool>,
    /// Extend Qwen4 MTP-2 from history or use =adaptive for a third prediction.
    /// Requires Delta replay and no other lookup policy. Adaptive also
    /// allows one more MTP prediction with the indexed adaptive vocabulary.
    #[arg(long, value_enum, num_args = 0..=1, require_equals = true, default_missing_value = "history")]
    pub(super) mtp_copy: Option<mtp::CopyMode>,
    /// Remove this model's local expert counts before serving.
    #[arg(long)]
    pub(super) clear_expert_history: bool,
    #[command(flatten)]
    pub(super) depth: plan::DraftDepth,
    #[command(flatten)]
    pub(super) vocab: crate::resident::mtp::VocabArgs,
    /// Use a compatible DFlash-2 draft GGUF for text generation, or the
    /// directory containing the pinned RadixArk config and Safetensors weights.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, conflicts_with_all=["mtp","no_mtp"])]
    pub(super) dflash2: Option<std::path::PathBuf>,
    /// Pack the Nano BF16 draft matrices as Q8_0 at load time, leaving the target intact.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    pub(super) dflash_q8: bool,
    #[cfg(feature = "dflash-eval")]
    #[arg(skip)]
    pub(super) draft_source: Option<crate::resident::dflash::Source>,
    /// Adapt Qwen4 draft verification to per-turn costs. On Nano, reduce
    /// low-confidence windows and rank expert replicas by recent frequency.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    pub(super) adaptive_window: bool,
    /// Evaluation only. Score a smaller draft vocabulary while recent output fits.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    pub(super) dflash_shortlist: bool,
}

impl Options {
    pub(super) fn direct_draft(&self) -> Option<&std::path::Path> {
        #[cfg(feature = "dflash-eval")]
        {
            self.dflash2.as_deref()
        }
        #[cfg(not(feature = "dflash-eval"))]
        {
            None
        }
    }

    pub(super) fn resolve_direct(&mut self, pack: &Model, args: &clap::ArgMatches) -> Result<()> {
        let draft = self.direct_draft().map(std::path::Path::to_owned);
        self.profile
            .resolve_direct(pack, &mut self.limits, args, draft.as_deref())
    }

    /// Direct workers sample on the device unless told not to.
    pub(super) fn samples_on_device(&self) -> bool {
        self.gpu_sampling != Some(false)
    }

    pub(super) fn apply_spill_fallback(&mut self) {
        // No elastic map may refer to a pageable host address.
        self.elastic_experts = false;
        self.rolling_experts = false;
        self.dynamic_experts = false;
        self.spilled = true;
        self.reuse_prefill = None;
    }

    /// Inspect the DFlash2 checkpoint once, before anything is planned.
    #[cfg(feature = "dflash-eval")]
    pub(super) fn inspect_draft(&mut self) -> Result<()> {
        if let (Some(path), None) = (&self.dflash2, &self.draft_source) {
            let source = crate::resident::dflash::Source::inspect(path)?;
            self.depth.dflash = Some(source.weight_bytes());
            self.limits.profile.dflash_digest = Some(source.digest()?);
            self.draft_source = Some(source);
        }
        Ok(())
    }

    /// Derive the serving switches of a tuned worker, once per process.
    pub(super) fn configure(&mut self) -> Result<()> {
        #[cfg(feature = "dflash-eval")]
        self.inspect_draft()?;
        let tuned = self.limits.profile.active();
        self.spilled = false;
        // Shared prompt tiles mix FP32 expert rows, as the Q8_1 path does. The
        // FP16 path mixes half rows, so its answer would depend on the
        // grouping. A spill gives up the sharing, but keeps this choice.
        self.limits.kernels.q8_prompt |= self.reuse_prefill.is_some();
        self.elastic_experts |= tuned;
        self.validate_resolved()?;
        if tuned {
            self.rolling_experts = !self.limits.balance_experts;
            let saved = self.limits.profile.serving;
            self.tuned = plan::automatic::Serving {
                window_cache: saved.window_cache && self.rolling_experts,
                decode_promote: saved.decode_promote && self.rolling_experts,
                replay_delta: saved.replay_delta && self.depth.two,
                gpu_sampling: saved.gpu_sampling,
            };
            // Unsupported matrix layouts fall through to the ordinary kernel
            // in ExpertLayout. Never override an explicit comparison strategy.
            self.paired_mmq |= self.limits.kernels.gpu_prompt_groups
                && self.limits.kernels.wide_experts
                && !self.split_mmq
                && !self.indexed_mmq
                && self.reuse_prefill.is_none();
        }
        ensure!(
            !self.rolling_experts || self.elastic_experts,
            "--rolling-experts requires --elastic-experts or a tuned profile"
        );
        self.check_copy_mode(tuned)?;
        ensure!(
            !self.serving().decode_promote || self.rolling_experts,
            "--decode-promote requires --rolling-experts or a tuned profile"
        );
        Ok(())
    }

    /// The switches as this worker runs them. A flag wins over the profile,
    /// but none of the expert caches can refer to a pageable address.
    pub(super) fn serving(&self) -> plan::automatic::Serving {
        let cache = |flag: Option<bool>, tuned| !self.spilled && flag.unwrap_or(tuned);
        plan::automatic::Serving {
            window_cache: cache(self.window_cache, self.tuned.window_cache),
            replay_delta: cache(self.replay_delta, self.tuned.replay_delta),
            decode_promote: cache(self.decode_promote, self.tuned.decode_promote),
            // The older candidate list on the device replaces the default.
            gpu_sampling: self
                .gpu_sampling
                .unwrap_or(self.tuned.gpu_sampling && !self.gpu_top20),
        }
    }

    pub(super) fn can_replan(&self) -> bool {
        self.limits.gpu_experts.is_none() && !self.limits.balance_experts && !self.check_bandwidth
    }

    pub(super) fn resolve_prefill(&mut self, supplied: &clap::ArgMatches) {
        let tile_pinned = self.limits.locks.contains("prefill_chunk")
            || plan::tune::pinned(supplied, "prefill_chunk");
        self.auto_prefill &= !tile_pinned;
        // A saved tile may shrink under pressure. Only an explicit wide
        // probe should replace the profile's starting expert count.
        self.allow_smaller_tile = self.auto_gpu_experts.is_some()
            && (self.auto_prefill || self.limits.profile.active())
            && !tile_pinned;
        if self.auto_prefill {
            self.limits.prefill_chunk = if self.auto_gpu_experts.is_some() {
                plan::MAX_TILE
            } else {
                plan::BASE_TILE
            };
        }
    }

    pub(super) fn refresh_mode(&self) -> crate::resident::mtp::RefreshMode {
        self.mtp_refresh.unwrap_or_default()
    }

    pub(super) fn shed_pinned_weights(&mut self) -> bool {
        let changed = self.shed_mapping() || self.limits.mapped_mib != Some(0);
        self.limits.mapped_mib = Some(0);
        changed
    }

    pub(super) fn shed_mapping(&mut self) -> bool {
        std::mem::take(&mut self.limits.map_embedding)
    }

    /// The loan only costs RAM. The planner drops it first, but the server's
    /// own buffers can still be too much for it.
    fn shed_loan(&mut self, error: &anyhow::Error) -> bool {
        error.is::<plan::CapacityExceeded>()
            && !error.is::<plan::GpuShort>()
            && self.limits.profile.automatic_loan
            && std::mem::take(&mut self.limits.kernels.prefill_loan)
    }

    pub(super) fn try_smaller_tile(&mut self) -> bool {
        if !self.allow_smaller_tile {
            return false;
        }
        let rows = self.limits.prefill_chunk.min(self.limits.ctx);
        let Some(next) = [plan::BASE_TILE, plan::BASE_TILE / 2]
            .into_iter()
            .find(|&n| n < rows)
        else {
            return false;
        };
        self.limits.prefill_chunk = next;
        // A narrower tile may borrow where this one could not. A measured
        // profile keeps its choice.
        let l = &mut self.limits;
        if l.profile.automatic_loan && l.profile.planned() {
            l.kernels.prefill_loan = plan::tune::default_loan(self.depth.mode(l), l);
        }
        true
    }

    // Trial counts must not become user locks across verification or reloads.
    pub(super) fn startup_plan<T>(
        &mut self,
        mut check: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<T> {
        loop {
            let fixed = self.limits.gpu_experts;
            self.limits.basin_retry = fixed.is_none() && self.auto_gpu_experts.is_some();
            if self.auto_prefill && self.limits.prefill_chunk > plan::BASE_TILE {
                self.limits.gpu_experts = self.auto_gpu_experts;
            }
            let result = check(self);
            self.limits.gpu_experts = fixed;
            self.limits.basin_retry = false;
            match result {
                Err(e) if self.shed_loan(&e) => {
                    eprintln!("Planning without the prompt loan. {e}");
                }
                Err(e) if e.is::<plan::CapacityExceeded>() && self.try_smaller_tile() => {
                    eprintln!(
                        "Trying {}-row prefill tiles. {e}",
                        self.limits.prefill_chunk
                    );
                }
                result => return result,
            }
        }
    }

    pub(super) fn placement(
        &mut self,
        pack: &Model,
        initial: bool,
    ) -> Result<(plan::Placement, usize, u64)> {
        let mut placement = self.checked_placement(pack)?;
        let Some(max) = self.auto_gpu_experts else {
            return Ok(placement);
        };
        // The ceiling can move a substantial suffix into RAM. Check that
        // cost within the tile retry, including the server's own buffers.
        if placement.0.gpu_experts > max as usize {
            self.limits.gpu_experts = Some(max);
            placement = self.checked_placement(pack)?;
        }
        // A saved count already passed this machine's read scan and a full
        // decode probe at the same load margin. Keep it on the first load.
        // The checks after allocation still handle new memory pressure.
        let measured = self.limits.profile.measured(placement.0.gpu_experts);
        if initial && !measured {
            let live = hip::readings()?;
            let bytes = plan::GpuPressure::default().initial_release(
                live.dxgi_budget,
                live.dxgi_used,
                placement.0.gpu_required,
            );
            if bytes > 0 {
                let tensors = &pack.inventory.tensors;
                let count = placement.0.gpu_experts;
                let floor = plan::host_floor(tensors, count, placement.2)?;
                let next = plan::release(tensors, count, bytes)?.max(floor);
                if next < count {
                    self.limits.gpu_experts = Some(next as u32);
                    match self.checked_placement(pack) {
                        Ok(adjusted) => {
                            eprintln!(
                                "Reserving DXGI headroom before load with {next} GPU experts (was {count})."
                            );
                            placement = adjusted;
                        }
                        // A concurrent RAM allocation may consume the spare
                        // between readings. Recheck the original safe count.
                        Err(e) if e.is::<plan::CapacityExceeded>() => {
                            self.limits.gpu_experts = Some(count as u32);
                            placement = self.checked_placement(pack)?;
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        Ok(placement)
    }

    pub(super) fn reuse_width(&self) -> usize {
        self.reuse_prefill
            .map_or(1, crate::resident::reuse::Schedule::width)
    }

    pub(super) fn checked_placement(&self, pack: &Model) -> Result<(plan::Placement, usize, u64)> {
        let limits = &self.limits;
        let (plan, threads) = plan::for_request(pack, limits, self.depth, None)?;
        ensure!(
            !self.elastic_experts || plan.reserve.prefill_tile >= 128,
            "elastic experts require at least 128 staging rows"
        );
        let needed = plan.host_required
            + plan::balance::server_overhead(plan.reserve.mutable_bytes(), self.elastic_experts)
            // Streamed prompts already reserve one decoded PLE tile.
            + (self.reuse_width() as u64 - 1) * plan.reserve.prefill_tile * 2048 * 4;
        let available = limits.host_available(hip::readings()?.host_free, 0)?;
        ensure!(
            available >= needed,
            plan::CapacityExceeded(format!(
                "insufficient host memory for server, need {needed} bytes after headroom"
            ))
        );
        Ok((plan, threads, available - needed))
    }
}
