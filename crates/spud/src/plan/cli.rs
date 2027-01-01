use super::*;
#[derive(Args)]
pub struct Limits {
    /// Use fully resident target KV even when paging would fit more GPU experts.
    #[arg(long)]
    pub no_basin: bool,
    /// An automatic retry ceiling is not a manual expert lock.
    #[arg(skip)]
    pub(crate) basin_retry: bool,
    #[cfg(feature = "hip")]
    #[arg(skip)]
    pub(crate) locks: locks::Locks,
    /// Use FP32 sparse page scores, including when applying a saved profile.
    #[arg(long)]
    pub exact_scores: bool,
    /// Draft from previous text, alone or alongside --mtp-2.
    #[arg(long, conflicts_with = "one")]
    pub ngram: bool,
    /// Try up to five prompt lookup proposals with a six-row verifier.
    #[arg(long="ngram-5",requires="device_routing", conflicts_with_all=["one","ngram"])]
    pub ngram5: bool,
    #[arg(skip)]
    pub mirror_from: Option<usize>,
    /// No prompt tile was requested, so the planner may pick another one.
    #[arg(skip)]
    pub auto_tile: bool,
    #[arg(skip)]
    pub profile: profile::State,
    #[command(flatten)]
    pub kernels: Kernels,
    /// Activation format for CPU expert projections. Q8_K requires AVX2, FMA and F16C.
    #[arg(long, value_enum, default_value = "q8-k")]
    pub cpu_activations: CpuActivations,
    #[arg(long)]
    pub model: PathBuf,
    /// External vision projector for Muse Glimmer or NemoChonk GGUF.
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    /// Device allocation reserved by an inspected external draft.
    #[arg(skip)]
    pub draft_gpu: u64,
    #[cfg(feature = "dflash-eval")]
    #[arg(skip)]
    pub nc_draft: Option<PathBuf>,
    #[cfg(feature = "dflash-eval")]
    #[arg(skip)]
    pub nc_capture: usize,
    /// Page-aligned Q8_0 companion for a direct Qwen4 GGUF.
    #[arg(long)]
    pub ple: Option<PathBuf>,
    /// NemoChonk Nano Q8_0 companion GGUF (plan and serve).
    #[arg(long = "mtp")]
    pub nc_mtp: Option<PathBuf>,
    /// Number of companion proposals per verification window.
    #[arg(long="mtp-depth",default_value_t=1,value_parser=clap::value_parser!(u8).range(1..=4))]
    pub nc_depth: u8,
    /// Run without the embedded Qwen4 MTP block or the NemoChonk companion.
    #[arg(long, conflicts_with = "mtp")]
    pub no_mtp: bool,
    #[arg(long,default_value_t=262144,value_parser=clap::value_parser!(u64).range(1..=1048576))]
    pub ctx: u64,
    /// Target keys. Select nvfp4 for both keys and values together.
    #[arg(long,default_value="q8",value_parser=["q8","nvfp4"])]
    pub kv_k: String,
    /// Prompt tile size. Without one, Qwen4 starts at 512 before tuning. Other
    /// families take up to 2048, NemoChonk up to 8192, as memory allows.
    /// With --q8-prompt they start at 512 and 2048.
    #[arg(long,default_value_t=512,value_parser=clap::value_parser!(u64).range(1..=8192))]
    pub prefill_chunk: u64,
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..=1024))]
    pub threads: Option<u64>,
    /// Maximum simultaneous SSD page reads in a PLE batch.
    #[arg(long,default_value_t=DEFAULT_PLE_DEPTH,value_parser=clap::value_parser!(u32).range(1..=64))]
    pub ple_queue_depth: u32,
    #[arg(long,value_parser=clap::value_parser!(u32))]
    pub gpu_experts: Option<u32>,
    /// Limit mapped weight bytes after applying the live DXGI shared budget.
    #[arg(long)]
    pub mapped_mib: Option<u64>,
    /// Read input embedding rows from mapped RAM to free VRAM for routed experts.
    #[arg(long, requires = "device_routing")]
    pub map_embedding: bool,
    /// Balance permanent and globally ranked expert slots. Use with elastic residency.
    #[arg(long, requires_all = ["stream_experts", "device_routing"])]
    pub balance_experts: bool,
    /// Additional replica slots for a fixed Stage D split, charged to the GPU budget.
    #[arg(long, requires_all = ["balance_experts", "gpu_experts"], value_parser = clap::value_parser!(u32).range(1..))]
    pub dedicated_experts: Option<u32>,
    /// Maximum usable GPU memory, still subject to live budget and free memory.
    #[arg(long)]
    pub gpu_mib: Option<u64>,
    /// Maximum usable host RAM after headroom.
    #[arg(long)]
    pub host_mib: Option<u64>,
    /// Physical RAM to keep free during loading and inference, in MiB.
    #[arg(long, default_value_t = DEFAULT_HOST_HEADROOM_MIB)]
    pub host_headroom_mib: u64,
}

impl Kernels {
    // Account for GPU staging and routing before pricing even an untuned plan.
    // An explicit streaming configuration keeps its own grouping and schedule.
    pub(super) fn gpu_defaults(&mut self) {
        if self.cpu_experts {
            return;
        }
        if !self.stream_experts {
            self.stream_experts = true;
            self.gpu_prompt_groups = true;
            self.wide_experts = true;
            self.stage_16 = true;
            self.early_stage = true;
            self.prefetch_experts = true;
            self.packed_kv = true;
        }
        self.fused_decode = true;
        self.device_routing = true;
    }
}

impl Limits {
    /// Whether the command line and the locks leave the prompt tile open.
    fn open_tile(&self, args: &clap::ArgMatches) -> bool {
        #[cfg(feature = "hip")]
        if self.locks.prefill_chunk.is_some() {
            return false;
        }
        args.value_source("prefill_chunk") == Some(clap::parser::ValueSource::DefaultValue)
    }

    /// The defaults that depend on the family of an opened model. Every
    /// command that plans or loads one calls this.
    pub(crate) fn family_defaults(
        &mut self,
        spec: &spud_format::ModelSpec,
        args: &clap::ArgMatches,
    ) {
        if spec.is_qwen4() {
            self.kernels.gpu_defaults();
        }
        let experts = spec.is_nemochonk();
        if experts {
            self.host_headroom_mib = self.host_headroom_mib.max(DEFAULT_HOST_HEADROOM_MIB);
        }
        if (experts || spec.dense_rules.is_some()) && self.open_tile(args) {
            self.auto_tile = true;
            if experts {
                self.prefill_chunk = 2048;
            }
        }
    }

    pub(crate) fn companion(&self, model: Model) -> Result<Model> {
        if let Some(path) = self.nc_mtp.as_deref()
            && !self.no_mtp
        {
            ensure!(
                self.prefill_chunk >= 5 && self.ctx >= 5,
                "companion requires a tile and context of at least five"
            );
            return model.with_nc_mtp(path);
        }
        Ok(model)
    }

    pub(crate) fn open_model(&self, verify: bool) -> Result<Model> {
        Model::open_with_ple(&self.model, self.ple.as_deref(), verify)
    }

    /// Always apply the host cap to the total requested by this process.
    /// Live free memory already excludes previous allocations.
    pub(crate) fn host_available(&self, free: u64, allocated: u64) -> Result<u64> {
        let safe = free.saturating_sub(mib(self.host_headroom_mib)?);
        let cap = self.host_mib.map(mib).transpose()?.unwrap_or(u64::MAX);
        Ok(safe.min(cap.saturating_sub(allocated)))
    }

    // Look at user intent, not defaults already resolved for this model.
    #[cfg(feature = "hip")]
    pub(super) fn manual_kernels(&self, depth: DraftDepth, args: &clap::ArgMatches) -> bool {
        self.kernels.cpu_experts
            || depth.enabled()
            || ["stream_experts", "packed_kv", "fused_decode", "fp32_scan"]
                .iter()
                .any(|key| tune::pinned(args, key))
    }

    #[cfg(feature = "hip")]
    pub(crate) fn manual_mode(&self, depth: DraftDepth, args: &clap::ArgMatches) -> bool {
        self.manual_kernels(depth, args) || tune::pinned(args, "kv_k") || tune::pinned(args, "kv_v")
    }

    pub fn lookup(&self) -> bool {
        self.ngram || self.ngram5
    }
}

/// Fixed draft depths use the full-vocabulary target verifier.
#[derive(Args, Clone, Copy, Default)]
#[group(id = "mtp", multiple = false)]
pub struct DraftDepth {
    /// Propose at most one token from the native Q4_K or Q5_K draft block.
    #[arg(long = "mtp-1", requires = "device_routing")]
    pub(super) one: bool,
    /// Propose up to two tokens from the native Q4_K or Q5_K draft block.
    #[arg(long = "mtp-2", requires = "device_routing")]
    pub two: bool,
    /// Experimental five-step native MTP chain with a six-row verifier.
    #[arg(long = "mtp-5", requires = "device_routing")]
    pub five: bool,
    #[cfg(feature = "dflash-eval")]
    #[arg(skip)]
    pub dflash: Option<u64>,
}

impl DraftDepth {
    pub fn mode(self, l: &Limits) -> &'static str {
        match (l.lookup(), self.five, self.two, l.ngram5) {
            (true, true, _, _) => "mtp-5+ngram-5",
            (true, _, true, true) => "mtp-2+ngram-5",
            (true, _, true, false) => "mtp-2+ngram",
            (true, _, _, true) => "ngram-5",
            (true, _, _, false) => "ngram",
            _ => self.label(),
        }
    }

    /// Whether to allocate the embedded MTP block.
    pub fn enabled(self) -> bool {
        self.one || self.two || self.five
    }

    pub fn label(self) -> &'static str {
        #[cfg(feature = "dflash-eval")]
        if self.dflash.is_some() {
            return "dflash2";
        }
        if self.one {
            "mtp-1"
        } else if self.two {
            "mtp-2"
        } else if self.five {
            "mtp-5"
        } else {
            "off"
        }
    }
}

#[derive(Args)]
pub struct Options {
    /// Propose safe, unlocked hardware settings for the native benchmark.
    #[cfg(feature = "hip")]
    #[arg(long,conflicts_with_all=["simulate_gpu_mib","balance_experts"])]
    pub(super) tune: bool,
    #[command(flatten)]
    pub(super) profile: profile::Options,
    #[command(flatten)]
    pub(crate) limits: Limits,
    #[command(flatten)]
    pub(super) depth: DraftDepth,
    /// Budget a DFlash2 draft without loading it. Takes the same path as
    /// `serve --dflash2`, or assumes the pinned BF16 checkpoint without one.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, value_name="PATH", num_args=0..=1, conflicts_with_all=["mtp","no_mtp"])]
    pub(super) dflash2: Option<Option<std::path::PathBuf>>,
    /// Pack the Nano BF16 draft matrices as Q8_0 at load time, leaving the target intact.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    pub(super) dflash_q8: bool,
    /// Select the placement measured with adaptive verification.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    pub(super) adaptive_window: bool,
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    pub(super) dflash_shortlist: bool,
    /// Protect this many prompt plus output positions when previewing elastic placement.
    #[arg(long, requires = "balance_experts", value_parser=clap::value_parser!(u64).range(1..=1048576))]
    pub(super) protected_tokens: Option<u64>,
    /// Hypothetical available VRAM and RAM in MiB, bypass device queries.
    #[arg(long, requires = "simulate_host_mib")]
    pub(super) simulate_gpu_mib: Option<u64>,
    #[arg(long, requires = "simulate_gpu_mib")]
    pub(super) simulate_host_mib: Option<u64>,
    /// Shared-memory budget for simulated Windows planning.
    #[arg(long, requires = "simulate_host_mib")]
    pub(super) simulate_shared_mib: Option<u64>,
    /// Compare layer-by-layer memory accounting to the active placement.
    #[arg(long)]
    pub(super) audit_memory: bool,
    /// Explain pack, static kernel and capacity checks without verifying or running weights.
    #[arg(long)]
    pub(super) explain: bool,
    #[arg(long)]
    pub(super) json: bool,
}
