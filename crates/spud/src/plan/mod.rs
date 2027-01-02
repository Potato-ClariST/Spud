//! Capacity model for the resident decoder. No allocation or benchmark implied.
use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use serde::Serialize;
use serde_json::{Value, json};
use spud_format::{
    Tensor,
    graph::{Role, VOCAB},
};
use spud_reference::Model;
use std::path::PathBuf;

const MIB: u64 = 1 << 20;
const SLAB_ALIGN: u64 = 256;
/// Each tensor owns its trailing padding. The sum is independent of slab breaks.
pub(crate) fn slab_stride(bytes: u64) -> Result<u64> {
    bytes
        .checked_next_multiple_of(SLAB_ALIGN)
        .context("aligned tensor size overflow")
}

#[test]
fn slab_stride_is_checked_and_includes_trailing_padding() {
    assert_eq!(
        [0, 12, 36, 256, 257].map(|n| slab_stride(n).unwrap()),
        [0, 256, 256, 256, 512]
    );
    assert!(slab_stride(u64::MAX).is_err());
}
// Sequential projector reads, FP32 expansion, patch activations, image
// decoder, queued requests and retained prompt embeddings.
pub const VISION_HOST: u64 = 512 * MIB;
pub const NGRAM_BYTES: u64 = 2 * 65536 * 4;
pub(crate) const DEFAULT_HOST_HEADROOM_MIB: u64 = 2048;
/// DXGI bytes `serve` keeps free before it reloads with fewer experts.
#[cfg(feature = "hip")]
pub(crate) const MIN_GPU_MARGIN_MIB: u64 = GpuPressure::MIN_FREE / MIB;
pub(crate) const DEFAULT_PLE_DEPTH: u32 = 16;
// Bound a single HIP submission and pinned allocation even if the user
// requests a larger logical prefill window.
// The packer splits the worst case of 65,536 routed pairs across launches.
pub const MAX_TILE: u64 = 8192;
// The largest tile that keeps the original 4K scratch reservation.
#[cfg(any(test, feature = "hip"))]
pub const BASE_TILE: u64 = 4096;
// Only budget errors may trigger automatic tile fallback.
#[derive(Debug)]
pub(crate) struct CapacityExceeded(pub String);

impl std::fmt::Display for CapacityExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CapacityExceeded {}

/// Added to `CapacityExceeded` when only VRAM is short, by this many bytes.
/// Fewer GPU experts fix that. They would make a RAM shortage worse.
#[derive(Debug)]
pub(crate) struct GpuShort(pub u64);

impl std::fmt::Display for GpuShort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the plan needs {} MiB more VRAM", self.0.div_ceil(MIB))
    }
}
pub const EXCHANGE_FLOATS: u64 = 2048 + 256 + 8 * 2048 + 16;
const COUNT: usize = 40 * 256;
#[cfg(feature = "hip")]
pub(crate) mod automatic;
pub mod balance;
pub(crate) mod basin;
mod capacity;
mod explain;
mod layout;
pub(crate) mod memory;
pub(crate) use layout::KvRows;
#[cfg(feature = "hip")]
pub(crate) mod locks;
pub(crate) mod nemochonk;
mod policy;

#[cfg(feature = "dflash-eval")]
pub(crate) use policy::draft_retry_mib;
mod spill;
pub(crate) mod tiers;
pub(crate) mod tile;
pub(crate) mod transformer;
#[cfg(feature = "hip")]
pub(crate) use policy::GpuPressure;
pub(crate) use policy::{default_threads, gpu_cap};
#[cfg(feature = "hip")]
pub(crate) use tiers::reference_plan;
pub mod profile;
pub(crate) mod qwen4_attention;
mod report;
mod shadow;
#[cfg(any(feature = "hip", test))]
pub(crate) mod slots;
pub(crate) mod workspace;
use report::calculate;
#[cfg(feature = "hip")]
pub(crate) mod tune;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CpuActivations {
    Fp32,
    #[value(name = "q8-k")]
    #[serde(rename = "q8-k")]
    Q8K,
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum KvValue {
    #[default]
    Q8,
    Q4,
    Nvfp4,
}

impl KvValue {
    pub const fn key(self) -> &'static str {
        match self {
            Self::Q8 | Self::Q4 => "q8",
            Self::Nvfp4 => "nvfp4",
        }
    }

    /// The current Qwen4 cache packs two 256-element heads on each side.
    fn layout(self) -> layout::KvLayout {
        use layout::Encoding::*;
        let (key, value) = match self {
            Self::Q8 => (Q8, Q8),
            Self::Q4 => (Q8, Q4),
            Self::Nvfp4 => (Nvfp4, Nvfp4),
        };
        layout::KvLayout {
            heads: qwen4_attention::KV_HEADS as u64,
            width: qwen4_attention::WIDTH as u64,
            key,
            value,
            alignment: 1,
        }
    }

    pub fn row_bytes(self) -> usize {
        let (k, v) = self.layout().bytes(1).expect("valid Qwen4 KV geometry");
        (k + v) as usize
    }
}

/// CLI defaults target gfx1201. The zeroed Default is for reference fixtures.
#[derive(Args, Clone, Copy, Default, Serialize)]
pub struct Kernels {
    // Accept older command lines without making the architecture a user choice.
    #[arg(long, hide = true, default_value_t = true)]
    pub rdna4: bool,
    /// Target values. The MTP draft stays Q8/Q8.
    #[arg(long, value_enum, default_value = "q8")]
    pub kv_v: KvValue,
    /// Load eight adjacent KV codes together in the RDNA4 attention kernel.
    #[arg(long)]
    pub packed_kv: bool,
    /// Run nonresident Qwen4 experts on the CPU instead of the GPU.
    #[arg(long, conflicts_with_all = ["stream_experts", "device_routing"])]
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cpu_experts: bool,
    /// Stream overflow weights during large RDNA4 prompt tiles.
    #[arg(long)]
    pub stream_experts: bool,
    /// Select the top eight prompt scores on GPU for streamed tiles.
    #[arg(long, requires = "stream_experts")]
    pub compact_routing: bool,
    /// Build prompt MMQ groups and inverse route indices on GPU for streamed tiles.
    #[arg(long, requires = "stream_experts", conflicts_with = "compact_routing")]
    pub gpu_prompt_groups: bool,
    /// Enlarge cold prompt tiles using uncommitted Q8 cache space. The optimizer
    /// measures it unless set. When serve finds no profile, it is on if the
    /// cache can lend enough. Turn it off with --prefill-loan=false.
    #[arg(long, value_name = "BOOL", action = clap::ArgAction::Set, num_args = 0..=1, require_equals = true,
        default_value_t = false, default_missing_value = "true")]
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub prefill_loan: bool,
    /// Replay experiment only. Allows GPU softmax drift in grouped prompt routing.
    #[cfg_attr(feature = "replay", arg(long, requires = "gpu_prompt_groups"))]
    #[cfg_attr(not(feature = "replay"), arg(skip))]
    pub gpu_prompt_softmax: bool,
    /// Upload the first missing expert batch before starting the resident experts.
    #[arg(long, requires = "stream_experts")]
    pub early_stage: bool,
    /// Prefetch consecutive host expert groups during attention on long tiles.
    #[arg(long, requires_all = ["gpu_prompt_groups", "device_routing", "stage_16"], conflicts_with = "host_gather")]
    pub prefetch_experts: bool,
    /// Stage up to sixteen touched expert triples per transfer instead of eight.
    #[arg(long = "stage-16", requires = "stream_experts")]
    pub stage_16: bool,
    /// Gather pinned overflow experts on the CPU before each transfer,
    /// instead of copying them directly to the device.
    #[arg(long, requires = "stream_experts")]
    pub host_gather: bool,
    /// Use 64-column expert MMQ for streamed tiles of at least 128 tokens.
    #[arg(long, requires = "stream_experts")]
    pub wide_experts: bool,
    /// Compute nonresident experts of 2–127-row tiles on the CPU, as before
    /// streamed short tiles. Results then depend on the expert placement.
    #[arg(long, requires = "stream_experts")]
    pub cpu_short_tiles: bool,
    /// Keep the serial FP32 recurrence for comparison with the WMMA scan.
    #[arg(long)]
    pub fp32_scan: bool,
    /// Run long prompt tiles on the earlier Q8 matrix kernels instead of the
    /// FP16 ones, including when applying a saved profile. Slower, and answers
    /// then match builds without the FP16 kernels.
    // Always recorded, so that a missing value means one of those builds.
    #[arg(long)]
    pub q8_prompt: bool,
    /// Fuse single-token RDNA4 operators, overlap experts and select greedy IDs on GPU.
    #[arg(long)]
    pub fused_decode: bool,
    /// Use FP16 WMMA page scores for prompt tiles of at least 128 rows (RDNA4 default).
    #[arg(
        long,
        conflicts_with = "exact_scores",
        default_value_t = true,
        default_value_if("exact_scores", "true", "false")
    )]
    pub wmma_scores: bool,
    /// Route decode on GPU and read overflow experts from pinned RAM with Q8_1 activations.
    #[arg(long, requires = "fused_decode")]
    pub device_routing: bool,
}

impl Kernels {
    /// The parser cannot check a switch that takes a value, since it would
    /// also reject it when it is given as false.
    pub fn reject_conflicts(&self) -> Result<()> {
        ensure!(
            !self.prefill_loan || !self.cpu_short_tiles,
            "--prefill-loan cannot be used with --cpu-short-tiles"
        );
        Ok(())
    }

    pub fn stage_slots(self) -> usize {
        if self.prefetch_experts {
            2 * STAGE_SLOTS
        } else {
            STAGE_SLOTS
        }
    }

    pub fn stage_triples(self) -> usize {
        if self.stage_16 { 16 } else { 8 }
    }
}

pub(crate) use spud_format::staging;
/// Only reference triples have a CPU short-tile kernel. A single row
/// always follows the decode path, without staging.
pub(crate) use staging::stage_tile;

/// Expert staging slots, used in turn. Slot `i` copies on stream
/// `i % COPY_STREAMS`, so two batches copy at once and the rest queue in
/// order behind them. At 32K, one copy stream was slower than two, and a
/// stream per slot was slower still, most likely because it splits PCIe
/// across every queued batch and the batch needed first arrives later.
pub const STAGE_SLOTS: usize = 4;
pub const COPY_STREAMS: usize = 2;

// Each slot holds whole triples and the worst-case route table.
// A token can touch only eight experts. Every additional nonempty run
// can contribute at most one partial 16-column descriptor.
pub fn stage_bytes(tile: usize, triple_bytes: usize, capacity: usize) -> usize {
    let descriptors = (capacity * tile.div_ceil(16)).min((8 * tile).div_ceil(16) + capacity - 1);
    let metadata = (8 * tile + 3 * descriptors) * 4;
    // Each slot starts directly after the previous one. Keep its vector loads aligned.
    STAGE_SLOTS * (capacity * triple_bytes + metadata.max(65536).next_multiple_of(32))
}

mod cli;
mod hardware;
#[cfg(feature = "matrix-trial")]
pub(crate) mod hotset;
mod placement;
pub use cli::*;
#[cfg(feature = "hip")]
pub(crate) use hardware::startup_capacity;
use hardware::*;
pub use placement::*;
struct Planner<'a> {
    kernels: Kernels,
    cpu_activations: CpuActivations,
    weights: &'a Weights,
    budget: &'a Budgets,
    chunk: u64,
    pub threads: u64,
    fixed: Option<usize>,
}

// Only the ordinary plan command can continue after the initial capacity
// check. Defaults are already in place. calculate() uses fresh readings,
// includes elastic server overhead and owns the report and final exit status.
#[cfg(any(feature = "hip", test))]
fn plan_defaults(profile: &mut profile::State, prepared: Result<()>) -> Result<()> {
    match prepared {
        Err(e) if profile.status == "tuning" && e.is::<CapacityExceeded>() => {
            profile.status = "default";
            Ok(())
        }
        result => result,
    }
}

pub fn run(mut args: Options, supplied: &clap::ArgMatches) -> Result<()> {
    args.limits.kernels.reject_conflicts()?;
    #[cfg(feature = "hip")]
    locks::Locks::apply(&mut args.limits, supplied)?;
    // Keep a single stdout document even when tuning or placement fails.
    let mut report = Value::Null;
    let opened = if args.simulate_gpu_mib.is_some()
        && (args.limits.nc_mtp.is_none() || args.limits.no_mtp)
    {
        Model::describe(&args.limits.model, args.limits.ple.as_deref())
    } else {
        args.limits.open_model(false)
    };
    let opened = opened.and_then(|m| args.limits.companion(m));
    let (pack, mut result) = match opened {
        Ok(pack) => {
            let outcome = plan(&pack, &mut args, supplied, &mut report);
            (Some(pack), outcome)
        }
        Err(error) => (None, Err(error)),
    };
    if args.explain {
        result = explain::attach(&mut report, pack.as_ref(), &args, result);
    }
    if !report.is_null() {
        if args.json {
            println!("{report}");
        } else {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    result
}

fn plan(
    pack: &Model,
    args: &mut Options,
    supplied: &clap::ArgMatches,
    report: &mut Value,
) -> Result<()> {
    args.limits.family_defaults(&pack.spec, supplied);
    #[cfg(feature = "dflash-eval")]
    ensure!(
        !args.dflash_q8 || pack.spec.is_nemochonk(),
        "--dflash-q8 requires a Nano BF16 draft"
    );
    if let Some(path) = args.limits.mmproj.as_deref() {
        #[cfg(feature = "hip")]
        crate::resident::check_projector(path, &pack.spec)?;
        #[cfg(not(feature = "hip"))]
        anyhow::bail!("external projector {} requires HIP", path.display());
    }
    if !pack.spec.is_qwen4() {
        #[cfg(feature = "hip")]
        if args.simulate_gpu_mib.is_none()
            && (pack.spec.is_nemochonk() || pack.spec.dense_rules.is_some())
        {
            #[cfg(feature = "dflash-eval")]
            let draft = args.dflash2.as_ref().and_then(|p| p.as_deref());
            #[cfg(not(feature = "dflash-eval"))]
            let draft = None;
            args.profile
                .resolve_direct(pack, &mut args.limits, supplied, draft)?;
        }
        #[cfg(feature = "dflash-eval")]
        if let Some(draft) = &args.dflash2 {
            let path = draft
                .as_deref()
                .context("direct --dflash2 requires a checkpoint path")?;
            if pack.spec.is_nemochonk() {
                crate::resident::nemochonk::flash::configure(
                    path,
                    pack,
                    &mut args.limits,
                    args.dflash_q8,
                )?;
            } else {
                let source = crate::resident::transformer::flash::Source::inspect(path, pack)?;
                source.configure(&mut args.limits)?;
            }
        }
        tiers::report(pack, args, report)?;
        if let Some(key) = &args.limits.profile.key {
            report["profile_key"] = serde_json::json!(key);
            let l = &args.limits;
            let replanned =
                l.auto_tile && l.profile.active() && report["prefill_chunk"] != l.prefill_chunk;
            report["profile_status"] = serde_json::json!(if replanned {
                "replanned"
            } else {
                l.profile.status
            });
        }
        return Ok(());
    }
    #[cfg(feature = "dflash-eval")]
    {
        use crate::resident::dflash::{PINNED_BYTES, Source};
        args.depth.dflash = match &args.dflash2 {
            Some(Some(path)) => {
                let source = Source::inspect(path)?;
                #[cfg(feature = "hip")]
                {
                    args.limits.profile.dflash_digest = Some(source.digest()?);
                }
                Some(source.weight_bytes())
            }
            Some(None) => Some(PINNED_BYTES as u64),
            None => None,
        };
    }
    #[cfg(feature = "hip")]
    if args.tune {
        args.profile.no_profile = true;
    }
    if args.simulate_gpu_mib.is_none() {
        args.profile
            .resolve(pack, &mut args.limits, &mut args.depth, supplied)?;
    }
    #[cfg(feature = "hip")]
    if args.tune {
        let proposal = tune::plan_panel(
            pack,
            &mut args.limits,
            &mut args.depth,
            supplied,
            (args.json || args.explain).then_some(&mut *report),
        )?;
        args.limits.profile.tuning = Some(proposal);
    } else {
        let prepared = tune::default_on_miss(pack, &mut args.limits, &mut args.depth, supplied);
        plan_defaults(&mut args.limits.profile, prepared)?;
    }
    let tuned = args.limits.profile.active();
    calculate(
        pack,
        &args.limits,
        Some((args, report)),
        args.depth,
        args.protected_tokens,
        tuned,
    )
    .map(|_| ())
}

#[cfg(all(test, feature = "hip"))]
pub fn resident(pack: &Model, limits: &Limits) -> Result<(Placement, usize)> {
    calculate(pack, limits, None, DraftDepth::default(), None, false)
}

#[cfg(feature = "hip")]
pub fn for_request(
    pack: &dyn spud_reference::WeightSource,
    limits: &Limits,
    depth: DraftDepth,
    end: Option<usize>,
) -> Result<(Placement, usize)> {
    calculate(
        pack,
        limits,
        None,
        depth,
        end.filter(|_| limits.balance_experts).map(|n| n as u64),
        end.is_none(),
    )
}

#[cfg(all(test, feature = "hip"))]
pub fn check_extra(limits: &Limits, plan: &Placement, gpu: u64, host: u64) -> Result<()> {
    let live = Budgets::new(limits, None)?;
    ensure!(
        plan.gpu_required + gpu <= live.gpu_available,
        "insufficient GPU space for probe"
    );
    ensure!(
        plan.host_required + host <= live.host_available,
        "insufficient RAM for probe"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
