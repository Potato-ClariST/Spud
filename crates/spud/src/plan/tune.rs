//! Generate a one-variable-at-a-time panel that fits one shared worker.
use super::*;
use clap::{ArgMatches, parser::ValueSource};

pub(crate) fn pinned(args: &ArgMatches, key: &str) -> bool {
    args.value_source(key) == Some(ValueSource::CommandLine)
}

/// Room for a small prompt, the decode probe and the final sanity checks.
pub(crate) const MIN_CTX: u64 = 1024;

fn candidates(base: u64, variants: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut out = vec![base];
    for v in variants {
        if !out.contains(&v) && out.len() < 3 {
            out.push(v);
        }
    }
    out
}

// Resolve this only after the startup tuner has had a chance to publish
// its profile. Explicit manual kernels, depths and --no-profile bypass it.
pub(crate) fn default_on_miss(
    pack: &Model,
    l: &mut Limits,
    depth: &mut DraftDepth,
    args: &ArgMatches,
) -> Result<()> {
    if matches!(l.profile.status, "missing" | "invalid" | "precision")
        && l.ctx >= 128
        && (128..=MAX_TILE).contains(&l.prefill_chunk)
        && !pinned(args, "cpu_activations")
    {
        let automatic = l.gpu_experts.is_none();
        prepare(pack, l, depth, args)?;
        // A planner suggestion may become stale during integrity checks.
        // Allow live replanning while leaving explicit user counts untouched.
        if automatic {
            l.profile.experts = l.gpu_experts.take();
        }
        l.profile.status = "default";
    }
    Ok(())
}

pub(crate) fn panel(
    pack: &Model,
    l: &mut Limits,
    depth: &mut DraftDepth,
    args: &ArgMatches,
    json_output: bool,
) -> Result<Value> {
    // The benchmark CLI still emits its own trial failure immediately.
    let mut report = Value::Null;
    let result = plan_panel(pack, l, depth, args, json_output.then_some(&mut report));
    if !report.is_null() {
        println!("{report}");
    }
    result
}

pub(super) fn plan_panel(
    pack: &Model,
    l: &mut Limits,
    depth: &mut DraftDepth,
    args: &ArgMatches,
    failure: Option<&mut Value>,
) -> Result<Value> {
    let min_ctx = MIN_CTX;
    if l.ctx < min_ctx {
        if let Some(report) = failure {
            *report = json!({"schema":1,"profile_key":l.profile.key,"fits":false,"ctx":l.ctx,
                "error":"tuning_context_too_small","min_ctx":min_ctx,"alternatives":[{"ctx":min_ctx}]});
        }
        bail!(
            "tuning workload requires at least {min_ctx} context positions, got {}",
            l.ctx
        );
    }
    prepare_inner(pack, l, depth, args, failure, Some(min_ctx))
}

pub(crate) fn prepare(
    pack: &Model,
    l: &mut Limits,
    depth: &mut DraftDepth,
    args: &ArgMatches,
) -> Result<Value> {
    prepare_inner(pack, l, depth, args, None, None)
}

/// Elastic serving buffers come out of RAM in every caller. Unlocked trials
/// also stop where `serve` would shrink the first load, so a winning count
/// starts at the count that was measured.
fn prepare_budget(budget: &mut Budgets, trials: bool, fixed: Option<u32>) -> Result<()> {
    budget.host_available = budget
        .host_available
        .saturating_sub(balance::host_overhead(true));
    if trials && fixed.is_none() {
        let read = |key: &str| {
            budget.readings[key]
                .as_u64()
                .with_context(|| format!("missing live {key} reading"))
        };
        let shortfall = GpuPressure::default().initial_release(
            read("dxgi_budget")?,
            read("dxgi_used")?,
            budget.gpu_available,
        );
        budget.gpu_available -= shortfall;
    }
    Ok(())
}

fn check_baseline(baseline: &Placement, trials: bool) -> Result<()> {
    if !baseline.fits() {
        let reason = format!(
            "base tuning plan exceeds GPU by {} bytes and host by {} bytes",
            baseline.gpu_deficit, baseline.host_deficit
        );
        if trials {
            // Explicit trials have their own workload and JSON diagnostics.
            bail!(reason);
        }
        bail!(CapacityExceeded(reason));
    }
    Ok(())
}

/// Give up the prompt loan, tile rows, expert prefetch and then the mapped
/// embedding until the base plan fits. A saved profile must carry every one
/// of these choices.
/// Explicit counts and locked options stay intact under memory pressure.
pub(super) fn relax(
    l: &mut Limits,
    weights: &mut Weights,
    tensors: &[Tensor],
    budget: &Budgets,
    threads: u64,
    pinned: impl Fn(&str) -> bool,
) -> Result<()> {
    let place = |l: &Limits, weights: &Weights| {
        Planner {
            kernels: l.kernels,
            chunk: l.prefill_chunk,
            weights,
            budget,
            threads,
            cpu_activations: l.cpu_activations,
            fixed: l.gpu_experts.map(|n| n as usize),
        }
        .place(l.ctx)
    };
    // The loan borrows cache that is there anyway and only costs RAM.
    if place(l, weights).host_deficit > 0 && !pinned("prefill_loan") {
        l.kernels.prefill_loan = false;
    }
    let fits = |l: &Limits, weights: &Weights| place(l, weights).fits();
    if !pinned("prefill_chunk") {
        for rows in [2048, 1024, 512, 256, 128] {
            if fits(l, weights) {
                return Ok(());
            }
            l.prefill_chunk = l.prefill_chunk.min(rows);
        }
    }
    if !fits(l, weights) && !pinned("prefetch_experts") {
        l.kernels.prefetch_experts = false;
    }
    if !fits(l, weights) && !pinned("map_embedding") {
        weights.price_embedding(tensors, false)?;
        l.map_embedding = !fits(l, weights);
        weights.price_embedding(tensors, l.map_embedding)?;
    }
    Ok(())
}

fn prepare_inner(
    pack: &Model,
    l: &mut Limits,
    depth: &mut DraftDepth,
    args: &ArgMatches,
    failure: Option<&mut Value>,
    min_trial_ctx: Option<u64>,
) -> Result<Value> {
    ensure!(
        !l.kernels.cpu_experts,
        "GPU tuning cannot use --cpu-experts"
    );
    l.profile.tuning = None;
    l.profile.tuning_budget = None;
    l.profile.expert_range = None;
    ensure!(
        (!l.ngram || depth.two || min_trial_ctx.is_none())
            && !l.ngram5
            && !depth.five
            && !l.balance_experts
            && !depth.one
            && !l.kernels.compact_routing,
        "tuning uses fixed placement with adaptive MTP-2, DFlash2 or no draft"
    );
    ensure!(
        l.ctx >= 128,
        "tuning requires at least 128 context positions"
    );
    ensure!(
        depth.label() != "dflash2"
            || ((2048..=262144).contains(&l.ctx)
                && l.kernels.kv_v == KvValue::Q8
                && l.kv_k == "q8"),
        "DFlash2 needs 2K to 256K context and Q8/Q8 KV"
    );
    let locks = l.locks;
    let pinned = |name| locks.contains(name) || pinned(args, name);
    if !pinned("prefill_chunk") {
        l.prefill_chunk = l.ctx.min(BASE_TILE);
    }
    ensure!(
        (128..=MAX_TILE).contains(&l.prefill_chunk),
        "tuning needs 128..={MAX_TILE} prefill rows"
    );
    let (logical, physical) = crate::hardware::cores();
    let threads = *l.threads.get_or_insert(physical);
    ensure!(
        threads <= logical,
        "tuning thread count exceeds available processors"
    );
    // The tuned kernels replace the given ones below.
    l.kernels.reject_conflicts()?;
    let prefill_loan = pinned("prefill_loan").then_some(l.kernels.prefill_loan);
    l.kernels = automatic::streamed(l.kernels.kv_v, l.exact_scores, l.kernels);
    l.map_embedding = l.kernels.device_routing;
    l.cpu_activations = CpuActivations::Q8K;
    let mode = profile::speculation(pack.inventory.features.mtp, l, *depth);
    profile::activate(mode, l, depth);
    l.profile.automatic_loan = prefill_loan.is_none() && min_trial_ctx.is_none();
    let first_tile = l.prefill_chunk;
    l.kernels.prefill_loan = prefill_loan.unwrap_or_else(|| default_loan(mode, l));
    l.profile.serving = automatic::serving(mode);
    l.profile.status = "tuning";
    let mut weights = Weights::from_tensors(&pack.inventory.tensors)?;
    weights.price_embedding(&pack.inventory.tensors, l.map_embedding)?;
    weights.ngram = l.ngram;
    if depth.enabled() {
        weights.active_mtp = std::mem::take(&mut weights.inactive_mtp);
    }
    #[cfg(feature = "dflash-eval")]
    {
        weights.dflash = depth.dflash;
    }
    let mut budget = Budgets::new(l, None)?;
    let auto_experts = l.gpu_experts.is_none();
    prepare_budget(&mut budget, min_trial_ctx.is_some(), l.gpu_experts)?;
    weights.shared = Some(spill::Shared::new(&budget, l, None)?);
    relax(
        l,
        &mut weights,
        &pack.inventory.tensors,
        &budget,
        threads,
        |name: &str| locks.contains(name) || self::pinned(args, name),
    )?;
    let mut planner = Planner {
        kernels: l.kernels,
        cpu_activations: l.cpu_activations,
        weights: &weights,
        budget: &budget,
        chunk: l.prefill_chunk,
        threads,
        fixed: l.gpu_experts.map(|v| v as usize),
    };
    if min_trial_ctx.is_none()
        && auto_experts
        && !pinned("prefill_chunk")
        && planner.chunk == BASE_TILE
    {
        planner.chunk = automatic::prompt_tile(BASE_TILE, l.ctx.min(MAX_TILE), |chunk| {
            let p = Planner { chunk, ..planner }.place(l.ctx);
            p.fits().then_some(p.gpu_expert_bytes)
        });
        l.prefill_chunk = planner.chunk;
    }
    // The answer depends on the tile. A narrower one may borrow where the
    // first could not, if RAM allows it.
    if prefill_loan.is_none() && l.prefill_chunk != first_tile {
        let loan = default_loan(mode, l);
        let kernels = Kernels {
            prefill_loan: loan,
            ..l.kernels
        };
        if !loan || (Planner { kernels, ..planner }).place(l.ctx).fits() {
            l.kernels = kernels;
            planner.kernels = kernels;
        }
    }
    let mut out = json!({});
    let mut baseline = planner.place(l.ctx);
    // A pageable suffix leaves no pool to borrow from, so no RAM is due for it.
    if prefill_loan.is_none() && l.kernels.prefill_loan && baseline.has_spill() {
        l.kernels.prefill_loan = false;
        planner.kernels.prefill_loan = false;
        baseline = planner.place(l.ctx);
    }
    baseline.ple_queue_depth = l.ple_queue_depth;
    if !baseline.fits()
        && let Some(report) = failure
        && let Some(min_ctx) = min_trial_ctx
    {
        let mut alternatives = Vec::new();
        let mut tiles = vec![planner.chunk];
        if !pinned("prefill_chunk") {
            tiles.extend(
                [4096, 2048, 1024, 512, 256, 128]
                    .into_iter()
                    .filter(|&n| n < planner.chunk),
            );
        }
        for chunk in tiles {
            let candidate = Planner { chunk, ..planner };
            let ctx = candidate.largest_fit(l.ctx);
            if ctx >= min_ctx && candidate.place(ctx).fits() {
                alternatives.push(json!({"ctx":ctx,"prefill_chunk":chunk}));
            }
        }
        *report = planner.tuning_memory_report(
            l,
            *depth,
            args,
            &baseline,
            &pack.inventory.tensors,
            &alternatives,
        )?;
    }
    check_baseline(&baseline, min_trial_ctx.is_some())?;
    if !pinned("threads") {
        let values = candidates(
            threads,
            [physical * 3 / 4, physical / 2].into_iter().filter(|&v| {
                v > 0
                    && Planner {
                        threads: v,
                        ..planner
                    }
                    .place(l.ctx)
                    .fits()
            }),
        );
        planner.threads = *values.iter().max().unwrap();
        out["threads"] = json!(values);
    }
    if !pinned("prefill_chunk") {
        // One step down is enough to detect a tile that costs more staging
        // than it saves. Capacity already chose the first value above.
        let next = l.prefill_chunk / 2;
        let fits = Planner {
            chunk: next,
            ..planner
        };
        let next =
            (next >= 512 && comparable(mode, l, next) && fits.place(l.ctx).fits()).then_some(next);
        out["prefill_chunk"] = json!(candidates(l.prefill_chunk, next));
    }
    // Both arms would be the same if the tuning request cannot borrow.
    if l.kernels.prefill_loan && !pinned("prefill_loan") && lends(mode, l, request_rows(l.ctx)) {
        out["prefill_loan"] = json!([1, 0]);
    }
    if auto_experts {
        let high = planner.place(l.ctx).gpu_experts;
        l.gpu_experts = Some(high as u32);
        if min_trial_ctx.is_some() {
            // Host RAM bounds the bottom of the search. Price exact mixed
            // prefixes, so a small count is only offered when it can load.
            let fits = |n| {
                Planner {
                    fixed: Some(n),
                    ..planner
                }
                .place(l.ctx)
                .fits()
            };
            let low = lowest(high, fits);
            l.profile.expert_range = Some([low as u64, high as u64]);
            out["gpu_experts"] = json!(expert_panel(high as u64, low as u64));
        }
    }
    if !pinned("ple_queue_depth") {
        let values = storage_depths(l.profile.hardware.as_ref().map(|hw| &hw["storage"]["ple"]));
        l.ple_queue_depth = values[0] as u32;
        out["ple_queue_depth"] = json!(values);
    }
    if min_trial_ctx.is_some() {
        l.profile.tuning_budget = Some(budget);
    }
    Ok(out)
}

/// Upper bound for the tokens of the tuning request: three 4K tiles. Short
/// prompts hide tile, staging and PLE prefetch costs.
pub(crate) fn request_rows(ctx: u64) -> usize {
    12288.min(ctx as usize / 2)
}

/// The loan of planner defaults, which is decided for their current tile.
pub(crate) fn default_loan(mode: &str, l: &Limits) -> bool {
    lends(mode, l, l.prefill_chunk as usize + 129)
}

/// Whether a cold prompt of `rows` could borrow the cache. DFlash2 reads
/// every prompt layer and never does.
fn lends(mode: &str, l: &Limits, rows: usize) -> bool {
    let (row, tile) = (l.kernels.kv_v.row_bytes(), l.prefill_chunk as usize);
    if mode == "dflash2"
        || l.kernels.kv_v != KvValue::Q8
        || rows <= tile + 128
        || rows > l.ctx as usize
    {
        return false;
    }
    let scratch = self::workspace(l.ctx, tile, mode.starts_with("mtp")).0;
    let pinned_rows = tile * EXCHANGE_FLOATS as usize / 2048;
    super::workspace::prompt_layout(l.ctx as usize * row, rows * row, scratch, tile, pinned_rows)
        .is_some()
}

use super::automatic::storage_depths;

/// Smallest count that fits, given that `high` does. RAM use falls as the
/// count grows, so feasibility changes once below `high`.
fn lowest(high: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut bad, mut good) = (0, high);
    if fits(0) {
        return 0;
    }
    while good - bad > 1 {
        let mid = bad + (good - bad) / 2;
        if fits(mid) {
            good = mid;
        } else {
            bad = mid;
        }
    }
    good
}

/// Counts one loaded worker can expose without another weight load.
pub(crate) fn expert_panel(high: u64, low: u64) -> Vec<u64> {
    candidates(
        high,
        [120, 240]
            .into_iter()
            .map(|n| high.saturating_sub(n).max(low)),
    )
}

/// Whether the worker of the planned tile can stand for one of `next` rows.
/// Every trial runs inside its scratch, and the smallest tiles leave more of
/// theirs to a prompt loan and to decode than the next larger one.
fn comparable(mode: &str, l: &Limits, next: u64) -> bool {
    let room = |tile: u64| workspace(l.ctx, tile as usize, mode.starts_with("mtp")).0;
    room(next) <= room(l.prefill_chunk)
}

/// Only expose the workspace that the selected tile could lend in
/// production, even when the benchmark allocation serves a larger tile. An
/// MTP draft keeps the end of it.
pub fn workspace(ctx: u64, tile: usize, mtp: bool) -> (usize, usize) {
    let q = balance::quant_bytes(tile);
    let r = Reserve::new(ctx, tile as u64, 1);
    let tail = usize::from(mtp) * balance::DRAFT_TAIL;
    (r.gpu_scratch as usize - q - tail, q)
}

#[cfg(test)]
mod tests;
