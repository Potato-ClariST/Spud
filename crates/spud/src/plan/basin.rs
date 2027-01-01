//! Qwen4 Q8 target paging. The draft and FP32 selection index stay resident.
use super::*;

// Fixed device ABI shared with basin.hip. The metadata covers the maximum
// supported context. Staging and the authoritative host suffix scale with ctx.
pub const HOT: usize = 36864;
pub const CTX: usize = 262144;
pub const WIDTH: usize = if cfg!(feature = "basin-four") { 4 } else { 3 };
pub const LOCAL: usize = HOT + 4 * (2048 + WIDTH);
pub const STATE: usize = 270336;
pub const ROW: usize = 1088;
pub const fn gpu(ctx: u64) -> u64 {
    (10 * (LOCAL * ROW + STATE)) as u64 + ctx * ROW as u64
}
pub const fn host(ctx: u64) -> u64 {
    10 * ctx.saturating_sub(HOT as u64) * ROW as u64
}

// Make a single choice at load, independent of the length of the first turn.
// Reprice the whole placement including shared mappings before committing.
pub(super) fn select(
    planner: &Planner<'_>,
    limits: &Limits,
    depth: DraftDepth,
    resident: Placement,
) -> Placement {
    let ctx = limits.ctx;
    if limits.no_basin
        || (limits.gpu_experts.is_some() && !limits.basin_retry)
        || limits.balance_experts
        || limits.mirror_from.is_some()
        || depth.mode(limits) != "mtp-2"
        || planner.weights.active_mtp == 0
        || !planner.kernels.rdna4
        || !planner.kernels.device_routing
        || !planner.kernels.stream_experts
        || planner.kernels.kv_v != KvValue::Q8
        || ctx > CTX as u64
        || ctx <= HOT as u64
        || gpu(ctx) >= resident.reserve.kv_q8
        || (resident.cpu_experts == 0 && resident.fits())
    {
        return resident;
    }
    let mut candidate = Planner {
        fixed: limits.gpu_experts.map(|v| v as usize),
        ..*planner
    };
    candidate.kernels.prefill_loan = false;
    // Keep the GPU ceiling of a saved resident profile while putting only
    // the freed KV bytes into additional whole gate/up/down triples.
    if candidate.fixed.is_none() && planner.fixed.is_some() && resident.fits() {
        let room = resident.gpu_expert_bytes + resident.reserve.kv_q8 - gpu(ctx);
        candidate.fixed = Some(memory::fit_prefix(&planner.weights.prefix, room));
    }
    let paged = candidate.place_with_kv(ctx, true);
    if paged.fits()
        && !paged.has_spill()
        && (paged.gpu_experts > resident.gpu_experts || !resident.fits())
    {
        paged
    } else {
        resident
    }
}
