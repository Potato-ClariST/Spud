//! Prompt tiles: how many rows, and which arithmetic their buffers serve.
use super::{
    tiers::{Budget, DENSE_TILE, Inventory, ModelPlan, place_with_cache},
    *,
};
use spud_format::ModelSpec;

/// Shortest prompt tile with FP16 operands, see prompt16.hpp.
pub(crate) const HALF_ROWS: usize = 128;

/// The rows of a prompt tile, and whether its buffers have room for FP16
/// operands and the kernels may use them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tile {
    pub rows: usize,
    pub half: bool,
    /// Reserve a multi-row target verification window for a direct draft.
    pub verify: bool,
}
impl From<usize> for Tile {
    fn from(rows: usize) -> Self {
        let half = rows >= HALF_ROWS;
        Self {
            rows,
            half,
            verify: false,
        }
    }
}
impl Tile {
    /// `--q8-prompt` keeps the buffers of the earlier kernels.
    pub fn new(rows: usize, limits: Option<&Limits>) -> Self {
        let mut tile = Self::from(rows);
        tile.verify = limits.is_some_and(|l| l.ngram || l.draft_gpu != 0);
        tile.half &= !limits.is_some_and(|l| l.kernels.q8_prompt);
        tile
    }
}

/// Both planning and tuning must use the same kernel limits. The earlier
/// kernels keep all the hidden rows of one prompt tile at once.
pub(crate) fn max_rows(experts: bool, q8: bool) -> usize {
    match (experts, q8) {
        (true, false) => MAX_TILE as usize,
        (true, true) => super::nemochonk::Q8_TILE,
        (false, false) => 4096,
        (false, true) => 1024,
    }
}

#[cfg(feature = "hip")]
pub(crate) fn dense_boundary(
    pack: &Model,
    limits: &Limits,
    cap_mib: u64,
    shortest: usize,
) -> Result<Option<usize>> {
    resident_rows(
        &pack.spec,
        &Inventory::from_source(pack)?,
        limits,
        mib(cap_mib)?,
        shortest,
    )
}

/// The first tile that avoids whole-layer transfers can change decode
/// cost abruptly. Test this boundary even when it lies between powers of two.
#[cfg(any(test, feature = "hip"))]
pub(super) fn resident_rows(
    spec: &ModelSpec,
    inv: &Inventory,
    l: &Limits,
    gpu: u64,
    shortest: usize,
) -> Result<Option<usize>> {
    let weights = inv
        .layers
        .iter()
        .try_fold(inv.globals, |a, b| a.checked_add(*b))
        .context("dense weight overflow")?;
    let fits = |rows| -> Result<bool> {
        let overhead = capacity::model_overhead(spec, l.ctx, false, Tile::new(rows, Some(l)))?;
        Ok(weights <= gpu.saturating_sub(l.draft_gpu).saturating_sub(overhead.gpu))
    };
    if fits(shortest)? {
        return Ok(None);
    }
    for rows in (HALF_ROWS..shortest).step_by(HALF_ROWS).rev() {
        if fits(rows)? {
            return Ok(Some(rows));
        }
    }
    Ok(None)
}

pub(super) fn tile(limits: Option<&Limits>, ctx: u64) -> Tile {
    let requested = limits.map_or(DENSE_TILE, |l| l.prefill_chunk as usize);
    let most = max_rows(false, limits.is_some_and(|l| l.kernels.q8_prompt));
    Tile::new(requested.min(ctx as usize).min(most), limits)
}

/// `place_with_tile` with the requested prompt tile, or without a request the
/// longest that memory allows. Longer tiles read prompts faster but need more
/// scratch. A dense model keeps every layer where the usual tile puts it.
/// NemoChonk reads most experts over the bus once per tile, so there a few
/// experts less in VRAM cost less than another pass. Shorter tiles than usual
/// are for plans that fit no other way. The earlier kernels gain nothing from
/// longer ones.
pub(super) fn place_auto(
    spec: &ModelSpec,
    inventory: &Inventory,
    limits: &Limits,
    budget: Budget,
    cpu: bool,
    percent: usize,
) -> Result<(ModelPlan, usize)> {
    let ctx = limits.ctx;
    let lookup = if limits.ngram && !cpu {
        NGRAM_BYTES + ctx * 4
    } else {
        0
    };
    let reduced = Budget {
        gpu: budget
            .gpu
            .checked_sub(limits.draft_gpu)
            .context("insufficient VRAM for draft")?,
        host: budget
            .host
            .checked_sub(lookup)
            .context("insufficient host RAM for prompt lookup")?,
        ..budget
    };
    let place = |tile: Tile| -> Result<ModelPlan> {
        let mut p = place_with_cache(spec, inventory, ctx, reduced, cpu, tile, percent)?;
        if lookup != 0 || limits.draft_gpu != 0 {
            p.draft_gpu = limits.draft_gpu;
            p.gpu_required += limits.draft_gpu;
            p.lookup_bytes = lookup;
            p.overhead.host += lookup;
            p.host_required += lookup;
            p.audit = shadow::audit_model(spec, inventory, &p, budget)?;
        }
        Ok(p)
    };
    let experts = spec.is_nemochonk();
    let (base, longer, shorter) = if experts {
        let base = super::nemochonk::tile(Some(limits), ctx);
        (base, [8192, 4096], &[1024, 512, 256][..])
    } else {
        (tile(Some(limits), ctx), [2048, 1024], &[256][..])
    };
    let mut plan = place(base);
    if limits.auto_tile && !cpu && limits.profile.active() {
        // Prefer the measured tile. If the live budgets fell, try smaller
        // ones. Explicit flags and locks disable auto_tile altogether.
        for rows in [4096, 2048, 1024, 512, 256, HALF_ROWS] {
            if plan.is_ok() {
                break;
            }
            if rows < base.rows {
                plan = place(Tile::new(rows, Some(limits)));
            }
        }
    } else if limits.auto_tile && !cpu {
        for rows in longer {
            if !limits.kernels.q8_prompt
                && rows > base.rows
                && rows as u64 <= ctx
                && let Ok(p) = place(Tile::new(rows, Some(limits)))
                && (experts
                    || plan
                        .as_ref()
                        .is_ok_and(|q| q.weights.vram == p.weights.vram))
            {
                return Ok((p, rows));
            }
        }
        // The error of the shortest one says how much memory is missing.
        for &rows in shorter.iter().filter(|&&rows| rows < base.rows) {
            if plan.is_ok() {
                break;
            }
            plan = place(Tile::new(rows, Some(limits)));
        }
    }
    let plan = plan?;
    let rows = plan.overhead.tile as usize;
    Ok((plan, rows))
}
