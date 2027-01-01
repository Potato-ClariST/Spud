//! Opt-in Stage D placement for the uniform UD expert layout.
use super::*;

pub use super::staging::TRIPLE;
pub const WORK: usize = 8 << 20;
pub const PACK: usize = 10 << 20;
pub const META: usize = 1 << 20;
pub const HOST_RESERVE: u64 = 2 << 20;
pub const DRAFT_TAIL: usize = 8192 * 4 + 512;
// The cap-filling controls had high prefill latency. Keep some slack
// beyond the driver's live allowance, unless host feasibility needs it.
const SLACK: u64 = 128 * MIB;

pub(super) fn host_overhead(serving: bool) -> u64 {
    if serving {
        server_overhead(Reserve::new(1, 1, 1).mutable_bytes(), true)
    } else {
        HOST_RESERVE + 65536
    }
}

/// One server checkpoint plus request buffers. Elastic mode also keeps
/// promotion counts, slot maps and per-request scoring temporaries.
pub(crate) fn server_overhead(mutable: u64, elastic: bool) -> u64 {
    mutable + 128 * MIB + u64::from(elastic) * (HOST_RESERVE + 65536 + MIB)
}

pub fn quant_bytes(tile: usize) -> usize {
    PACK.max((tile * 8 + 64) * (2048 / 32) * 36)
}

// Account for the absolute end address, including split views with an
// unaligned base. The low protected fragment is never rounded down.
pub fn slot_count(base: usize, size: usize, keep: usize) -> usize {
    workspace::slot_offsets(base, size, keep, TRIPLE).len()
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Split {
    pub protected_tokens: u64,
    pub kv_slots: usize,
    pub index_slots: usize,
    pub scratch_slots: usize,
    pub dedicated_slots: usize,
    pub dedicated_bytes: u64,
    pub explicit: bool,
    pub gpu_available: u64,
    pub gpu_slack: u64,
    pub extra_host_bytes: u64,
}

impl Split {
    fn capacity(ctx: u64, end: u64, p: &Placement) -> Self {
        let r = &p.reserve;
        let row = p.kernels.kv_v.row_bytes();
        let protected = end as usize;
        let n = ctx as usize;
        let quant = quant_bytes(r.prefill_tile as usize);
        let qbase = r.gpu_scratch as usize - quant;
        let work = qbase
            - 40 * 256
            - r.expert_staging as usize
            - usize::from(r.mtp_weights != 0) * DRAFT_TAIL;
        Self {
            protected_tokens: end,
            kv_slots: 10 * slot_count(0, n * row, protected * row),
            index_slots: 10 * slot_count(0, n / 4 * 512, protected.div_ceil(4) * 512),
            scratch_slots: slot_count(0, work, WORK + META) + slot_count(qbase, quant, PACK),
            dedicated_slots: 0,
            dedicated_bytes: 0,
            explicit: false,
            gpu_available: 0,
            gpu_slack: 0,
            extra_host_bytes: 0,
        }
    }
}

impl Placement {
    pub(super) fn reserve_dedicated(&mut self, slots: usize) -> Result<()> {
        let split = self
            .balance
            .as_mut()
            .context("replica slots require balanced placement")?;
        ensure!(
            split.explicit && split.dedicated_slots == 0,
            "expected fixed permanent placement"
        );
        ensure!(
            slots > 0 && slots <= self.cpu_experts,
            "replica count exceeds host-backed experts"
        );
        split.dedicated_slots = slots;
        split.dedicated_bytes = (slots * TRIPLE) as u64;
        self.gpu_required += split.dedicated_bytes;
        self.gpu_deficit = self.gpu_required.saturating_sub(split.gpu_available);
        split.gpu_slack = split.gpu_available.saturating_sub(self.gpu_required);
        Ok(())
    }
}

impl Planner<'_> {
    pub(super) fn balanced(
        &self,
        ctx: u64,
        end: u64,
        serving: bool,
        mut p: Placement,
    ) -> Placement {
        let mut split = Split::capacity(ctx, end, &p);
        let budget = self.budget;
        split.explicit = self.fixed.is_some();
        split.gpu_available = budget.gpu_available;
        split.extra_host_bytes = host_overhead(serving);
        if !split.explicit && p.fits() && p.cpu_experts > 0 {
            // The unmodified planner chose the maximum possible prefix.
            // Every slot converted to a replica needs its original in RAM.
            let movable = (budget.host_available - p.host_required) / TRIPLE as u64;
            let min_permanent = p.gpu_experts.saturating_sub(movable as usize);
            let fixed_gpu = p.gpu_required - p.gpu_expert_bytes;
            let space = budget.gpu_available.saturating_sub(fixed_gpu + SLACK);
            let slots = (space / TRIPLE as u64) as usize;
            let slots = slots.max(min_permanent);
            let borrowed = split.kv_slots + split.index_slots + split.scratch_slots;
            // Long-prefix route replay favored a modest globally ranked
            // tier. Borrow idle space first and reserve only the shortfall.
            let target = (slots + borrowed).min(COUNT) / 6;
            let dedicated = target.saturating_sub(borrowed).min(slots - min_permanent);
            let permanent = slots - dedicated;
            split.dedicated_slots = dedicated;
            split.dedicated_bytes = (dedicated * TRIPLE) as u64;
            p = Planner {
                fixed: Some(permanent),
                ..*self
            }
            .place(ctx);
            p.gpu_required += split.dedicated_bytes;
            p.gpu_deficit = p.gpu_required.saturating_sub(budget.gpu_available);
        }
        split.gpu_slack = budget.gpu_available.saturating_sub(p.gpu_required);
        p.balance = Some(split);
        p
    }
}

pub(super) fn distribute(
    spec: &spud_format::ModelSpec,
    triples: &[u64],
    allocate: &mut impl FnMut(u64) -> Result<tiers::LayerTier>,
) -> Result<Vec<tiers::Experts>> {
    use tiers::LayerTier::*;
    if spec.num_experts() == 0 {
        ensure!(triples.iter().all(|&n| n == 0));
        return Ok(vec![]);
    }
    ensure!(
        spec.is_nemochonk() || triples.iter().all(|&bytes| bytes != 0),
        "empty expert triple"
    );
    let mut layers = vec![tiers::Experts::default(); spec.num_layers];
    // Whole triples in layer round-robin order. No ID is narrowed to a byte.
    for (index, bytes) in memory::expert_order(triples, spec.num_experts()) {
        if bytes == 0 {
            continue;
        }
        let layer = &mut layers[index];
        match allocate(bytes)? {
            Vram => layer.vram_experts += 1,
            Mapped => layer.mapped_experts += 1,
            Pageable => layer.pageable_experts += 1,
        }
    }
    Ok(layers)
}
#[cfg(test)]
mod tests;
