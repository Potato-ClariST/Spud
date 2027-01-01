//! Account for simultaneous stage buffers, WDDM mappings and expert rows.
use super::*;
use tiers::{Bytes, Experts};

#[derive(Clone, Copy)]
pub(super) struct Shared {
    // The optional user limit applies only to weights. In particular,
    // --mapped-mib 0 must still allow the upload and exchange buffers.
    pub physical: Option<u64>,
    pub weights: u64,
}
impl Shared {
    pub(super) fn new(b: &Budgets, l: &Limits, simulation: Option<u64>) -> Result<Self> {
        let physical = shared_limit(&b.readings, b.host_available, None, simulation)?;
        let known = simulation.is_some()
            || b.readings["simulated"] == true
            || b.readings["dxgi_shared_budget"]
                .as_u64()
                .is_some_and(|n| n > 0);
        Ok(Self {
            physical: known.then_some(physical),
            weights: l.mapped_mib.map(mib).transpose()?.unwrap_or(u64::MAX),
        })
    }
    fn weight_room(self, pinned: u64) -> u64 {
        self.physical
            .unwrap_or(0)
            .saturating_sub(pinned)
            .min(self.weights)
    }
}

impl Placement {
    pub fn has_spill(&self) -> bool {
        self.spill_device != 0
    }

    fn pinned(&self) -> u64 {
        let mailbox = u64::from(self.kernels.rdna4) * EXCHANGE_FLOATS * 4;
        let status = u64::from(self.kernels.device_routing) * 40 * 3 * 8 * 4;
        self.reserve.prefill_tile * EXCHANGE_FLOATS * 4
            + mailbox
            + status
            + self.reserve.basin_host
            + self.reserve.host_staging
            + self.spill_host
    }

    pub(super) fn price_tiers(&mut self, planner: &Planner<'_>, limits: Shared) {
        let w = planner.weights;
        let b = planner.budget;
        let map = self.kernels.device_routing;
        let mut fixed = self.gpu_required - self.gpu_expert_bytes;
        let mut cap = limits.weight_room(self.pinned());
        let suffix = w.experts - self.gpu_expert_bytes;
        if map && suffix + self.mapped_embedding > cap {
            // The verifier owns one mutable image per accepted row. This
            // includes the full DFlash window, independent of MTP depth.
            let rows = (self.reserve.verify_states / self.reserve.mutable_bytes()).max(1);
            self.spill_device = (rows * 8 * w.largest_triple + 3 * 256 * 8).next_multiple_of(4096);
            fixed += self.spill_device;
            self.spill_host = 8 * MIB;
            let extra = self.reserve.expert_staging - self.reserve.host_staging;
            self.reserve.host_staging = self.reserve.expert_staging;
            self.reserve.host_scratch += self.spill_host + extra;
            self.kernels.host_gather = true;
            cap = limits.weight_room(self.pinned());
        }
        // If the staging charge displaced the embedding it must return to
        // device storage before computing the final whole-expert prefix.
        if self.mapped_embedding > cap {
            fixed += self.mapped_embedding;
            self.mapped_embedding = 0;
        }
        if planner.fixed.is_none() && fixed + self.gpu_expert_bytes > b.gpu_available {
            let room = b.gpu_available.saturating_sub(fixed);
            self.gpu_experts = memory::fit_prefix(&w.prefix, room);
            self.cpu_experts = COUNT - self.gpu_experts;
            self.gpu_expert_bytes = w.prefix[self.gpu_experts];
        }
        self.shared_weight_limit = cap;
        // All non-VRAM experts already count towards host_required, even
        // when reporting an infeasible plan. Split that exact suffix between
        // mapped and pageable without charging the host a second time.
        let suffix = w.experts - self.gpu_expert_bytes;
        let mut remaining = tiers::Budget {
            gpu: 0,
            host: suffix,
            mapped: if map { cap - self.mapped_embedding } else { 0 },
        };
        for layer in 0..40 {
            let triple = w.prefix[layer + 1] - w.prefix[layer];
            let vram = self.layer_experts(layer);
            let count = remaining.take(tiers::LayerTier::Mapped, triple, 256 - vram);
            self.expert_tiers.push(Experts {
                vram_experts: vram,
                mapped_experts: count,
                pageable_experts: 256 - vram - count,
            });
        }
        self.weight_tiers = Bytes {
            vram: w.decoder - self.mapped_embedding
                + self.gpu_expert_bytes
                + self.reserve.mtp_weights,
            mapped: suffix - remaining.host + self.mapped_embedding,
            pageable: remaining.host,
        };
        self.shared_required = self.pinned() + self.weight_tiers.mapped;
        self.shared_deficit = limits
            .physical
            .map_or(0, |cap| self.shared_required.saturating_sub(cap));
        self.gpu_required = fixed + self.gpu_expert_bytes;
        self.host_required = suffix
            + self.mapped_embedding
            + self.reserve.host_scratch
            + self.reserve.ple_cache_and_staging;
        self.gpu_deficit = self.gpu_required.saturating_sub(b.gpu_available);
        self.host_deficit = self.host_required.saturating_sub(b.host_available);
    }

    #[cfg(feature = "hip")]
    pub(crate) fn check_live_shared(&self, r: &crate::hip::Readings) -> Result<()> {
        if r.dxgi_shared_budget == 0 {
            ensure!(
                self.weight_tiers.mapped == 0,
                "shared GPU budget unavailable"
            );
        } else {
            let remaining =
                memory::shared_room(r.dxgi_shared_budget, r.dxgi_shared_used, Some(r.host_total));
            ensure!(
                self.shared_required <= remaining,
                "shared GPU budget changed before weight allocation"
            );
        }
        Ok(())
    }
}
