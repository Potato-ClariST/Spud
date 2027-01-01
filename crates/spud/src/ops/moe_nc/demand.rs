//! Adapt the direct two-table layout to the shared decode loan.
use super::*;
use crate::resident::residency::{PairLoan, Pool};

impl ExpertTable {
    pub fn reserve_pairs(&mut self, pool: &mut Pool, ways: usize, seed_empty: bool) {
        if ways == 0 || !self.direct() {
            return;
        }
        if let Some(c) = &mut self.cache {
            c.seed_empty = seed_empty;
            c.loan = PairLoan::reserve(
                pool,
                self.up_host.len(),
                [self.up_bytes, self.down_bytes],
                ways,
            );
        }
    }

    pub fn pairs(&self) -> Option<&PairLoan> {
        self.cache.as_ref()?.loan.as_ref().filter(|l| l.active())
    }

    // Reuse the existing ordered mailbox, no additional host sync. Strip
    // telemetry before the record is used by any consumer of logical IDs.
    pub fn account_pairs(&self, ids: &mut [u32], stats: &mut TrafficStats) -> Result<()> {
        for rank in 0..ids.len() {
            let id = ids[rank] & 0xffff;
            let tag = ids[rank] >> 16;
            ensure!(
                (id as usize) < self.up_host.len() && tag <= 2,
                "nonfinite MoE routing weight or invalid cache route"
            );
            ids[rank] = id;
            if tag == 1 {
                stats.demand[0] += 1;
                stats.vram_hits += 1;
            } else if self.resident(id as usize) {
                stats.vram_hits += 1;
            } else {
                stats.demand[1] += u64::from(tag == 2);
                stats.mapped_hits += 1;
                if !ids[..rank].contains(&id) {
                    stats.mapped_bytes += (self.up_bytes + self.down_bytes) as u64;
                }
            }
        }
        Ok(())
    }
}
