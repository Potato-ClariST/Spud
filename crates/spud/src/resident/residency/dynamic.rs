//! Optional overflow slots. Admit once per turn and shed the entire slab
//! under pressure, so a moving Windows budget cannot cause allocation churn.
use super::{CacheSlots, Runtime};
use crate::{hip, plan};
use anyhow::{Context, Result};
use serde::Serialize;

fn slots(available: u64, bytes: usize, demand: usize) -> usize {
    plan::memory::fit_units(available, bytes as u64, demand)
}

#[derive(Default, Serialize)]
pub(in crate::resident) struct Dynamic {
    #[serde(skip)]
    armed: bool,
    #[serde(skip)]
    gpu_mib: Option<u64>,
    pub(in crate::resident) slots: usize,
    pub(in crate::resident) bytes: usize,
    start_margin: u64,
    start_dxgi_used: u64,
    min_margin: Option<u64>,
    pressure: plan::GpuPressure,
    allocation_failed: bool,
    shed: bool,
}

impl Dynamic {
    pub(in crate::resident) fn begin(&mut self, gpu_mib: Option<u64>) {
        *self = Self {
            armed: true,
            gpu_mib,
            ..Self::default()
        };
    }

    fn under_pressure(&mut self, budget: u64, used: u64, free: u64) -> bool {
        self.pressure.observe(budget);
        let margin = budget.saturating_sub(used);
        self.min_margin = Some(self.min_margin.map_or(margin, |old| old.min(margin)));
        plan::GpuPressure::local_room(budget, used, free, 0) < self.pressure.floor()
    }
}

impl Runtime {
    pub(super) fn grow_dynamic(&mut self, bytes: usize, demand: usize) -> Result<()> {
        if !std::mem::take(&mut self.dynamic.armed) || demand == 0 {
            return Ok(());
        }
        let r = hip::readings()?;
        let cap = plan::gpu_cap(r.hip_total, self.dynamic.gpu_mib)?;
        let margin = r.dxgi_budget.saturating_sub(r.dxgi_used);
        self.dynamic.start_margin = margin;
        self.dynamic.start_dxgi_used = r.dxgi_used;
        self.dynamic.pressure.observe(r.dxgi_budget);
        let available = self.dynamic.pressure.loan_bytes(
            margin,
            r.hip_free,
            cap.saturating_sub(self.gpu.bytes as u64),
        );
        let count = slots(available, bytes, demand);
        if count == 0 {
            return Ok(());
        }
        let size = count * bytes;
        if !self.gpu.try_dynamic_pool(size)? {
            self.dynamic.allocation_failed = true;
            return Ok(());
        }
        self.dynamic.bytes = size;
        self.dynamic.slots = count;
        // The allocation can itself change the DXGI budget. Check again
        // before publishing any pointers, allowing for delayed accounting.
        let after = hip::readings()?;
        let used = after.dxgi_used.max(r.dxgi_used.saturating_add(size as u64));
        if self
            .dynamic
            .under_pressure(after.dxgi_budget, used, after.hip_free)
        {
            self.dynamic.shed = true;
            self.gpu.release_dynamic_pool()?;
        }
        Ok(())
    }

    pub(in crate::resident) fn dynamic_check(&mut self, remaining: usize) -> Result<hip::Readings> {
        let r = hip::readings()?;
        if self.gpu.dynamic_pool().is_some()
            && self
                .dynamic
                .under_pressure(r.dxgi_budget, r.dxgi_used, r.hip_free)
        {
            self.dynamic.shed = true;
            self.release_dynamic(remaining)?;
            return hip::readings();
        }
        Ok(r)
    }

    pub(in crate::resident) fn release_dynamic(&mut self, remaining: usize) -> Result<()> {
        self.dynamic.armed = false;
        let Some(pool) = self.gpu.dynamic_pool() else {
            return Ok(());
        };
        let mut previous = CacheSlots::new();
        let end = self.loan.as_mut().map(|loan| {
            previous = loan.release_slots(false);
            loan.end
        });
        // Drain even a pending asynchronous refresh before freeing the slab.
        self.recall()?;
        if end.is_none() {
            self.gpu.sync()?;
        }
        self.gpu.release_dynamic_pool()?;
        if let Some(end) = end {
            previous.retain(|&addr, _| addr.wrapping_sub(u64::from(pool)) >= pool.size() as u64);
            // Retain the other slots on retries. No freed address can be
            // reused as a hint, even if HIP returns it on the next request.
            let scores = self
                .heat
                .as_ref()
                .context("missing route history")?
                .scores();
            self.lend_cached(&scores, end, &previous, remaining)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const MIB: u64 = 1 << 20;

    #[test]
    fn growth_obeys_all_caps_and_hot_demand() {
        let slot = 1_703_936;
        let room = 1024 * MIB;
        let policy = plan::GpuPressure::default();
        let slots = |margin, free, cap, bytes, demand| {
            slots(policy.loan_bytes(margin, free, cap), bytes, demand)
        };
        assert_eq!(slots(0, room, room, slot, 500), 0);
        assert_eq!(slots(576 * MIB + slot as u64 - 1, room, room, slot, 500), 0);
        assert_eq!(slots(room, policy.floor(), room, slot, 500), 0);
        assert_eq!(slots(room, room, 0, slot, 500), 0);
        assert_eq!(slots(room, room, room, slot, 0), 0);
        assert_eq!(slots(room, room, room, slot, 27), 27);
        assert_eq!(slots(room, room, 10 * MIB, slot, 500), 6);
        assert_eq!(slots(room, room, room, slot, 500), 157);
    }

    #[test]
    fn either_pressure_signal_triggers_recall() {
        let mut d = Dynamic::default();
        let floor = d.pressure.floor();
        assert!(!d.under_pressure(floor, 0, floor));
        assert!(d.under_pressure(floor, 1, floor));
        assert!(d.under_pressure(floor, 0, floor - 1));
        assert_eq!(d.min_margin, Some(floor - 1));
        assert!(!d.under_pressure(2048 * MIB, 0, 2048 * MIB));
        assert!(d.under_pressure(1348 * MIB, 700 * MIB, 2048 * MIB));
        d.begin(None);
        assert!(!d.under_pressure(1348 * MIB, 700 * MIB, 2048 * MIB));
    }
}
