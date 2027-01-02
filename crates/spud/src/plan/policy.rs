//! Resource defaults shared by planning and resident execution.
use super::{MIB, mib};
use anyhow::Result;

/// The explicit limit is in MiB. Live free memory and the OS budget are
/// independent ceilings, applied by the caller even for an explicit limit.
pub(crate) fn gpu_cap(total: u64, requested: Option<u64>) -> Result<u64> {
    match requested {
        Some(n) => mib(n),
        None => Ok(total.saturating_sub((total / 10).min(2048 * MIB))),
    }
}

pub(crate) fn default_threads() -> u64 {
    #[cfg(feature = "hip")]
    {
        crate::hardware::cores().1
    }
    #[cfg(not(feature = "hip"))]
    {
        std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2) as u64)
    }
}

#[cfg(any(feature = "hip", test))]
pub(super) fn load_margin(budget: u64) -> u64 {
    (budget / 8).min(2048 * MIB)
}

/// Windows may cut the budget between target placement and draft upload.
/// Retain the normal startup reserve for the first request and repay any
/// deficit. Use measured allocations so driver-owned memory stays accounted for.
#[cfg(feature = "dflash-eval")]
pub(crate) fn draft_retry_mib(
    budget: u64,
    used: u64,
    allocated: u64,
    limit: Option<u64>,
) -> Option<u64> {
    if limit.is_some() || budget == 0 {
        return None;
    }
    let release = GpuPressure::default().startup_release(budget, used)?;
    let mib = allocated.saturating_sub(release) / MIB;
    (mib > 0).then_some(mib)
}

#[cfg(all(feature = "dflash-eval", test))]
#[test]
fn draft_retry_keeps_startup_room_without_overriding_manual_limits() {
    let budget = 13392 * MIB;
    let allocated = 13000 * MIB;
    let retry = |used| draft_retry_mib(budget, used, allocated, None);
    assert_eq!(retry(budget + 100 * MIB), Some(12260));
    assert_eq!(retry(budget - 100 * MIB), Some(12460));
    assert_eq!(retry(budget - GpuPressure::MIN_FREE), None);
    assert_eq!(
        draft_retry_mib(budget, budget + 1, allocated, Some(12288)),
        None
    );
    assert_eq!(draft_retry_mib(0, 1, allocated, None), None);
}

/// Keep the existing minimum when there is no evidence of pressure. During
/// one startup or loan, leave room for a repeat of the largest downward
/// budget step. Usage changes include our own allocations, so never use a
/// change in *free* bytes to infer a change in the OS budget.
#[cfg(any(feature = "hip", test))]
#[derive(Default, Debug, serde::Serialize)]
pub(crate) struct GpuPressure {
    #[serde(skip)]
    last_budget: Option<u64>,
    largest_drop: u64,
}

#[cfg(any(feature = "hip", test))]
impl GpuPressure {
    pub(crate) const MIN_FREE: u64 = 512 * MIB;
    // Hysteresis for a permanent reload and a short-lived allocation,
    // respectively. Keep a separate hard ceiling on the optional slab.
    const RELOAD_EXTRA: u64 = 128 * MIB;
    const LOAN_EXTRA: u64 = 64 * MIB;
    const LOAN_LIMIT: u64 = 256 * MIB;

    pub(crate) fn observe(&mut self, budget: u64) {
        if let Some(prev) = self.last_budget.replace(budget) {
            self.largest_drop = self.largest_drop.max(prev.saturating_sub(budget));
        }
    }

    pub(crate) fn floor(&self) -> u64 {
        self.largest_drop.max(Self::MIN_FREE)
    }

    /// Bytes available under both the HIP and local DXGI ceilings, before
    /// any caller-specific reserve. Only a replacement plan may reclaim
    /// live allocations, and those pay off any DXGI deficit first.
    pub(crate) fn local_room(budget: u64, used: u64, hip_free: u64, reclaimable: u64) -> u64 {
        let free = hip_free.min(budget.saturating_sub(used));
        let deficit = used.saturating_sub(budget);
        free.saturating_add(reclaimable.saturating_sub(deficit))
    }

    #[cfg(feature = "hip")]
    pub(crate) fn live_room(r: &crate::hip::Readings, reclaimable: u64) -> u64 {
        Self::local_room(r.dxgi_budget, r.dxgi_used, r.hip_free, reclaimable)
    }

    pub(crate) fn reload_bytes(&self, margin: u64) -> Option<u64> {
        (margin < self.floor()).then(|| (self.floor() - margin).saturating_add(Self::RELOAD_EXTRA))
    }

    /// A zero margin and an overdrawn budget are different. In the latter
    /// case repay the deficit as well as restoring the startup reserve.
    pub(crate) fn startup_release(&self, budget: u64, used: u64) -> Option<u64> {
        self.reload_bytes(budget.saturating_sub(used))
            .map(|reserve| reserve.saturating_add(used.saturating_sub(budget)))
    }

    // A partly displaced output matrix can pass the severe (4x) read
    // test. Only treat it as pressure inside the existing reload band.
    pub(crate) fn head_release(&self, margin: u64, head_ratio: Option<f64>) -> Option<u64> {
        let target = self.floor().saturating_add(Self::RELOAD_EXTRA);
        (margin >= self.floor() && margin < target && head_ratio.is_some_and(|r| r < 0.75))
            .then(|| target - margin)
    }

    /// On the first automatic load, allow for both the driver's budget
    /// change during allocation and the margin we want after it settles.
    /// Credit any space already left by a user ceiling or the HIP limit.
    pub(crate) fn initial_release(&self, budget: u64, used: u64, required: u64) -> u64 {
        let room = budget
            .saturating_sub(used)
            .saturating_sub(load_margin(budget));
        required.saturating_sub(
            room.saturating_sub(self.floor())
                .saturating_sub(Self::RELOAD_EXTRA),
        )
    }

    pub(crate) fn loan_bytes(&self, margin: u64, hip_free: u64, cap_left: u64) -> u64 {
        margin
            .min(hip_free)
            .saturating_sub(self.floor())
            .saturating_sub(Self::LOAN_EXTRA)
            .min(cap_left)
            .min(Self::LOAN_LIMIT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_room_counts_only_reclaimable_allocations_after_a_budget_cut() {
        // Ordinary allocations and temporary slots may use only free bytes.
        let room = GpuPressure::local_room;
        assert_eq!(room(1024, 700, 512, 0), 324);
        assert_eq!(room(1024, 700, 128, 0), 128);
        assert_eq!(room(1024, 1200, 512, 0), 0);
        // A replacement gives back its own bytes, never another owner's.
        assert_eq!(room(1024, 700, 128, 256), 384);
        assert_eq!(room(1024, 1200, 512, 256), 80);
        assert_eq!(room(1024, 1200, 512, 176), 0);
        assert_eq!(room(1024, 1200, 512, 100), 0);
        assert_eq!(room(u64::MAX, u64::MAX, 1, 42), 42);
    }

    #[test]
    fn pressure_tracks_budget_losses_only_for_this_window() {
        assert_eq!(load_margin(8 * 1024 * MIB), 1024 * MIB);
        assert_eq!(load_margin(24 * 1024 * MIB), 2048 * MIB);
        let mut p = GpuPressure::default();
        let free = 1024 * MIB;
        p.observe(12 * free);
        p.observe(13 * free);
        assert_eq!(p.floor(), 512 * MIB);
        assert_eq!(p.reload_bytes(512 * MIB), None);
        assert_eq!(p.loan_bytes(free, free, free), 256 * MIB);
        p.observe(13 * free - 800 * MIB);
        p.observe(13 * free);
        assert_eq!(p.floor(), 800 * MIB);
        assert_eq!(p.reload_bytes(700 * MIB), Some(228 * MIB));
        assert_eq!(p.loan_bytes(free, free, free), 160 * MIB);
        assert_eq!(p.loan_bytes(free, 800 * MIB, free), 0);
        assert_eq!(p.loan_bytes(free, free, 42), 42);
        assert_eq!(GpuPressure::default().floor(), 512 * MIB);
        p.observe(u64::MAX);
        p.observe(0);
        assert_eq!(p.loan_bytes(u64::MAX, u64::MAX, u64::MAX), 0);
        assert_eq!(p.reload_bytes(0), Some(u64::MAX));
    }

    #[test]
    fn moderate_read_slowdown_requires_low_margin() {
        let p = GpuPressure::default();
        assert_eq!(p.head_release(540 * MIB, Some(0.48)), Some(100 * MIB));
        assert_eq!(p.head_release(540 * MIB, Some(0.85)), None);
        assert_eq!(p.head_release(540 * MIB, None), None);
        assert_eq!(p.head_release(640 * MIB, Some(0.48)), None);
        assert_eq!(p.head_release(490 * MIB, Some(0.48)), None);
    }

    #[test]
    fn first_load_credits_existing_room_and_never_wraps() {
        let p = GpuPressure::default();
        let budget = 8192 * MIB;
        let used = 512 * MIB;
        assert_eq!(p.initial_release(budget, used, 6656 * MIB), 640 * MIB);
        assert_eq!(p.initial_release(budget, used, 6200 * MIB), 184 * MIB);
        assert_eq!(p.initial_release(budget, used, 4096 * MIB), 0);
        assert_eq!(p.initial_release(budget, u64::MAX, 100), 100);
    }

    #[test]
    fn startup_reclaims_the_deficit_before_restoring_headroom() {
        let mut p = GpuPressure::default();
        assert_eq!(p.startup_release(1024 * MIB, 512 * MIB), None);
        assert_eq!(
            p.startup_release(1024 * MIB, 512 * MIB + 1),
            Some(128 * MIB + 1)
        );
        assert_eq!(p.startup_release(1024 * MIB, 1024 * MIB), Some(640 * MIB));
        assert_eq!(p.startup_release(1024 * MIB, 1124 * MIB), Some(740 * MIB));
        p.observe(2048 * MIB);
        p.observe(1024 * MIB);
        assert_eq!(p.startup_release(1024 * MIB, 1124 * MIB), Some(1252 * MIB));
        assert_eq!(p.startup_release(0, u64::MAX), Some(u64::MAX));
    }

    #[test]
    fn automatic_cap_scales_across_capacity_boundaries() {
        for size in [0, 8192, 15872, 16384, 16896, 20480, 24576] {
            let total = size * MIB;
            let cap = gpu_cap(total, None).unwrap();
            assert_eq!(cap, total - (total / 10).min(2048 * MIB));
            let next = gpu_cap(total + MIB, None).unwrap();
            assert!(next > cap && next - cap <= MIB);
        }
    }

    #[test]
    fn explicit_cap_uses_checked_mib_even_above_physical_memory() {
        for requested in [0, 1024, 24576] {
            assert_eq!(
                gpu_cap(8192 * MIB, Some(requested)).unwrap(),
                requested * MIB
            );
        }
        assert!(gpu_cap(0, Some(u64::MAX)).is_err());
    }
}
