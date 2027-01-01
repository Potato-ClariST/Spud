//! Checks a load against the live GPU budget and replans when it is cut.
use super::*;
use crate::{
    plan::{
        GpuPressure, Limits,
        nemochonk::{Planner, after_cut},
    },
    resident::gpu::PinExhausted,
};

/// The live GPU budget no longer holds the plan being loaded, but holds `plan`.
#[derive(Debug)]
struct Cut {
    planned: u64,
    room: u64,
    plan: ModelPlan,
}

impl std::fmt::Display for Cut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "insufficient VRAM, the live GPU budget has room for {} MiB and the plan needs {} MiB plus a reserve",
            self.room >> 20,
            self.planned >> 20
        )
    }
}

impl std::error::Error for Cut {}

/// One attempt to load a plan, checked before each group of weights.
pub(super) struct Room<'a> {
    pub plan: &'a ModelPlan,
    #[cfg(feature = "matrix-trial")]
    pub prior: Option<(&'a [u32], bool)>,
    #[cfg(feature = "matrix-trial")]
    pub stage: &'a mut crate::resident::staging::Stage,
    #[cfg(feature = "dflash-eval")]
    pub draft: Option<(&'a std::path::Path, usize)>,
    pub headroom: u64,
    /// Host RAM charged to the plan that this attempt owns so far and gives
    /// back if it stops.
    pub held: u64,
    /// Covers every attempt, like the load time.
    pub peaks: &'a mut Peaks,
    planner: &'a Planner<'a>,
    fixed: bool,
}

impl Room<'_> {
    /// Compare the finished size with the live budget, so a cut is noticed
    /// before the remaining weights are read. A replacement has to fit the
    /// memory available now, because the first reading may be out of date.
    pub fn check(&mut self, gpu: &Gpu) -> Result<hip::Readings> {
        let live = hip::readings()?;
        self.peaks.update(&live);
        // Usage beyond our own allocations stays whatever the plan is.
        let room = GpuPressure::live_room(&live, gpu.bytes as u64);
        let place = |gpu| {
            let free = live.host_free + self.held;
            #[cfg(feature = "matrix-trial")]
            let free = free.saturating_add(self.stage.bytes);
            let budget = self.planner.budget(gpu, free, live.dxgi_shared_budget)?;
            self.planner.place(budget)
        };
        if let Some(plan) = after_cut(self.plan, room, self.fixed, place)? {
            return Err(Cut {
                planned: self.plan.gpu_required,
                room,
                plan,
            }
            .into());
        }
        // The reserve gets one try. From now on only a deficit stops the load.
        self.fixed |= room < self.plan.gpu_required + GpuPressure::MIN_FREE;
        checked(live, self.headroom)
    }
}

pub(super) fn plan_and_allocate(
    source: &dyn WeightSource,
    ctx: usize,
    limits: Option<&Limits>,
    start: Instant,
    #[cfg(feature = "matrix-trial")] prior: Option<(&[u32], bool, crate::resident::staging::Stage)>,
) -> Result<(Runtime, bool)> {
    let headroom = limits.map_or(HEADROOM, |l| l.host_headroom_mib << 20);
    let mut fixed = limits.is_some_and(|l| l.gpu_mib.is_some());
    let mut planner = Planner::new(source, ctx, limits)?;
    #[cfg(feature = "matrix-trial")]
    let (prior, mut stage) = match prior {
        Some((h, p, s)) => (Some((h, p)), s),
        None => (None, Default::default()),
    };
    #[cfg(feature = "matrix-trial")]
    planner.account_staged(stage.bytes, stage.baseline);
    let mut plan = planner.first()?;
    let mut peaks = Peaks::default();
    let mut pageable = false;
    let mut reloads = 0;
    loop {
        #[cfg(feature = "matrix-trial")]
        if stage.bytes > 0
            && (!plan.mapped_shadows
                || plan.experts.iter().zip(&plan.cache_slots).any(|(e, &s)| {
                    e.pageable_experts != 0
                        || s != e.vram_experts
                        || (s == 0 && e.mapped_experts != 0)
                }))
        {
            stage = Default::default();
        }
        let mut room = Room {
            #[cfg(feature = "matrix-trial")]
            stage: &mut stage,
            plan: &plan,
            #[cfg(feature = "matrix-trial")]
            prior,
            #[cfg(feature = "dflash-eval")]
            draft: limits.and_then(|l| l.nc_draft.as_deref().map(|p| (p, l.nc_capture))),
            headroom,
            held: 0,
            peaks: &mut peaks,
            planner: &planner,
            fixed,
        };
        let result = Runtime::allocate(source, ctx, &mut room, start);
        // The one try for the reserve also counts for a pageable restart.
        fixed = room.fixed;
        let error = match result {
            Ok(rt) => return Ok((rt, pageable)),
            Err(e) => e,
        };
        #[cfg(feature = "matrix-trial")]
        {
            stage = Default::default();
        }
        if error.is::<PinExhausted>() && !pageable {
            eprintln!("Mapped expert allocation exhausted. Replanning as pageable.");
            pageable = true;
            plan = planner.unmap(&plan)?;
            continue;
        }
        let cut = error.downcast::<Cut>()?;
        if reloads == 3 {
            return Err(cut.into());
        }
        eprintln!(
            "Loading stopped: {cut}.\nReloading with {} experts in VRAM (was {}).",
            cut.plan.vram_experts(),
            plan.vram_experts()
        );
        // The budget recovers once a load is freed and falls again during the
        // next one, so only another deficit changes the new size.
        plan = cut.plan;
        fixed = true;
        reloads += 1;
    }
}
