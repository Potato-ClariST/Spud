//! Apply measured policies only after resolving the mode and saved profile.
//! No process-wide environment changes: different registrations can coexist.
use super::{Model, Options, Result};
use crate::resident::weights::quant::MoeSchedule;

impl Options {
    pub(super) fn implicit_history(&self) -> bool {
        MoeSchedule::enabled()
            && !self.expert_history
            && !self.clear_expert_history
            && self.direct_draft().is_none()
            && std::env::var_os("LOCALAPPDATA").is_some_and(|v| !v.is_empty())
    }

    fn qwen_schedule(&self, model: &Model) -> Option<MoeSchedule> {
        let l = &self.limits;
        if !MoeSchedule::enabled()
            || !l.kernels.rdna4
            || !self.elastic_experts
            || !self.rolling_experts
            || self.dynamic_experts
            || self.skew_experts
            || l.balance_experts
            || l.mirror_from.is_some()
            || !l.kernels.device_routing
            || l.kernels.cpu_short_tiles
            || self.direct_draft().is_some()
            || l.lookup()
            || self.window_cache == Some(false)
            || self.reuse_prefill.is_some()
            || self.split_mmq
            || self.indexed_mmq
            || self.mtp_copy.is_some()
        {
            return None;
        }
        if self.depth.two && !self.depth.five {
            if !self.serving().window_cache {
                return None;
            }
        } else if self.depth.enabled() || l.profile.active() {
            // Saved plain profiles own their window policy.
            return None;
        }
        MoeSchedule::qwen(&model.inventory, self.depth.two)
    }

    pub(super) fn install_schedule(&self, model: &Model, rt: &mut super::Runtime) -> Result<()> {
        if rt.routing.is_some()
            && rt.gpu.quant.is_some()
            && !rt.gpu.policy.cpu_short_tiles
            && let Some(preset) = self.qwen_schedule(model)
        {
            preset.install(&mut rt.gpu)?;
        }
        Ok(())
    }

    pub(super) fn with_history(mut self, model: &Model) -> Self {
        if !self.implicit_history() {
            return self;
        }
        if model.spec.is_nemochonk() {
            if model.spec.mtp.is_some()
                || self.limits.nc_mtp.is_some()
                || !MoeSchedule::nano(&model.inventory)
            {
                return self;
            }
        } else {
            match self.qwen_schedule(model) {
                Some(MoeSchedule::VerifySmall) => self.preload_resume = true,
                Some(MoeSchedule::Verify) => (),
                _ => return self,
            }
        }
        self.implicit_preload = true;
        self.expert_history = true;
        self.preload_experts = true;
        self.preload_parallel = true;
        self.preload_decode_rows = Some(384);
        self
    }
}
