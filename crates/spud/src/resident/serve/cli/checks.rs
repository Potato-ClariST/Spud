//! Validate explicit switches before loading and resolved options after tuning.
use super::*;

impl Options {
    /// Everything that is certain before a model or its history is touched.
    /// Manual kernels and --no-profile rule out a tuned profile.
    pub(in crate::resident::serve) fn check_startup(&self, args: &clap::ArgMatches) -> Result<()> {
        self.reject_conflicts()?;
        if self.profile.no_profile || self.limits.manual_mode(self.depth, args) {
            self.require_rolling()?;
            self.check_copy_mode(false)?;
        }
        Ok(())
    }

    pub(super) fn check_copy_mode(&self, tuned: bool) -> Result<()> {
        ensure!(
            self.mtp_copy.is_none()
                || (self.depth.two && self.elastic_experts && self.serving().replay_delta),
            "--mtp-copy requires MTP-2 with elastic placement and Delta replay"
        );
        ensure!(
            self.mtp_copy != Some(mtp::CopyMode::Adaptive)
                || tuned
                || self.vocab.policy() == mtp::Vocabulary::Adaptive,
            "manual --mtp-copy=adaptive requires --mtp-vocab adaptive"
        );
        Ok(())
    }

    /// Conflicts of the switches that take a value.
    pub(in crate::resident::serve) fn reject_conflicts(&self) -> Result<()> {
        self.limits.kernels.reject_conflicts()?;
        if self.mtp_copy.is_some() {
            ensure!(
                !self.limits.no_mtp
                    && !self.limits.lookup()
                    && (!self.depth.enabled() || self.depth.two)
                    && self.replay_delta != Some(false),
                "--mtp-copy requires MTP-2 with Delta replay and no other lookup policy"
            );
            #[cfg(feature = "dflash-eval")]
            ensure!(
                self.dflash2.is_none(),
                "--mtp-copy is incompatible with DFlash2"
            );
        }
        ensure!(
            self.gpu_sampling != Some(true) || !self.gpu_top20,
            "--gpu-sampling cannot be used with --gpu-top20"
        );
        ensure!(
            self.replay_delta != Some(true) || !self.depth.five && !self.limits.ngram5,
            "--replay-delta supports only three-image MTP verifiers (incompatible with --mtp-5 and --ngram-5)"
        );
        Ok(())
    }

    /// A tuned profile brings rolling placement along. Without one, the switch
    /// needs it on the command line.
    pub(in crate::resident::serve) fn require_rolling(&self) -> Result<()> {
        ensure!(
            self.decode_promote != Some(true) || self.rolling_experts,
            "--decode-promote requires --rolling-experts or a tuned profile"
        );
        Ok(())
    }

    pub(in crate::resident::serve) fn validate_resolved(&self) -> Result<()> {
        self.reject_conflicts()?;
        if self.serving().replay_delta {
            ensure!(
                self.depth.enabled(),
                "--replay-delta requires --mtp-1, --mtp-2, or an automatic MTP profile"
            );
            ensure!(
                self.elastic_experts,
                "--replay-delta requires --elastic-experts or a tuned profile"
            );
        }
        #[cfg(feature = "dflash-eval")]
        ensure!(
            self.dflash2.is_none()
                || (self.elastic_experts
                    && self.limits.kernels.device_routing
                    && self.limits.kernels.packed_kv),
            "manual --dflash2 needs --device-routing, --packed-kv and --elastic-experts"
        );
        if self.limits.kernels.prefill_loan {
            ensure!(
                self.limits.kernels.device_routing && self.limits.kernels.gpu_prompt_groups,
                "--prefill-loan requires --device-routing and --gpu-prompt-groups (or an automatic profile)"
            );
        }
        Ok(())
    }
}
