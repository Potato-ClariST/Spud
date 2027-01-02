//! Request limits and validation shared by the HTTP and worker paths.
use super::*;

impl Completion {
    // Public prompt_cache_key values are hints, never proof of identity.
    pub fn reasoning_budget(&self, ctx: usize, workspace: Workspace) -> Option<usize> {
        workspace?;
        if !self.chat.preserves_reasoning() {
            return None;
        }
        let min_output = if self.fit_context {
            1
        } else {
            self.max_tokens.unwrap_or(1).max(1)
        };
        ctx.checked_sub(min_output)
    }
    pub fn validate(&self, model: &str) -> Result<Vec<String>> {
        ensure!(self.model == model, "unknown model, see /v1/models");
        ensure!(self.n.unwrap_or(1) == 1, "only n=1 is supported");
        ensure!(!self.logprobs.unwrap_or(false), "logprobs unavailable");
        ensure!(
            self.response_format
                .as_ref()
                .is_none_or(|v| v["type"] == "text"),
            "only text output is supported"
        );
        ensure!(self.store != Some(true), "store is unsupported");
        ensure!(
            self.service_tier
                .as_deref()
                .is_none_or(|s| matches!(s, "auto" | "default")),
            "unsupported service_tier"
        );
        ensure!(
            self.logit_bias
                .as_ref()
                .is_none_or(|v| v.as_object().is_some_and(|m| m.is_empty())),
            "nonempty logit_bias is unsupported"
        );
        self.chat.validate_messages()?;
        self.chat.validate_choice()?;
        self.sampling.validate()?;
        let stops: Vec<String> = match &self.stop {
            Value::Null => vec![],
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a
                .iter()
                .map(|s| s.as_str().map(str::to_owned).context("invalid stop string"))
                .collect::<Result<_>>()?,
            _ => anyhow::bail!("invalid stop"),
        };
        ensure!(
            stops.len() <= 4 && stops.iter().all(|s| (1..=256).contains(&s.len())),
            "expected up to four stop strings of 1..256 bytes"
        );
        Ok(stops)
    }
    #[cfg(feature = "hip")]
    pub(in crate::resident::serve) fn image_budget(
        &self,
        ctx: usize,
    ) -> crate::resident::vision::Budget {
        let reserve = if self.fit_context {
            1
        } else {
            self.max_tokens.unwrap_or(1)
        };
        crate::resident::vision::Budget::new(ctx.saturating_sub(reserve))
    }

    pub fn limit(&self, ctx: usize, prompt: usize) -> Result<usize> {
        let available = ctx.saturating_sub(prompt);
        let n = if self.fit_context {
            self.max_tokens.unwrap_or(available).min(available)
        } else {
            self.max_tokens.unwrap_or(available.min(4096))
        };
        ensure!(
            n > 0 && n <= available,
            "prompt ({prompt}) and requested output ({n}) must fit context {ctx}"
        );
        Ok(n)
    }
}
