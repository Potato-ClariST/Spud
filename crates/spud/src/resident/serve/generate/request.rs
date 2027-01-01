//! Bind one request to one verification policy, including error recovery.
use super::*;

impl Worker {
    pub(in crate::resident::serve) fn generate(
        &mut self,
        request: &Completion,
        reply: &mut Reply,
        prompt: Prompt,
        limit: usize,
        stops: Vec<String>,
        timing: (Instant, f64),
    ) -> Result<serde_json::Value> {
        let mut saved = None;
        // The early permanent exchange needs a full history window and
        // enough future rows to pay for both directions of a swap.
        #[cfg(feature = "matrix-trial")]
        let prior = self.rt.gpu.policy.matrix.begin_verification(
            self.mode == "mtp-2" && self.rt.window_cache && self.rt.rolling_experts,
            self.decode_promote && prompt.ids.len() >= residency::LONG_PROMPT && limit >= 128 + 256,
        );
        self.rt.cpu_calls = 0;
        self.rt.gpu_calls = 0;
        self.rt.text_generation = true;
        let result = self.generate_inner(request, reply, prompt, limit, stops, timing, &mut saved);
        self.rt.text_generation = false;
        #[cfg(feature = "matrix-trial")]
        if let Some(verify) = prior {
            self.rt.gpu.policy.matrix.verify = verify;
        }
        match result {
            Err(primary) => match self.recover_request(saved) {
                Ok(()) => Err(primary),
                Err(cleanup) => {
                    self.moving = true;
                    Err(recovery_error(primary, cleanup))
                }
            },
            ok => ok,
        }
    }
}
