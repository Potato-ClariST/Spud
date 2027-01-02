use super::*;
pub(super) struct Worker {
    #[cfg(test)]
    pub(super) fail_restore: bool,
    pub(super) vision_max_tokens: usize,
    pub(super) gpu_top20: bool,
    pub(super) gpu_sampling: bool,
    pub(super) bandwidth: crate::resident::bandwidth::Probe,
    pub(super) mode: &'static str,
    pub(super) ngram: Option<crate::resident::ngram::Ngram>,
    pub(super) vision_device: crate::resident::vision::Device,
    pub(super) encoder: Encoder,
    pub(super) pack: Model,
    // Drop stream owners before freeing their runtime allocations.
    pub(super) draft: Option<Mtp>,
    #[cfg(feature = "dflash-eval")]
    pub(super) flash: Option<crate::resident::dflash::Flash>,
    pub(super) rt: Runtime,
    pub(super) model: String,
    pub(super) gpu_experts: usize,
    pub(super) weight_tiers: plan::tiers::Bytes,
    pub(super) headroom: u64,
    pub(super) prefix: Option<Prefix>,
    pub(super) workspace: Option<u128>,
    pub(super) elastic: bool,
    pub(super) decode_promote: bool,
    pub(super) dynamic_experts: bool,
    pub(super) gpu_mib: Option<u64>,
    pub(super) history: Option<history::History>,
    // Reusing a placement requires interchangeable host and GPU arithmetic.
    pub(super) allow_reversible_placement: bool,
    // A published expert map can be reused only within the same workspace.
    #[cfg(feature = "matrix-trial")]
    pub(super) startup_placement: bool,
    pub(super) reusable_placement: bool,
    pub(super) decode_prior: residency::DecodePrior,
    pub(super) moving: bool,
    /// Tuning only. Stop decoding here but plan the turn for its full limit,
    /// so lent cache space matches a normal long reply.
    pub(super) decode_cap: Option<usize>,
}

impl Worker {
    pub(super) fn publish_settings(&self, profile: &str) {
        if std::env::var_os("SPUD_CONSOLE_PIPE").is_some() {
            api::console::publish(
                &self.pack,
                self.weight_tiers,
                self.rt.gpu.bytes,
                None,
                serde_json::json!({
                    "tile": self.rt.tile, "experts": self.gpu_experts,
                    "threads": self.rt.pool.current_num_threads(),
                    "kv": self.rt.cache.values, "speculation": self.mode, "profile": profile
                }),
            );
        }
    }

    pub(super) fn supports_images(&self) -> bool {
        #[cfg(feature = "dflash-eval")]
        if self.flash.is_some() {
            return false;
        }
        crate::resident::vision::supported(&self.pack)
    }

    pub(super) fn prepare(
        &mut self,
        request: &mut Completion,
    ) -> Result<(Prompt, usize, Vec<String>)> {
        self.prepare_until(request, || false)
    }

    fn prepare_until(
        &mut self,
        request: &mut Completion,
        cancelled: impl Fn() -> bool,
    ) -> Result<(Prompt, usize, Vec<String>)> {
        let mut budget = request.image_budget(self.rt.cache.ctx);
        let stops = request.validate(&self.model)?;
        let mut images = vec![];
        let mut prefix_matches = true;
        let mut prompt = self.encoder.encode_with(&mut request.chat, |url, ids| {
            ensure!(!cancelled(), "cancelled during image preparation");
            ensure!(
                self.supports_images(),
                "image input requires a pack converted with --mmproj mmproj-BF16.gguf and DFlash2 disabled"
            );
            ensure!(
                hip::readings()?.host_free.saturating_sub(self.headroom) >= plan::VISION_HOST,
                crate::resident::run::MemoryPressure::Host
            );
            if prefix_matches && let Some(prior)=self.rt.gpu.images.get(images.len())
                && let Some(hit)=crate::resident::vision::reuse_prefix(prior,self.vision_device,url,ids,&mut budget)? {
                images.push(hit);
                return Ok(());
            }
            prefix_matches=false;
            crate::resident::vision::append_bounded(&mut images, url, ids, self.vision_max_tokens, &mut budget)
        })?;
        if images.is_empty()
            && let Some(prefix) = &self.prefix
            && let Some(max) = request.reasoning_budget(self.rt.cache.ctx, self.workspace)
        {
            let assets = &self.pack.inventory.tokenizer;
            restore_reasoning(&mut prompt.ids, &prefix.ids, max, |id| {
                tokenizer::piece(assets, id).is_ok_and(|bytes| {
                    !bytes.is_empty() && bytes.iter().all(u8::is_ascii_whitespace)
                })
            });
        }
        let limit = request.limit(self.rt.cache.ctx, prompt.ids.len())?;
        // Reject a forced GPU mismatch before SSE headers or cache changes.
        let reusable = crate::resident::vision::reusable_images(
            &self.rt.gpu.images,
            &images,
            self.vision_device,
        );
        self.rt
            .vision_plan(&self.pack, &images[reusable..], self.vision_device)?;
        // The pad IDs alone cannot distinguish equal-sized images. Keep
        // embeddings and both cache cursors only for the same ordered grids.
        if !crate::resident::vision::merge_images(
            &mut self.rt.gpu.images,
            images,
            self.prefix.as_ref().map(|p| p.live.pos),
            self.vision_device,
        ) {
            self.prefix = None;
        }
        Ok((prompt, limit, stops))
    }

    // Invalidate before prepare, including same-shaped images across projects.
    pub(super) fn switch_workspace(&mut self, workspace: Option<u128>) {
        if self.workspace != workspace {
            self.prefix = None;
            self.rt.gpu.images.clear();
            self.reusable_placement = false;
            self.decode_prior = Default::default();
            self.workspace = workspace;
        }
    }

    pub(super) fn handle(
        &mut self,
        Job {
            mut request,
            mut reply,
            queued_at,
        }: Job,
    ) -> Result<()> {
        if reply.closed() {
            return Ok(());
        }
        self.switch_workspace(reply.workspace());
        let start = Instant::now();
        let queue_s = start.duration_since(queued_at).as_secs_f64();
        let (prompt, limit, stops) = match self.prepare_until(&mut request, || reply.closed()) {
            Ok(ready) => ready,
            Err(e) => {
                dense::report_error(&reply, e, true);
                return Ok(());
            }
        };
        if reply.closed() {
            return Ok(());
        }
        // Keep the lightweight packing counters request-local, including on
        // cancellation. Full operator profiling remains a resident diagnostic.
        self.rt.gpu.diagnostics.q8_cost = Some(Default::default());
        let result = self.generate(&request, &mut reply, prompt, limit, stops, (start, queue_s));
        self.rt.gpu.diagnostics.q8_cost = None;
        if let Err(e) = result {
            let cancelled = reply.closed() && !self.moving;
            if cancelled {
                eprintln!("Request cancelled");
            } else {
                eprintln!("Inference failed: {e:#}");
                match e.downcast_ref::<crate::resident::run::MemoryPressure>() {
                    Some(reason) => reply.resource_exhausted(reason.message()),
                    None => reply.failed(),
                }
            }
            if self.moving {
                return Err(e);
            }
        }
        Ok(())
    }
}
