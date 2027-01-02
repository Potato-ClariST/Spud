//! Dedicated NemoChonk HTTP worker with GDP/KV/IdxK prefix restore and 3-tier traffic stats.
use super::*;
use crate::resident::nemochonk::Runtime as Device;
use serde_json::json;

mod speculate;
pub(super) struct Worker {
    projector: Option<crate::resident::vision::Projector>,
    image_limit: usize,
    previous: Vec<crate::resident::vision::Image>,
    lookup: bool,
    auto_loans: bool,
    draft: bool,
    gpu_sampling: bool,
    #[cfg(feature = "dflash-eval")]
    shortlist: bool,
    depth: usize,
    pub(super) device: Device,
    id: String,
    pub(super) model: Model,
    encoder: Encoder,
    pub(super) prefix: Vec<u32>,
    workspace: Option<u128>,
    #[cfg(feature = "matrix-trial")]
    history: Option<history::History>,
    #[cfg(feature = "matrix-trial")]
    fresh: Option<Vec<Vec<u32>>>,
}

impl Worker {
    pub(crate) fn drain(&mut self) -> Result<()> {
        self.device.drain()
    }
    pub(super) fn load(
        options: Options,
        model: Model,
        #[cfg(feature = "matrix-trial")] mut stage: crate::resident::staging::Stage,
    ) -> Result<Self> {
        #[cfg(feature = "dflash-eval")]
        let (options, draft) = {
            let mut options = options;
            if let Some(path) = &options.dflash2 {
                ensure!(
                    options.samples_on_device(),
                    "Nano DFlash2 requires GPU sampling"
                );
                crate::resident::nemochonk::flash::configure(
                    path,
                    &model,
                    &mut options.limits,
                    options.dflash_q8,
                )?;
            }
            let draft = options.dflash2.is_some();
            (options, draft)
        };
        #[cfg(not(feature = "dflash-eval"))]
        let draft = false;
        #[cfg(feature = "matrix-trial")]
        let options = options.with_history(&model);
        let l = &options.limits;
        ensure!(
            l.kernels.kv_v == plan::KvValue::Q8 && l.kv_k == "q8",
            "nemochonk backend requires Q8/Q8"
        );
        ensure!(
            !options.depth.enabled() && !l.ngram5 && !(l.ngram && l.nc_mtp.is_some()),
            "use --mtp <companion.gguf> and --mtp-depth for NemoChonk"
        );
        let model = l.companion(model)?;
        let depth = if model.spec.mtp.is_some() {
            l.nc_depth as usize
        } else {
            0
        };
        let encoder = Encoder::for_model(&model.spec, &model.inventory.tokenizer)?;
        let projector = l
            .mmproj
            .as_deref()
            .map(|p| crate::resident::vision::Projector::open(p, &model.spec))
            .transpose()?;
        #[cfg(not(feature = "matrix-trial"))]
        let device = Device::configured(&model, l.ctx as usize, Some(l))?;
        #[cfg(feature = "matrix-trial")]
        let history = if draft || depth != 0 {
            if options.expert_history {
                eprintln!("Nano history skipped for draft/companion");
            }
            None
        } else {
            history::History::for_serve(&model, &options)?
        };
        #[cfg(feature = "matrix-trial")]
        let device = if options.preload_experts
            && let Some(h) = &history
        {
            stage.validate(&model);
            Device::with_prior(
                &model,
                l.ctx as usize,
                l,
                &h.nano_prior(),
                options.preload_parallel,
                stage,
            )?
        } else {
            drop(stage);
            Device::configured(&model, l.ctx as usize, Some(l))?
        };
        #[cfg(feature = "dflash-eval")]
        let device = {
            let mut device = device;
            if let Some(f) = &mut device.flash {
                f.adaptive = options.adaptive_window;
            }
            device
        };
        if std::env::var_os("SPUD_CONSOLE_PIPE").is_some() {
            let mode = if draft {
                "dflash2"
            } else if depth > 0 {
                "mtp"
            } else if l.ngram {
                "ngram"
            } else {
                "off"
            };
            api::console::publish(
                &model,
                device.weights_summary,
                device.allocated(),
                projector.as_ref(),
                json!({
                    "tile": device.tile, "kv": "q8", "speculation": mode, "profile": l.profile.status
                }),
            );
        }
        Ok(Self {
            projector,
            image_limit: options.vision_max_tokens,
            previous: vec![],
            lookup: l.ngram,
            auto_loans: l.auto_tile && l.profile.active() && depth == 0 && !draft,
            draft,
            gpu_sampling: options.samples_on_device(),
            #[cfg(feature = "dflash-eval")]
            shortlist: options.dflash_shortlist,
            depth,
            device,
            id: options.model_id,
            model,
            encoder,
            prefix: Vec::new(),
            workspace: None,
            #[cfg(feature = "matrix-trial")]
            history,
            #[cfg(feature = "matrix-trial")]
            fresh: None,
        })
    }
    pub(super) fn context(&self) -> usize {
        self.device.ctx
    }
    pub(super) fn handle(&mut self, mut job: Job) -> Result<()> {
        if job.reply.closed() {
            return Ok(());
        }
        let mut previous = std::mem::take(&mut self.previous);
        if self.workspace != job.reply.workspace() {
            previous.clear();
        }
        let ready = direct::Turn::prepare(
            &mut job,
            &self.id,
            &self.encoder,
            self.projector.as_ref(),
            self.image_limit,
            self.context(),
            previous,
        );
        let direct::Turn {
            prompt: p,
            limit,
            stops,
            images,
        } = match ready {
            Ok(v) => v,
            Err(e) => {
                dense::report_error(&job.reply, e, true);
                return Ok(());
            }
        };
        if job.reply.closed() {
            return Ok(());
        }
        // The target checkpoint contains neither image features nor the draft KV ring.
        let reuse = images.is_empty() && !self.draft;
        if !reuse {
            self.prefix.clear();
        }
        let cached = dense::resume_prefix(
            &job.reply,
            &mut self.workspace,
            &mut self.prefix,
            &p.ids,
            || self.device.reset_state(),
        )?;
        #[cfg(feature = "matrix-trial")]
        {
            self.fresh = None;
            self.device.committed = None;
        }
        let result = self
            .device
            .images(self.projector.as_ref(), images, || job.reply.closed())
            .and_then(|()| self.generate(&mut job, p, limit, stops, cached, reuse));
        if !reuse {
            self.prefix.clear();
        }
        if result.is_ok() && !job.reply.closed() {
            self.previous = self.device.take_images();
        }
        self.device.restore(self.prefix.len())?;
        match result {
            Ok((n, count, stopped, prefill, decode)) if !job.reply.closed() => {
                if let Err(error) = job.reply.finish(n, cached, count, stopped, prefill, decode) {
                    eprintln!("Completion delivery failed {error:#}");
                    return Ok(());
                }
                #[cfg(feature = "matrix-trial")]
                if let Some(history) = &mut self.history
                    && let Some(prompt) = self.fresh.take()
                {
                    if let Err(error) = history.record(&prompt) {
                        eprintln!("Could not save Nano history: {error}");
                    }
                    if let Some(rows) = self.device.committed.take() {
                        history.record_decode(&rows);
                    }
                }
            }
            Err(error) if !job.reply.closed() => {
                eprintln!("NemoChonk request failed {error:#}");
                dense::report_error(&job.reply, error, false);
            }
            _ => eprintln!(
                "NemoChonk request cancelled, restored {} prefix tokens",
                self.prefix.len()
            ),
        }
        Ok(())
    }

    fn generate(
        &mut self,
        job: &mut Job,
        prompt: Prompt,
        limit: usize,
        stops: Vec<String>,
        cached: usize,
        reuse: bool,
    ) -> Result<dense::Generated> {
        let reply = &mut job.reply;
        reply.speculation = if self.depth == 0 { "off" } else { "companion" };
        let mut lookup = direct::lookup(
            reply,
            &self.device,
            self.lookup && self.gpu_sampling,
            &job.request.sampling,
            &prompt,
            self.context(),
            self.draft && job.request.sampling.can_verify(self.gpu_sampling),
        );
        #[cfg(feature = "dflash-eval")]
        if let Some(f) = &self.device.flash {
            lookup.draft_width(f.guesses, 3);
        }
        #[cfg(feature = "dflash-eval")]
        if self.shortlist {
            lookup.shortlist = Some(0);
        }
        reply.start()?;
        if cached == 0 {
            self.device.reset_state()?;
        } else {
            self.device.position = cached;
        }
        self.device.peaks = Default::default();
        self.device.traffic = Default::default();
        self.device.breakdown.gdp_s = 0.0;
        self.device.breakdown.sparse_attn_s = 0.0;
        self.device.breakdown.moe_s = 0.0;
        self.device.breakdown.shared_dense_s = 0.0;
        self.device.breakdown.hc_embed_head_s = 0.0;
        let n = prompt.ids.len();
        self.device.loan_end = if self.auto_loans && reuse {
            crate::ops::workspace::Pool::decode_start(n, limit, 5, self.device.ctx)
        } else {
            None
        };
        let start = direct::prefill_prefix(
            &mut self.device,
            &prompt.ids,
            &mut self.prefix,
            reuse,
            reply,
        )?;
        let promotions = direct::finish_prefill(&mut self.device, &prompt.ids, reply)?;
        #[cfg(feature = "matrix-trial")]
        if cached == 0
            && reuse
            && let Some(h) = &self.history
        {
            self.fresh = self.device.start_history(h.tracks_decode());
        }
        let prefill = start.elapsed().as_secs_f64();
        let prefill_traffic = self.device.traffic;
        self.device.traffic = Default::default();
        let mut mtp = speculate::Stats::default();
        let direct::Decoded {
            p95_ms,
            ids,
            ttft,
            rate,
            stopped,
            on_device,
        } = direct::Stream {
            model: &self.model,
            encoder: &self.encoder,
            sampling: &job.request.sampling,
            gpu_sampling: self.gpu_sampling,
            companion: self.depth > 0,
            prefill,
            start,
            input: n - cached,
            limit,
            thinking: prompt.thinking,
            stops,
        }
        .run(&mut self.device, reply, &mut lookup, |device, round| {
            let pos = device.position;
            let width = if pos < 2048 { 16 - pos % 16 } else { 5 };
            let k = self
                .depth
                .min(limit - round.ids.len() - 1)
                .min(width - 1)
                .min(device.ctx - pos - 1);
            if k == 0 {
                return Ok(false);
            }
            mtp.step(
                device,
                k,
                round.on_device,
                round.sampling,
                round.ids,
                round.pending,
                round.logits,
                || round.reply.closed(),
            )?;
            Ok(true)
        })?;
        let dt = self.device.traffic;
        let dec_steps = ids.len().saturating_sub(1);
        let mapped_gb_per_tok = if dec_steps > 0 {
            (dt.mapped_bytes as f64 / 1e9) / dec_steps as f64
        } else {
            0.0
        };
        let pageable_gb_per_tok = if dec_steps > 0 {
            (dt.pageable_bytes as f64 / 1e9) / dec_steps as f64
        } else {
            0.0
        };
        let metrics = json!({
            "prompt": n,
            "cached": cached,
            "generated": ids.len(),
            "ctx": self.context(),
            "tile": self.device.tile,
            "promotions":promotions,
            "prefill_promotion_bytes":prefill_traffic.promotion_bytes,
            "borrowed_slots":self.device.borrowed,
            "kv_loan_start": self.device.loan_end,
            "decode_promotions":self.device.online,
            "decode_promotion_gb_per_tok":dt.promotion_bytes as f64/1e9/dec_steps.max(1) as f64,
            "decode_staged_bytes":dt.staged_bytes,
            "prefill_staged_bytes":prefill_traffic.staged_bytes,
            "ttft_s": ttft,
            "prefill_tps": (n - cached) as f64 / prefill,
            "p95_ms":p95_ms,"decode_tps": rate,
            "total_s": start.elapsed().as_secs_f64(),
            "weights": self.device.weights_summary,
            "gpu_allocated": self.device.allocated(),
            "peaks": self.device.peaks,
            "breakdown": if self.device.breakdown.enabled { Some(self.device.breakdown) } else { None },
        "prefill_hits": {"vram": prefill_traffic.vram_hits, "mapped": prefill_traffic.mapped_hits, "pageable": prefill_traffic.pageable_hits},
            "decode_hits": {"vram": dt.vram_hits, "mapped": dt.mapped_hits, "pageable": dt.pageable_hits},
            "decode_mapped_gb_per_tok": mapped_gb_per_tok,
            "decode_pageable_gb_per_tok": pageable_gb_per_tok,
            "gpu_sampling": on_device,
            "speculation": reply.speculation,"lookup":lookup,
            "mtp_depth":self.depth,"mtp":mtp,
            "tokens_sha256":direct::token_digest(&ids),
            "kv_k": "q8",
            "kv_v": "q8",
        });
        #[cfg(feature = "matrix-trial")]
        let metrics = {
            let mut data = metrics;
            if dt.demand != [0; 2] {
                data["window_cache"] = json!({"hits": dt.demand[0], "fills": dt.demand[1], "ways": self.device.pair_ways()});
            }
            data
        };
        if let Some(request_id) = reply.desktop_request() {
            eprintln!(
                "Metrics {}",
                json!({"request_id":request_id,"prompt":n,"cached":cached,
                "generated":ids.len(),"ctx":self.context(),"prefill_tile":self.device.tile,
                "ttft_s":ttft,"prefill_tps":metrics["prefill_tps"],"decode_tps":rate,
                "gpu_allocated":self.device.allocated()})
            );
        }
        reply.direct_metrics("NemoChonk", metrics);
        Ok((n, ids.len(), stopped, prefill, rate))
    }
}
