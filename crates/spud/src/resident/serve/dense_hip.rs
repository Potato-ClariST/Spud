//! One dense worker owns its weights, prefix and staged KV until a switch.
use super::*;
use crate::resident::transformer::Runtime as Device;
use serde_json::json;

pub(super) struct Worker {
    projector: Option<crate::resident::vision::Projector>,
    image_limit: usize,
    previous: Vec<crate::resident::vision::Image>,
    #[cfg(feature = "dflash-eval")]
    draft: bool,
    lookup: bool,
    auto_loans: bool,
    gpu_sampling: bool,
    #[cfg(feature = "dflash-eval")]
    shortlist: bool,
    pub(super) device: Device,
    id: String,
    pub(super) model: Model,
    encoder: Encoder,
    pub(super) prefix: Vec<u32>,
    workspace: Option<u128>,
}

impl Worker {
    pub(crate) fn drain(&mut self) -> Result<()> {
        self.device.drain()
    }
    pub(super) fn load(options: Options, model: Model) -> Result<Self> {
        #[cfg(feature = "dflash-eval")]
        let (mut options, source) = {
            let mut options = options;
            let source = options
                .dflash2
                .as_deref()
                .map(|p| crate::resident::transformer::flash::Source::inspect(p, &model))
                .transpose()?;
            if let Some(src) = &source {
                ensure!(
                    !options.limits.ngram
                        && !options.adaptive_window
                        && options.samples_on_device(),
                    "Muse draft requires GPU sampling without lookup, adaptive window"
                );
                src.configure(&mut options.limits)?;
            }
            (options, source)
        };
        let l = &options.limits;
        ensure!(
            l.kernels.kv_v == plan::KvValue::Q8 && l.kv_k == "q8",
            "dense backend requires Q8/Q8"
        );
        ensure!(
            !options.depth.enabled() && !l.ngram5 && !(l.ngram && l.nc_mtp.is_some()),
            "dense targets support --ngram or a compatible Muse --dflash2 draft"
        );
        let encoder = Encoder::for_model(&model.spec, &model.inventory.tokenizer)?;
        let projector = l
            .mmproj
            .as_deref()
            .map(|p| crate::resident::vision::Projector::open(p, &model.spec))
            .transpose()?;
        let device = Device::configured(&model, l.ctx as usize, Some(l))?;
        #[cfg(feature = "dflash-eval")]
        let device = if let Some(src) = source {
            let mut d = device;
            let installed = match d.install(src) {
                Err(err)
                    if !matches!(
                        err.downcast_ref(),
                        Some(crate::resident::run::MemoryPressure::Dxgi)
                    ) =>
                {
                    return Err(err);
                }
                outcome => outcome,
            };
            let live = crate::hip::readings()?;
            if let Some(mib) = plan::draft_retry_mib(
                live.dxgi_budget,
                live.dxgi_used,
                d.allocated() as u64,
                l.gpu_mib,
            ) {
                eprintln!(
                    "Muse DFlash-2 has insufficient DXGI headroom. Retrying Auto once with {mib} MiB."
                );
                drop(d);
                let path = options
                    .dflash2
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing Muse draft"))?;
                let retry = crate::resident::transformer::flash::Source::inspect(path, &model)?;
                let limits = &mut options.limits;
                limits.gpu_mib = Some(mib);
                retry.configure(limits)?;
                d = Device::configured(&model, limits.ctx as usize, Some(limits))?;
                d.install(retry)?;
            } else {
                installed?;
            }
            d
        } else {
            device
        };
        if std::env::var_os("SPUD_CONSOLE_PIPE").is_some() {
            let l = &options.limits;
            let mode = if options.direct_draft().is_some() {
                "dflash2"
            } else if l.ngram {
                "ngram"
            } else {
                "off"
            };
            api::console::publish(
                &model,
                device.weight_payload,
                device.allocated(),
                projector.as_ref(),
                json!({
                    "tile": device.tile, "kv": "q8", "speculation": mode, "profile": l.profile.status
                }),
            );
        }
        let l = &options.limits;
        Ok(Self {
            #[cfg(feature = "dflash-eval")]
            draft: options.dflash2.is_some(),
            projector,
            image_limit: options.vision_max_tokens,
            previous: vec![],
            lookup: l.ngram,
            auto_loans: l.auto_tile
                && l.profile.active()
                && model.spec.family_id == spud_format::families::muse::ID,
            gpu_sampling: options.samples_on_device(),
            #[cfg(feature = "dflash-eval")]
            shortlist: options.dflash_shortlist,
            device,
            id: options.model_id,
            model,
            encoder,
            prefix: Vec::new(),
            workspace: None,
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
        // Visual placeholder IDs cannot identify the pixels of a previous turn.
        let visual = !images.is_empty();
        #[cfg(feature = "dflash-eval")]
        let visual = visual || self.draft;
        if visual {
            self.prefix.clear();
        }
        let cached = dense::resume_prefix(
            &job.reply,
            &mut self.workspace,
            &mut self.prefix,
            &p.ids,
            || {
                self.device.position = 0;
                Ok(())
            },
        )?;
        let result = self
            .device
            .images(self.projector.as_ref(), images, || job.reply.closed())
            .and_then(|()| self.generate(&mut job, p, limit, stops, cached, !visual));
        if visual {
            self.prefix.clear();
        }
        // No terminal frame until the prefix and GPU are back in sync.
        // A failed restore retires this worker instead of exposing stale KV.
        if result.is_ok() && !job.reply.closed() {
            self.previous = self.device.take_images();
        }
        self.device.restore(self.prefix.len(), result.is_err())?;
        dense::complete(&job.reply, cached, result);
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
        #[cfg(feature = "dflash-eval")]
        let flash = self.draft && job.request.sampling.can_verify(self.gpu_sampling);
        #[cfg(not(feature = "dflash-eval"))]
        let flash = false;
        let mut lookup = direct::lookup(
            reply,
            &self.device,
            self.lookup && self.gpu_sampling,
            &job.request.sampling,
            &prompt,
            self.context(),
            flash,
        );
        #[cfg(feature = "dflash-eval")]
        if self.shortlist {
            lookup.shortlist = Some(0);
        }
        self.device.graph_steps = 0;
        reply.start()?;
        self.device.position = cached;
        self.device.peaks = Default::default();
        let n = prompt.ids.len();
        let cold = self.auto_loans && reuse && cached == 0;
        let (start, prompt_tile) = self.device.with_prompt_tile(n, cold, |device| {
            direct::prefill_prefix(device, &prompt.ids, &mut self.prefix, reuse, reply)
        })?;
        let ((decoded, prefill), replicas) = self.device.with_decode_replicas(
            limit,
            self.auto_loans && (reuse || flash),
            |device| {
                #[cfg(feature = "dflash-eval")]
                if let Some(f) = &device.flash {
                    lookup.dense_draft_width(f.guesses, device.verification_width(f.guesses));
                }
                direct::finish_prefill(device, &prompt.ids, reply)?;
                let prefill = start.elapsed().as_secs_f64();
                let decoded = direct::Stream {
                    model: &self.model,
                    encoder: &self.encoder,
                    sampling: &job.request.sampling,
                    gpu_sampling: self.gpu_sampling,
                    companion: false,
                    prefill,
                    start,
                    input: n - cached,
                    limit,
                    thinking: false,
                    stops,
                }
                .run(device, reply, &mut lookup, |_, _| Ok(false))?;
                Ok((decoded, prefill))
            },
        )?;
        let direct::Decoded {
            p95_ms,
            ids,
            ttft,
            rate,
            stopped,
            on_device,
        } = decoded;
        let extra = reply.desktop_request().map(str::to_owned);
        reply.direct_metrics(
            "Dense",
            json!({"tile":self.device.tile,"prompt_tile":prompt_tile,"replica_layers":replicas,"gpu_allocated":self.device.allocated(),"prompt":n,"cached":cached,"generated":ids.len(),"ctx":self.context(),
            "ttft_s":ttft,"prefill_tps":(n-cached) as f64/prefill,"p95_ms":p95_ms,"decode_tps":rate,"total_s":start.elapsed().as_secs_f64(),
            "gpu_sampling":on_device,"graph_steps":self.device.graph_steps,"tokens_sha256":direct::token_digest(&ids),
            "peaks":self.device.peaks,"speculation":reply.speculation,"lookup":lookup,"kv_k":"q8","kv_v":"q8"})
        );
        if let Some(request_id) = extra {
            eprintln!(
                "Metrics {}",
                json!({"request_id":request_id,"prompt":n,"cached":cached,"generated":ids.len(),
                "ctx":self.context(),"prefill_tile":self.device.tile,"ttft_s":ttft,
                "prefill_tps":(prefill > 0. && n > cached).then(|| (n-cached) as f64/prefill),
                "p95_ms":p95_ms,"decode_tps":rate,"gpu_allocated":self.device.allocated()})
            );
        }
        Ok((n, ids.len(), stopped, prefill, rate))
    }
}
