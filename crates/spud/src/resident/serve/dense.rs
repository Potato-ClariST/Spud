//! Small FP32 reference models exercise the same admission, cancellation,
//! sampling and response path without allocating any HIP or PLE resources.
use super::*;
use spud_reference::dense::DenseModel;

pub(super) struct Dense {
    model: DenseModel,
    pack: Model,
    id: String,
    encoder: Encoder,
    pub(super) context: usize,
}

pub(super) fn report_error(reply: &Reply, e: anyhow::Error, invalid: bool) {
    if let Some(pressure) = e.downcast_ref::<crate::resident::run::MemoryPressure>() {
        reply.resource_exhausted(pressure.message());
    } else if invalid {
        reply.invalid(e);
    } else {
        reply.failed();
    }
}
pub(super) fn flush(reply: &mut Reply, parser: &mut output::Parser) -> Result<bool> {
    if reply.closed() {
        return Ok(false);
    }
    reply.emit(parser.finish())?;
    Ok(!reply.closed())
}
pub(super) type Generated = (usize, usize, bool, f64, Option<f64>);

pub(super) fn prepare(
    job: &mut Job,
    id: &str,
    encoder: &Encoder,
    ctx: usize,
) -> Result<(Prompt, usize, Vec<String>)> {
    let stops = job.request.validate(id)?;
    let prompt = encoder.encode(&mut job.request.chat)?;
    ensure!(!prompt.ids.is_empty(), "empty prompt");
    let limit = job.request.limit(ctx, prompt.ids.len())?;
    Ok((prompt, limit, stops))
}

pub(super) fn resume_prefix(
    reply: &Reply,
    workspace: &mut Option<u128>,
    prefix: &mut Vec<u32>,
    prompt: &[u32],
    reset: impl FnOnce() -> Result<()>,
) -> Result<usize> {
    if *workspace != reply.workspace() {
        prefix.clear();
        reset()?;
        *workspace = reply.workspace();
    }
    Ok(
        if prompt.len() > prefix.len() && prompt.starts_with(prefix) {
            prefix.len()
        } else {
            0
        },
    )
}

// Device restore must already have succeeded. No error after this point can
// retire a healthy worker, even if the receiver goes away mid-trailer.
pub(super) fn complete(reply: &Reply, cached: usize, result: Result<Generated>) {
    match result {
        Ok((n, count, stopped, prefill, decode)) => {
            if let Err(e) = reply.finish(n, cached, count, stopped, prefill, decode) {
                eprintln!("Completion delivery failed {e:#}");
            }
        }
        Err(error) if !reply.closed() => {
            eprintln!("Request failed {error:#}");
            report_error(reply, error, false);
        }
        Err(_) => {}
    }
}

impl Dense {
    pub(super) fn load(options: Options, mut pack: Model) -> Result<Self> {
        if !options.trust_verified {
            pack.verify_contents()?;
        }
        plan::reference_plan(&pack, &options.limits)?;
        let model = DenseModel::load(&pack)?;
        if std::env::var_os("SPUD_CONSOLE_PIPE").is_some() {
            let weights = plan::tiers::Bytes {
                pageable: pack.inventory.tensors.iter().map(|t| t.stored_bytes).sum(),
                ..Default::default()
            };
            api::console::publish(&pack, weights, 0, None, serde_json::json!({"cpu": true}));
        }
        let encoder = Encoder::for_model(&pack.spec, &pack.inventory.tokenizer)?;
        Ok(Self {
            model,
            pack,
            encoder,
            id: options.model_id,
            context: usize::try_from(options.limits.ctx)?,
        })
    }
    pub(super) fn handle(&self, mut job: Job) {
        if job.reply.closed() {
            return;
        }
        let ready = prepare(&mut job, &self.id, &self.encoder, self.context);
        match ready {
            Ok((prompt, limit, stops)) => {
                if let Err(e) = self.generate(&mut job, prompt, limit, stops)
                    && !job.reply.closed()
                {
                    eprintln!("Reference inference failed: {e:#}");
                    report_error(&job.reply, e, false);
                }
            }
            Err(e) => report_error(&job.reply, e, true),
        }
    }
    fn generate(
        &self,
        job: &mut Job,
        prompt: Prompt,
        limit: usize,
        stops: Vec<String>,
    ) -> Result<()> {
        let reply = &mut job.reply;
        let mut state = self.model.state(self.context)?;
        reply.start()?;
        let start = Instant::now();
        let n = prompt.ids.len();
        let mut logits = Vec::new();
        for (i, &id) in prompt.ids.iter().enumerate() {
            if reply.closed() {
                return Ok(());
            }
            logits = state.step(id, i + 1 == n)?;
        }
        let prefill = start.elapsed().as_secs_f64();
        let decode = Instant::now();
        let mut parser = output::Parser::new(prompt.thinking, stops);
        let mut generated = vec![];
        while generated.len() < limit && !reply.closed() {
            ensure!(
                logits.iter().all(|x| x.is_finite()),
                "nonfinite dense logits"
            );
            let id = job.request.sampling.pick_row(&mut logits, &generated, &[]);
            generated.push(id);
            if self.encoder.dialect().terminal(id) {
                parser.stopped = true;
                break;
            }
            reply.emit(parser.text(&tokenizer::piece(&self.pack.inventory.tokenizer, id)?))?;
            if parser.stopped || generated.len() == limit {
                break;
            }
            logits = state.step(id, true)?;
        }
        if !flush(reply, &mut parser)? {
            return Ok(());
        }
        let t = decode.elapsed().as_secs_f64();
        let count = generated.len();
        let rate = (count > 1 && t > 0.).then(|| (count - 1) as f64 / t);
        reply.scalar_result(n, count, prefill, rate);
        reply.finish(n, 0, count, parser.stopped, prefill, rate)
    }
}
