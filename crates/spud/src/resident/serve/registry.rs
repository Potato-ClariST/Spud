//! The HTTP threads share only immutable registration metadata and one status
//! snapshot. Handles, streams, caches and weight allocations stay on the worker.
#[cfg(feature = "hip")]
use super::*;
#[cfg(feature = "hip")]
use anyhow::Context;
#[cfg(feature = "hip")]
use clap::parser::ValueSource;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, RwLock},
};

#[cfg(feature = "hip")]
mod settings;
#[cfg(feature = "hip")]
use settings::{settings, valid_id};

#[cfg(test)]
mod fixture;
struct Entry {
    id: String,
    path: PathBuf,
    ple: Option<PathBuf>,
    directory: [u8; 32],
    vision: bool,
    context: usize,
}

#[derive(Clone, Copy)]
struct Status {
    index: usize,
    context: usize,
    vision: bool,
}

#[derive(Clone)]
pub(super) struct ModelRegistry {
    entries: Arc<[Entry]>,
    active: Arc<RwLock<Option<Status>>>,
}

impl ModelRegistry {
    #[cfg(feature = "hip")]
    fn open(
        options: &Options,
        args: &clap::ArgMatches,
        #[cfg(feature = "matrix-trial")] stage: &mut crate::resident::staging::Stage,
    ) -> Result<(Self, Model)> {
        let cli = |name| args.value_source(name) == Some(ValueSource::CommandLine);
        let mut paths = vec![];
        if cli("model") {
            paths.push((options.model_id.clone(), options.limits.model.clone()));
        } else {
            ensure!(!cli("model_id"), "--model-id requires --model");
        }
        for item in &options.register {
            let (id, path) = item.split_once('=').context("use --register ID=PATH")?;
            ensure!(!path.is_empty(), "invalid registration");
            paths.push((id.into(), path.into()));
        }
        let mut cleared = std::collections::HashSet::new();
        let mut entries = Vec::<Entry>::new();
        let mut first = None;
        let mut qwen4 = false;
        for (id, path) in paths {
            valid_id(&id)?;
            ensure!(
                entries.iter().all(|m| m.id != id),
                "duplicate model id {id}"
            );
            let ple = if first.is_none() {
                options.limits.ple.clone()
            } else {
                None
            };
            let normal = || Model::open_with_ple(&path, ple.as_deref(), false);
            #[cfg(feature = "matrix-trial")]
            let stream = options.preload_stream || options.implicit_history();
            #[cfg(feature = "matrix-trial")]
            let pack = if stream
                && options.direct_draft().is_none()
                && first.is_none()
                && options.register.is_empty()
                && options.limits.nc_mtp.is_none()
            {
                stage.open(&path, &options.limits, options.preload_stream)
            } else {
                normal()
            };
            #[cfg(not(feature = "matrix-trial"))]
            let pack = normal();
            let pack = pack.with_context(|| format!("registering {id}"))?;
            settings::check_backend(&pack, options)?;
            qwen4 |= pack.spec.is_qwen4();
            let mut effective = settings(args, &id, &path)?;
            effective.limits.ple.clone_from(&ple);
            #[cfg(feature = "dflash-eval")]
            {
                if first.is_some() {
                    effective.dflash2 = None;
                    effective.dflash_q8 = false;
                }
                ensure!(
                    !effective.dflash_q8 || pack.spec.is_nemochonk(),
                    "--dflash-q8 requires a Nano BF16 draft"
                );
                if pack.spec.is_qwen4() {
                    effective.inspect_draft()?;
                } else if effective.dflash2.is_some() {
                    ensure!(
                        pack.spec.is_nemochonk()
                            || pack.spec.family_id == spud_format::families::muse::ID,
                        "--dflash2 requires a Nano, Muse or Qwen4 target"
                    );
                    ensure!(
                        effective.limits.mmproj.is_none(),
                        "direct DFlash2 is text-only"
                    );
                }
            }
            // Metadata for unloaded entries must honor the same locks and
            // profile precedence as load_open. The primary publishes its
            // actual limits before any HTTP service is started.
            if first.is_some() && pack.spec.is_qwen4() && !effective.profile.no_profile {
                effective.profile.resolve(
                    &pack,
                    &mut effective.limits,
                    &mut effective.depth,
                    args,
                )?;
            }
            if first.is_some() && (pack.spec.dense_rules.is_some() || pack.spec.is_nemochonk()) {
                effective.limits.family_defaults(&pack.spec, args);
                effective.resolve_direct(&pack, args)?;
            }
            if pack.spec.dense_rules.is_some() {
                ensure!(
                    effective.limits.kernels.kv_v == plan::KvValue::Q8
                        && effective.limits.kv_k == "q8",
                    "dense registrations require Q8/Q8"
                );
                plan::tiers::check_dense(&pack)?;
            } else if pack.spec.is_nemochonk() {
                ensure!(
                    effective.limits.kernels.kv_v == plan::KvValue::Q8
                        && effective.limits.kv_k == "q8",
                    "nemochonk registrations require Q8/Q8"
                );
                plan::tiers::check_nemochonk(&pack)?;
            }
            let external = first.is_none() && options.limits.mmproj.is_some();
            if let Some(path) = options.limits.mmproj.as_deref().filter(|_| external) {
                ensure!(
                    options.vision_device != crate::resident::vision::Device::Cpu,
                    "external projectors require HIP vision"
                );
                crate::resident::vision::Projector::open(path, &pack.spec)?;
            }
            let vision = external || crate::resident::vision::supported(&pack);
            #[cfg(feature = "dflash-eval")]
            let vision = vision && effective.dflash2.is_none();
            entries.push(Entry {
                id,
                path,
                ple,
                directory: pack.registration()?,
                context: usize::try_from(effective.limits.ctx)?,
                vision,
            });
            if options.clear_expert_history
                && (pack.spec.is_qwen4()
                    || (cfg!(feature = "matrix-trial") && pack.spec.is_nemochonk()))
                && cleared.insert(pack.directory_digest)
            {
                history::History::open(&pack, true)?;
            }
            if first.is_none() {
                first = Some(pack);
            }
        }
        if !qwen4 {
            ensure!(
                options.mtp_copy.is_none(),
                "--mtp-copy requires a Qwen4 registration"
            );
            // Only Qwen4 profiles provide rolling expert placement.
            options.require_rolling()?;
        }
        Ok((
            Self {
                entries: entries.into(),
                active: Arc::default(),
            },
            first.context("supply --model or --register")?,
        ))
    }

    pub(super) fn primary(&self) -> &str {
        &self.entries[0].id
    }
    fn lookup(&self, id: &str) -> Option<usize> {
        self.entries.iter().position(|entry| entry.id == id)
    }
    fn status(&self) -> Option<Status> {
        *self
            .active
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
    fn info(&self, index: usize, active: Option<Status>) -> Status {
        let entry = &self.entries[index];
        active.filter(|s| s.index == index).unwrap_or(Status {
            index,
            context: entry.context,
            vision: entry.vision,
        })
    }
    pub(super) fn max_context(&self) -> usize {
        let active = self.status();
        (0..self.entries.len())
            .map(|i| self.info(i, active).context)
            .max()
            .unwrap()
    }
    pub(super) fn has_vision(&self) -> bool {
        self.entries.iter().any(|e| e.vision)
    }
    pub(super) fn context(&self, id: &str) -> Option<usize> {
        Some(self.info(self.lookup(id)?, self.status()).context)
    }
    fn describe(&self, index: usize, active: Option<Status>, workspace: bool) -> Value {
        let info = self.info(index, active);
        let loaded = active.is_some_and(|s| s.index == index);
        let mut item = json!({"id":self.entries[index].id,"object":"model","created":0,"owned_by":"spud",
            "vision":info.vision,"context_length":info.context,"loaded":loaded,
            "status":if loaded{"loaded"}else{"unloaded"}});
        if workspace {
            item["workspace_queue"] = json!(true);
        }
        item
    }
    pub(super) fn list(&self, workspace: bool) -> Vec<Value> {
        let active = self.status();
        (0..self.entries.len())
            .map(|i| self.describe(i, active, workspace))
            .collect()
    }
    pub(super) fn detail(&self, id: &str, workspace: bool) -> Option<Value> {
        Some(self.describe(self.lookup(id)?, self.status(), workspace))
    }
}

#[cfg(feature = "hip")]
enum Backend {
    Hip(Box<Worker>),
    Scalar(Box<dense::Dense>),
    DenseHip(Box<dense_hip::Worker>),
    NemoChonk(Box<nemochonk_hip::Worker>),
}
#[cfg(feature = "hip")]
pub(super) struct Resident<'a> {
    pub(super) registry: ModelRegistry,
    args: &'a clap::ArgMatches,
    current: Option<(usize, Backend)>,
}

#[cfg(feature = "hip")]
impl<'a> Resident<'a> {
    pub(super) fn start(options: &Options, args: &'a clap::ArgMatches) -> Result<Self> {
        #[cfg(feature = "matrix-trial")]
        let mut stage = crate::resident::staging::Stage::default();
        let (registry, first) = ModelRegistry::open(
            options,
            args,
            #[cfg(feature = "matrix-trial")]
            &mut stage,
        )?;
        let mut worker = Self {
            registry,
            args,
            current: None,
        };
        worker.load(
            0,
            first,
            true,
            #[cfg(feature = "matrix-trial")]
            stage,
        )?;
        Ok(worker)
    }
    fn load(
        &mut self,
        index: usize,
        mut pack: Model,
        startup: bool,
        #[cfg(feature = "matrix-trial")] stage: crate::resident::staging::Stage,
    ) -> Result<()> {
        ensure!(self.current.is_none());
        let entry = &self.registry.entries[index];
        let mut options = settings(self.args, &entry.id, &entry.path)?;
        options.limits.ple.clone_from(&entry.ple);
        if index != 0 {
            options.limits.mmproj = None;
            #[cfg(feature = "dflash-eval")]
            {
                options.dflash2 = None;
                options.dflash_q8 = false;
                options.dflash_shortlist = false;
                options.adaptive_window = false;
            }
        }
        options.clear_expert_history = false;
        options.tune_on_start &= startup;
        // The hot-swap preflight already verified this exact open pack.
        if !startup {
            options.trust_verified = true;
        }
        options.limits.family_defaults(&pack.spec, self.args);
        if pack.spec.is_nemochonk() || pack.spec.dense_rules.is_some() {
            options.resolve_direct(&pack, self.args)?;
            if options.tune_on_start
                && (pack.spec.is_nemochonk()
                    || pack.spec.family_id == spud_format::families::muse::ID)
                && options.samples_on_device()
                && matches!(options.limits.profile.status, "missing" | "invalid")
            {
                if !options.trust_verified {
                    pack.verify_contents()?;
                    options.trust_verified = true;
                }
                let draft = options.direct_draft().map(std::path::Path::to_owned);
                options.profile.tune_missing(
                    &pack,
                    &mut options.limits,
                    &mut options.depth,
                    self.args,
                    draft.as_deref(),
                )?;
            }
            if options.limits.profile.active() {
                let l = &options.limits;
                eprintln!(
                    "Using {} direct profile with {} prompt rows, ctx {}, ngram {}, key {}",
                    l.profile.status,
                    l.prefill_chunk,
                    l.ctx,
                    l.ngram,
                    l.profile.key.as_deref().unwrap_or_default()
                );
            }
        }
        let (worker, context, vision) = if pack.spec.is_qwen4() {
            let w = Worker::load_open(options, self.args, pack)?;
            let info = (w.rt.cache.ctx, w.supports_images());
            (Backend::Hip(Box::new(w)), info.0, info.1)
        } else if pack.spec.is_nemochonk() {
            if self.registry.entries.len() > 1 {
                options.depth = plan::DraftDepth::default();
                options.limits.ngram5 = false;
            }
            let w = nemochonk_hip::Worker::load(
                options,
                pack,
                #[cfg(feature = "matrix-trial")]
                stage,
            )?;
            let ctx = w.context();
            (Backend::NemoChonk(Box::new(w)), ctx, entry.vision)
        } else if pack.spec.dense_rules.is_some() {
            if self.registry.entries.len() > 1 {
                // Explicit draft and lookup flags apply only to workers that
                // have the corresponding resources.
                options.depth = plan::DraftDepth::default();
                options.limits.ngram5 = false;
            }
            let w = dense_hip::Worker::load(options, pack)?;
            let ctx = w.context();
            (Backend::DenseHip(Box::new(w)), ctx, entry.vision)
        } else {
            let w = dense::Dense::load(options, pack)?;
            let context = w.context;
            (Backend::Scalar(Box::new(w)), context, false)
        };
        self.current = Some((index, worker));
        *self
            .registry
            .active
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Status {
            index,
            context,
            vision,
        });
        Ok(())
    }
    fn preflight(&self, index: usize) -> Result<Model> {
        let entry = &self.registry.entries[index];
        let mut pack = Model::open_with_ple(&entry.path, entry.ple.as_deref(), false)?;
        ensure!(
            pack.registration()? == entry.directory,
            "registered model directory changed"
        );
        if pack.spec.dense_rules.is_some() {
            plan::tiers::check_dense(&pack)?;
            let _ = Encoder::for_model(&pack.spec, &pack.inventory.tokenizer)?;
        } else if pack.spec.is_nemochonk() {
            plan::tiers::check_nemochonk(&pack)?;
            let _ = Encoder::for_model(&pack.spec, &pack.inventory.tokenizer)?;
        }
        if pack.spec.is_qwen4() {
            crate::resident::ple::verify_for_serving(&mut pack)?;
        } else {
            pack.verify_contents()?;
        }
        Ok(pack)
    }
    fn unload(&mut self) -> Result<()> {
        api::console::clear_settings();
        *self
            .registry
            .active
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        if let Some((_, worker)) = self.current.take() {
            // A failed fence cannot prove that pending DMA or OVERLAPPED I/O
            // has released these owners. Quarantine until process exit.
            let mut held = std::mem::ManuallyDrop::new(worker);
            match &mut *held {
                Backend::Hip(worker) => worker.recover_request(None)?,
                Backend::DenseHip(worker) => worker.drain()?,
                Backend::NemoChonk(worker) => worker.drain()?,
                Backend::Scalar(_) => {}
            }
            drop(std::mem::ManuallyDrop::into_inner(held));
        }
        Ok(())
    }
    pub(super) fn handle(&mut self, job: Job) -> Result<()> {
        if job.reply.closed() {
            return Ok(());
        }
        job.reply.stage("preparing");
        let index = self
            .registry
            .lookup(&job.request.model)
            .context("unregistered job")?;
        if self.current.as_ref().map(|(i, _)| *i) != Some(index) {
            job.reply.stage("loading");
            let pack = match self.preflight(index) {
                Ok(pack) => pack,
                Err(e) => {
                    eprintln!("Model verification failed: {e:#}");
                    job.reply.resource_exhausted("registered model unavailable");
                    return Ok(());
                }
            };
            if job.reply.closed() {
                return Ok(());
            }
            if let Err(e) = self.unload() {
                job.reply.failed();
                return Err(e.context("retiring worker after failed drain"));
            }
            let result = self.load(
                index,
                pack,
                false,
                #[cfg(feature = "matrix-trial")]
                Default::default(),
            );
            if let Err(e) = result {
                eprintln!("Model load failed: {e:#}");
                job.reply.resource_exhausted("registered model unavailable");
                return Ok(());
            }
        }
        match &mut self.current.as_mut().unwrap().1 {
            Backend::Hip(w) => w.handle(job),
            Backend::DenseHip(w) => w.handle(job),
            Backend::NemoChonk(w) => w.handle(job),
            Backend::Scalar(w) => {
                w.handle(job);
                Ok(())
            }
        }
    }
}

#[cfg(feature = "hip")]
impl Drop for Resident<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.unload() {
            eprintln!("Worker quarantined on shutdown: {e:#}");
        }
    }
}
