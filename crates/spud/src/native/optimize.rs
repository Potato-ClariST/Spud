use super::*;

#[derive(clap::Args, Default)]
pub struct Options {
    #[arg(long)]
    pub(super) model: PathBuf,
    /// Page-aligned Q8_0 companion for a direct Qwen4 GGUF.
    #[arg(long)]
    pub(super) ple: Option<PathBuf>,
    /// Tune without the embedded MTP block. Packs without one need no flag.
    #[arg(long)]
    pub(super) no_mtp: bool,
    /// Tune with this DFlash2 draft, a GGUF file or the pinned directory.
    #[cfg(feature = "dflash-eval")]
    #[arg(long, conflicts_with_all = ["no_mtp","mtp_ngram"])]
    pub(super) dflash2: Option<PathBuf>,
    #[arg(long,default_value="default",value_parser=crate::plan::profile::environment)]
    pub(super) environment: String,
    /// Use FP32 sparse page scores for this invocation.
    #[arg(long)]
    pub(super) exact_scores: bool,
    /// Use the earlier Q8 kernels for long prompts in this invocation.
    #[arg(long)]
    pub(super) q8_prompt: bool,
    #[arg(long,default_value="3",value_parser=clap::value_parser!(u32).range(3..=7))]
    pub(super) runs: u32,
    #[arg(long)]
    pub(super) ctx: Option<u64>,
    #[arg(long)]
    threads: Option<u64>,
    #[arg(long)]
    prefill_chunk: Option<u64>,
    #[arg(long)]
    ple_queue_depth: Option<u32>,
    #[arg(long)]
    gpu_mib: Option<u64>,
    #[arg(long)]
    gpu_experts: Option<u32>,
    #[arg(long)]
    host_headroom_mib: Option<u64>,
    #[arg(long,value_parser=["q8","q4","nvfp4"])]
    kv_v: Option<String>,
    /// Smallest DXGI margin a winning placement may reach. The default
    /// matches the reserve `serve` keeps before it reloads with fewer experts.
    #[arg(long, default_value_t = crate::plan::MIN_GPU_MARGIN_MIB)]
    pub(super) min_gpu_margin_mib: u64,
    #[arg(long, default_value = "14938")]
    port: u16,
    #[arg(long)]
    trust_verified: bool,
    /// Inspect a matching saved profile.
    #[arg(long, group = "action")]
    show: bool,
    /// Measure without writing a profile.
    #[arg(long, group = "action")]
    preview: bool,
    /// Start a foreground server with saved defaults and any explicit overrides.
    #[arg(long, group = "action")]
    serve: bool,
    /// Accepted for older scripts. Also permits a pinned --gpu-experts.
    #[arg(long,conflicts_with_all=["show","serve"])]
    suite: bool,
    #[arg(skip)]
    pub(super) browser: bool,
    /// Require prompt lookup. With direct models automatic tuning also tests it when left open.
    #[arg(long = "ngram", conflicts_with = "no_mtp")]
    mtp_ngram: bool,
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    dflash_q8: bool,
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    adaptive_window: bool,
    #[cfg(feature = "dflash-eval")]
    #[arg(long, requires = "dflash2")]
    dflash_shortlist: bool,
}

fn flags(c: &mut Command, s: &Value) {
    for (k, v) in s.as_object().unwrap() {
        if v.is_null() {
            continue;
        }
        c.arg(format!("--{}", k.replace('_', "-"))).arg(
            v.as_str()
                .map(str::to_string)
                .unwrap_or_else(|| v.to_string()),
        );
        if k == "kv_v" {
            c.args(["--kv-k", if v == "nvfp4" { "nvfp4" } else { "q8" }]);
        }
    }
}

impl Options {
    pub(super) fn mode(&self) -> &'static str {
        if self.draft().is_some() {
            "dflash2"
        } else if self.no_mtp {
            "off"
        } else if self.mtp_ngram {
            "mtp-2+ngram"
        } else {
            "mtp-2"
        }
    }
    fn draft(&self) -> Option<&Path> {
        #[cfg(feature = "dflash-eval")]
        {
            self.dflash2.as_deref()
        }
        #[cfg(not(feature = "dflash-eval"))]
        None
    }
    fn identity(&self) -> Result<Value> {
        identity(&self.model, self.ple.as_deref(), self.draft())
    }
    pub(super) fn browser_locks(&mut self) -> Result<()> {
        let l = crate::plan::locks::Locks::load(&self.environment)?;
        self.threads = l.threads;
        self.prefill_chunk = l.prefill_chunk;
        self.gpu_experts = l.gpu_experts;
        self.ple_queue_depth = l.ple_queue_depth;
        Ok(())
    }
    pub(super) fn explicit(&self) -> Value {
        let mut v = json!({"ctx":self.ctx,"threads":self.threads,"prefill_chunk":self.prefill_chunk,
            "ple_queue_depth":self.ple_queue_depth,"gpu_mib":self.gpu_mib,"gpu_experts":self.gpu_experts,
            "host_headroom_mib":self.host_headroom_mib,"kv_v":self.kv_v});
        v.as_object_mut().unwrap().retain(|_, x| !x.is_null());
        v
    }
    pub(super) fn defaults(&self) -> Value {
        let mut v = json!({"ctx":262144,"threads":crate::plan::default_threads(),
            "prefill_chunk":2048,"kv_v":"q8","gpu_mib":null,
            "host_headroom_mib":crate::plan::DEFAULT_HOST_HEADROOM_MIB});
        v.as_object_mut()
            .unwrap()
            .extend(self.explicit().as_object().unwrap().clone());
        v
    }
    fn base(&self, action: &str) -> Result<Command> {
        let mut c = cli(action)?;
        c.args(self.exact_scores.then_some("--exact-scores"));
        c.args(self.q8_prompt.then_some("--q8-prompt"));
        c.arg("--model")
            .arg(&self.model)
            .args(["--environment", &self.environment]);
        if let Some(ple) = &self.ple {
            c.arg("--ple").arg(ple);
        }
        if self.no_mtp {
            c.arg("--no-mtp");
        }
        if let Some(draft) = self.draft() {
            c.arg("--dflash2").arg(draft);
            #[cfg(feature = "dflash-eval")]
            {
                c.args(self.dflash_q8.then_some("--dflash-q8"));
                c.args(self.adaptive_window.then_some("--adaptive-window"));
                c.args(self.dflash_shortlist.then_some("--dflash-shortlist"));
            }
        }
        if self.mtp_ngram {
            c.arg("--ngram");
        }
        Ok(c)
    }
    fn kernels(&self, c: &mut Command) {
        c.args(crate::plan::automatic::worker_args());
        if self.mode().starts_with("mtp-2") {
            c.arg("--mtp-2");
        }
    }
    fn serving(&self, c: &mut Command) {
        c.args(["--elastic-experts", "--paired-mmq", "--rolling-experts"]);
        if self.mode().starts_with("mtp-2") {
            c.arg("--mtp-adaptive-vocab");
        }
    }
    pub(super) fn command(&self, action: &str, settings: &Value) -> Result<Command> {
        let mut c = self.base(action)?;
        c.arg("--no-profile");
        self.kernels(&mut c);
        flags(&mut c, settings);
        if action == "serve" {
            self.serving(&mut c);
            c.arg("--trust-verified");
        } else {
            c.arg("--json");
        }
        Ok(c)
    }
    pub(super) fn plan(&self, settings: &Value, key: Option<&str>) -> Result<Value> {
        let r = output(&mut self.command("plan", settings)?)?;
        let id = profile_key(&r)?;
        let p = &r["placement"];
        ensure!(
            r["schema"] == 1
                && r["units"] == "bytes"
                && r["fits"] == true
                && r["speculation"] == self.mode()
                && key.is_none_or(|k| k == id)
                && number(p, "gpu_required")? <= number(&r["budget"], "gpu_available")?
                && ["ctx", "threads", "kv_v", "prefill_chunk"]
                    .iter()
                    .all(|k| r[*k] == settings[*k])
                && (settings["gpu_experts"].is_null()
                    || p["gpu_experts"] == settings["gpu_experts"])
                && number(&r["budget"], "host_headroom")?
                    == number(settings, "host_headroom_mib")?
                        .checked_mul(MIB)
                        .context("headroom overflow")?
                && (!self.browser
                    || (p["kernels"]["gpu_prompt_groups"] == true
                        && p["reserve"]["prefill_tile"] == settings["prefill_chunk"])),
            "plan unavailable, settings or profile changed"
        );
        bounds(&r)?;
        Ok(r)
    }
    /// Compare the settings the browser setup left open at its placement.
    pub(super) fn refine(&self, settings: &Value, key: &str) -> Result<(Value, Value)> {
        let mut fixed = settings.clone();
        for (k, locked) in [
            ("threads", self.threads.is_some()),
            ("ple_queue_depth", self.ple_queue_depth.is_some()),
        ] {
            if !locked {
                fixed.as_object_mut().unwrap().remove(k);
            }
        }
        if fixed == *settings {
            return Ok((fixed, Value::Null));
        }
        let mut c = self.command("bench", &fixed)?;
        c.arg("--trust-verified");
        // The browser worker serves without these, so compare without them.
        use crate::plan::automatic::PROFILE_ONLY as OFF;
        c.args(OFF.map(|k| format!("--{}=false", k.replace('_', "-"))));
        let report = self.measure(&mut c)?;
        if report["unchanged"] == true {
            return Ok((settings.clone(), Value::Null));
        }
        let mut chosen = winner(&report, &fixed, key, self.mode(), self.runs)?["settings"].clone();
        // The worker flags already fix these, and some take no value.
        let on = ["prefetch_experts", "map_embedding"].map(|k| (k, true));
        for (k, v) in on.into_iter().chain(OFF.map(|k| (k, false))) {
            let value = chosen.as_object_mut().unwrap().remove(k);
            ensure!(value == Some(Value::Bool(v)), "worker kernels changed");
        }
        Ok((chosen, report))
    }
    /// Manual kernels enable the embedded draft, so turn it off for a pack
    /// without one. A DFlash2 draft replaces it and keeps the saved kernels.
    fn adapt(&mut self, has_block: impl FnOnce() -> Result<bool>) -> Result<()> {
        if self.kv_v.is_some() && self.draft().is_none() && !has_block()? {
            self.no_mtp = true;
        }
        Ok(())
    }
    #[cfg(test)]
    fn serve_command(&self) -> Result<Command> {
        self.serve_for(false)
    }
    fn serve_for(&self, direct: bool) -> Result<Command> {
        let mut c = self.base("serve")?;
        c.arg("--port").arg(self.port.to_string());
        if self.trust_verified {
            c.arg("--trust-verified");
        }
        let mut explicit = self.explicit();
        if self.draft().is_some() || direct {
            // The draft only supports Q8/Q8, which its profile already uses.
            // Repeating the flag would select manual kernels and skip it.
            ensure!(
                self.kv_v.as_deref().is_none_or(|v| v == "q8"),
                "DFlash2 and direct models need Q8/Q8 KV"
            );
            explicit.as_object_mut().unwrap().remove("kv_v");
        } else if self.kv_v.is_some() {
            self.kernels(&mut c);
            self.serving(&mut c);
        }
        flags(&mut c, &explicit);
        Ok(c)
    }
    fn measure(&self, c: &mut Command) -> Result<Value> {
        c.args(["--suite", "tune"])
            .args(["--runs", &self.runs.to_string()])
            .args(["--min-gpu-margin-mib", &self.min_gpu_margin_mib.to_string()]);
        trial::report(c)
    }
}

pub(crate) mod sweep;
mod trial;
use crate::plan::profile::{FOLDER, KIND, PROFILE_KERNEL_EPOCH};
use crate::resident::serve::bench::TUNE_WORKLOAD;
pub(super) use sweep::{ExpertRange, bounds};
use sweep::{profile_key, winner};

/// A single bench process runs the search. Direct models rebuild the device
/// placement for each tile, reusing the verified host handle.
fn optimize(o: &Options, expected: Option<&str>) -> Result<Value> {
    ensure!(matches!(o.runs, 3 | 5 | 7), "choose 3, 5 or 7 rounds");
    let started = Instant::now();
    let files = o.identity()?;
    let pins = o.explicit();
    let mut c = o.base("bench")?;
    c.arg("--json");
    if o.trust_verified {
        c.arg("--trust-verified");
    }
    flags(&mut c, &pins);
    let mut report = o.measure(&mut c)?;
    let key = profile_key(&report)?.to_owned();
    ensure!(expected.is_none_or(|k| k == key), "changed profile key");
    ensure!(
        o.identity()? == files,
        "model, sidecar, draft or executable changed"
    );
    if report["unchanged"] == true {
        return Ok(json!({"unchanged":true,"profile_key":key}));
    }
    let mode = report["speculation"]
        .as_str()
        .context("missing speculation mode")?
        .to_owned();
    ensure!(
        mode == o.mode()
            || (mode == "off" && o.mode() == "mtp-2")
            || (report["direct"] == true && mode == "ngram" && !o.no_mtp && o.draft().is_none()),
        "unexpected speculation mode {mode}"
    );
    let best = winner(&report, &pins, &key, &mode, o.runs)?.clone();
    let (ple, draft) = (report["ple_digest"].take(), report["dflash_digest"].take());
    let mut data = json!({"schema":2,"kind":KIND,"profile_key":key,"environment":o.environment,
        "speculation":mode,"ple_digest":ple,"dflash_digest":draft,
        "runtime":{"version":env!("CARGO_PKG_VERSION"),"kernel_epoch":PROFILE_KERNEL_EPOCH},
        "workload":TUNE_WORKLOAD,"settings":best["settings"],"runs":o.runs,
        "measured_utc":chrono::DateTime::<chrono::Utc>::from(std::time::SystemTime::now()).to_rfc3339(),
        "tuning_s":started.elapsed().as_secs_f64(),"median_decode_tps":best["decode_tps"]});
    for name in [
        "prefill_tps",
        "decode_tps",
        "score_s",
        "p95_ms",
        "min_gpu_gb_s",
        "min_dxgi_margin_mib",
    ] {
        data[name] = best[name].clone();
    }
    data["hardware"] = report;
    if !o.preview {
        let path = directory(FOLDER)?.join(format!("{key}.json"));
        save(&path, &data)?;
        data["profile_path"] = json!(path);
    }
    Ok(data)
}
/// Returns whether a profile was saved. There is none without alternatives.
pub(crate) fn automatic(
    limits: &crate::plan::Limits,
    draft: Option<&Path>,
    environment: &str,
    key: &str,
    supplied: &clap::ArgMatches,
) -> Result<bool> {
    #[cfg(not(feature = "dflash-eval"))]
    let _ = (draft, supplied);
    let o = Options {
        model: limits.model.clone(),
        ple: limits.ple.clone(),
        no_mtp: limits.no_mtp,
        mtp_ngram: limits.ngram,
        #[cfg(feature = "dflash-eval")]
        dflash2: draft.map(Path::to_owned),
        #[cfg(feature = "dflash-eval")]
        dflash_q8: supplied.get_flag("dflash_q8"),
        #[cfg(feature = "dflash-eval")]
        adaptive_window: supplied.get_flag("adaptive_window"),
        #[cfg(feature = "dflash-eval")]
        dflash_shortlist: supplied.get_flag("dflash_shortlist"),
        environment: environment.into(),
        exact_scores: limits.exact_scores,
        q8_prompt: limits.kernels.q8_prompt,
        runs: 3,
        min_gpu_margin_mib: crate::plan::MIN_GPU_MARGIN_MIB,
        trust_verified: true,
        ..Default::default()
    };
    Ok(optimize(&o, Some(key))?["unchanged"] != true)
}
pub fn run(mut o: Options) -> Result<()> {
    if !o.show {
        let locks = crate::plan::locks::Locks::load(&o.environment)?;
        o.threads = o.threads.or(locks.threads);
        o.prefill_chunk = o.prefill_chunk.or(locks.prefill_chunk);
        o.ple_queue_depth = o.ple_queue_depth.or(locks.ple_queue_depth);
        if o.gpu_experts.is_none() && locks.gpu_experts.is_some() {
            o.gpu_experts = locks.gpu_experts;
            o.suite |= !o.serve;
        }
    }
    ensure!(
        o.gpu_experts.is_none() || o.serve || o.suite,
        "pin GPU experts only with --serve or --suite"
    );
    if o.serve {
        // Only the pack knows whether it has a draft block to enable.
        let (model, ple) = (o.model.clone(), o.ple.clone());
        let direct = if o.kv_v.is_some() && o.draft().is_none() {
            let pack = crate::Model::open_with_ple(&model, ple.as_deref(), false)?;
            if pack.spec.is_qwen4() {
                o.adapt(|| Ok(pack.inventory.features.mtp))?;
            }
            !pack.spec.is_qwen4()
        } else {
            false
        };
        let mut c = o.serve_for(direct)?;
        c.envs(env::var_os("SPUD_API_KEY").map(|v| ("SPUD_API_KEY", v)));
        ensure!(c.status()?.success(), "server failed");
        return Ok(());
    }
    let data = if o.show {
        let report = output(o.base("plan")?.arg("--json"))?;
        let key = profile_key(&report)?;
        ensure!(
            matches!(
                report["profile_status"].as_str(),
                Some("applied" | "replanned" | "overridden")
            ),
            "no valid matching profile"
        );
        let path = directory(FOLDER)?.join(format!("{key}.json"));
        let mut data = read(&path)?;
        ensure!(
            profile_key(&data)? == key
                && data["environment"] == o.environment
                && data["kind"] == KIND,
            "profile changed"
        );
        data["profile_path"] = json!(path);
        data["profile_status"] = report["profile_status"].clone();
        let placement = &report["placement"];
        if !placement["gpu_experts"].is_null() {
            data["effective_gpu_experts"] = placement["gpu_experts"].clone();
        } else {
            data["effective_gpu_bytes"] = placement["gpu_required"].clone();
            data["effective_prefill_chunk"] = report["prefill_chunk"].clone();
        }
        data
    } else {
        let _lock = lock(&directory(FOLDER)?, "tuning.lock")?;
        optimize(&o, None)?
    };
    println!("{data}");
    Ok(())
}

impl Options {
    pub(super) fn browser(model: PathBuf, ctx: u64, mtp_ngram: bool) -> Self {
        let mut environment = "browser-v1".to_owned();
        if ctx != 262144 {
            environment += &format!("-{ctx}");
        }
        if mtp_ngram {
            environment += "-ngram";
        }
        Self {
            model,
            environment,
            ctx: Some(ctx),
            mtp_ngram,
            browser: true,
            runs: 3,
            min_gpu_margin_mib: crate::plan::MIN_GPU_MARGIN_MIB,
            ..Default::default()
        }
    }
}
#[cfg(test)]
mod tests;
