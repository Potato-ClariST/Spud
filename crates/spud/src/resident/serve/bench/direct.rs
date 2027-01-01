//! Direct HIP models use the same completion, memory guard, allocation
//! scan and scoring rule as the Qwen4 search. Their placement depends on
//! tile size, so each trial reloads one worker and reuses verified handles.
use super::super::{dense_hip, nemochonk_hip};
use super::*;
use crate::native::optimize::sweep::{TIE, prune_score, request_seconds};
use crate::plan::profile::DirectSettings;
use crate::resident::bandwidth::scan;
use clap::FromArgMatches;

#[cfg(all(test, feature = "matrix-trial"))]
mod isolated;
enum Direct {
    Nano(Box<nemochonk_hip::Worker>),
    Dense(Box<dense_hip::Worker>),
}
impl Direct {
    fn load(options: Server, pack: Model) -> Result<Self> {
        if pack.spec.is_nemochonk() {
            Ok(Self::Nano(Box::new(nemochonk_hip::Worker::load(
                options,
                pack,
                #[cfg(feature = "matrix-trial")]
                Default::default(),
            )?)))
        } else {
            Ok(Self::Dense(Box::new(dense_hip::Worker::load(
                options, pack,
            )?)))
        }
    }
    fn sample(&mut self, body: &Value) -> Result<(Value, Value)> {
        Reply::tune_direct(serde_json::from_value(body.clone())?, |job| match self {
            Self::Nano(w) => {
                w.prefix.clear();
                w.handle(job)
            }
            Self::Dense(w) => {
                w.prefix.clear();
                w.handle(job)
            }
        })
    }
    fn scan(&mut self, reference: f64) -> Result<scan::Scan> {
        match self {
            Self::Nano(w) => w.device.tune_scan(reference),
            Self::Dense(w) => w.device.tune_scan(reference),
        }
    }
    fn release(self) -> Result<Model> {
        match self {
            Self::Nano(mut w) => {
                w.drain()?;
                Ok(w.model)
            }
            Self::Dense(mut w) => {
                w.drain()?;
                Ok(w.model)
            }
        }
    }
}

fn panel(base: DirectSettings, auto_tile: bool, max: u64) -> Vec<DirectSettings> {
    if !auto_tile {
        return vec![base];
    }
    let mut out = Vec::new();
    for t in [max, max / 2, max / 4] {
        let tile = t.min(base.ctx);
        if tile >= 128 && !out.iter().any(|s: &DirectSettings| s.prefill_chunk == tile) {
            out.push(DirectSettings {
                prefill_chunk: tile,
                ..base
            });
        }
    }
    out
}

fn choose(rows: &[Value]) -> Option<usize> {
    let valid = || {
        rows.iter()
            .enumerate()
            .filter(|(_, r)| r["ok"] == true)
            .filter_map(|(i, r)| Some((i, r["score_s"].as_f64()?, r["gpu_allocated"].as_u64()?)))
    };
    let best = valid().map(|(_, s, _)| s).min_by(f64::total_cmp)?;
    valid()
        .filter(|(_, s, _)| *s <= best * TIE)
        .min_by_key(|(_, _, bytes)| *bytes)
        .map(|(i, _, _)| i)
}

const MIB: u64 = 1 << 20;

/// Leave room for the change in the Windows budget during a load, just
/// as at startup. Never increase a user cap or replace an explicit pin.
fn initial_cap(budget: u64, used: u64, free: u64) -> u64 {
    let pressure = plan::GpuPressure::default();
    let release = pressure.initial_release(budget, used, budget);
    budget
        .saturating_sub(release)
        .min(free.saturating_sub(pressure.floor()))
        / MIB
}

fn smaller(s: DirectSettings, row: &Value) -> Option<DirectSettings> {
    let shortage = row["shortfall"].as_u64()?;
    let allocated = row["gpu_allocated"].as_u64()?;
    let cap = allocated.saturating_sub(shortage.saturating_add(128 * MIB)) / MIB;
    (cap > 0 && s.gpu_mib.is_none_or(|m| cap < m)).then_some(DirectSettings {
        gpu_mib: Some(cap),
        ..s
    })
}

struct Measure {
    body: Value,
    warm: Value,
    margin: u64,
    runs: u32,
    reference: f64,
    checkpoint: bool,
}
impl Measure {
    fn trial(
        &self,
        w: &mut Direct,
        s: DirectSettings,
        mode: &str,
        row: &mut Value,
        best: Option<f64>,
    ) -> Result<()> {
        let (_, warm) = w.sample(&self.warm).context("warming up direct worker")?;
        row["gpu_allocated"] = warm["gpu_allocated"].clone();
        let live = hip::readings()?;
        let need = search::shortfall(live.dxgi_budget, live.dxgi_used, self.margin);
        if need > 0 {
            row["shortfall"] = need.into();
            bail!(
                "insufficient DXGI margin before scan, short by {} MiB",
                need.div_ceil(MIB)
            );
        }
        let scan = w.scan(self.reference)?;
        row["scan"] = json!(scan);
        eprintln!(
            "  VRAM scan {:.1} GB/s minimum, {:.1} median, {:.1} reference, {} slow bytes",
            scan.min_gb_s, scan.median_gb_s, scan.reference_gb_s, scan.slow_bytes
        );
        if scan.slow_bytes > 0 {
            row["shortfall"] = scan.slow_bytes.into();
            bail!("displaced GPU allocation");
        }
        let mut samples = vec![];
        let mut answer = None;
        let mut margin = u64::MAX;
        for round in 1..=self.runs {
            tune_progress(
                json!({"stage":"direct", "step":row["id"].as_u64().map(|i| i+1),
                "round":round, "runs":self.runs, "settings":s, "speculation":mode}),
            );
            let (data, m) = w.sample(&self.body)?;
            workload::finite(&m)?;
            if self.checkpoint && mode == "ngram" {
                println!("@sample");
                std::io::Write::flush(&mut std::io::stdout())?;
            }
            eprintln!(
                "  {} prompt rows, {} generated, prefill {:.1}, decode {:.2} tok/s",
                m["prompt"],
                m["generated"],
                m["prefill_tps"].as_f64().unwrap(),
                m["decode_tps"].as_f64().unwrap()
            );
            let text = workload::written(&data);
            ensure!(workload::coherent(&text), "incoherent output");
            let digest = m["tokens_sha256"]
                .as_str()
                .context("missing output token hash")?
                .to_owned();
            ensure!(
                answer.get_or_insert_with(|| digest.clone()) == &digest,
                "unstable replay"
            );
            ensure!(
                m["cached"] == 0
                    && m["generated"] == workload::DECODE
                    && m["ctx"] == s.ctx
                    && m["tile"] == s.prefill_chunk
                    && m["speculation"] == mode
                    && m["gpu_sampling"] == true,
                "trial settings not applied or incomplete response: {m}"
            );
            let live = hip::readings()?;
            let peak = m["peaks"]["dxgi_local"].as_u64().context("missing peak")?;
            margin = margin.min(live.dxgi_budget.saturating_sub(peak.max(live.dxgi_used)));
            if margin < self.margin {
                row["shortfall"] =
                    search::shortfall(live.dxgi_budget, peak.max(live.dxgi_used), self.margin)
                        .into();
                bail!("insufficient DXGI margin ({} MiB)", margin >> 20);
            }
            row["gpu_allocated"] = m["gpu_allocated"].clone();
            samples.push(
                json!({"prompt":m["prompt"],"generated":m["generated"],"cached":m["cached"],
                "prefill_tps":m["prefill_tps"],"decode_tps":m["decode_tps"],"ttft_s":m["ttft_s"],
                "p95_ms":m["p95_ms"],"total_s":m["total_s"],"tokens_sha256":digest}),
            );
            if samples.len() == 1
                && let Some(best) = best
            {
                let score = request_seconds(
                    m["prefill_tps"].as_f64().unwrap(),
                    m["decode_tps"].as_f64().unwrap(),
                );
                if prune_score(score, best) {
                    row["pruned"] = true.into();
                    break;
                }
            }
        }
        let median = |k: &str| {
            spud_control::median(samples.iter().map(|v| v[k].as_f64().unwrap()).collect())
        };
        let pp = median("prefill_tps");
        let dec = median("decode_tps");
        row["score_s"] = json!(request_seconds(pp, dec));
        row["p95_ms"] = json!(median("p95_ms"));
        row["prefill_tps"] = json!(pp);
        row["decode_tps"] = json!(dec);
        row["min_gpu_gb_s"] = json!(scan.min_gb_s);
        row["min_dxgi_margin_mib"] = json!(margin >> 20);
        row["samples"] = json!(samples);
        row["ok"] = json!(row["pruned"] != true);
        Ok(())
    }
}

pub(super) fn run(
    opts: &mut Options,
    args: &ArgMatches,
    mut pack: Model,
    margin: u64,
) -> Result<Value> {
    let server = &mut opts.server;
    let nano = pack.spec.is_nemochonk();
    ensure!(
        nano || pack.spec.family_id == spud_format::families::muse::ID,
        "unsupported tuning family"
    );
    if !server.trust_verified {
        pack.verify_contents()?;
    }
    server.limits.family_defaults(&pack.spec, args);
    server.profile.no_profile = true;
    server.resolve_direct(&pack, args)?;
    let l = &server.limits;
    let draft = server.direct_draft().is_some();
    ensure!(
        l.nc_mtp.is_none()
            && l.mmproj.is_none()
            && !l.ngram5
            && !server.depth.enabled()
            && (!draft || !l.ngram)
            && l.gpu_experts.is_none()
            && l.threads.is_none()
            && !l.locks.contains("ple_queue_depth")
            && !tune::pinned(args, "ple_queue_depth")
            && l.host_mib.is_none()
            && l.mapped_mib.is_none()
            && l.kv_k == "q8"
            && l.kernels.kv_v == plan::KvValue::Q8
            && server.samples_on_device(),
        "direct tuning needs Q8/Q8 text generation and automatic expert placement, without Qwen4 thread or PLE settings"
    );
    ensure!(l.ctx >= tune::MIN_CTX, "context too small for tuning");
    let max = plan::tile::max_rows(nano, l.kernels.q8_prompt) as u64;
    let mut base = DirectSettings::from_limits(l);
    let open_budget = base.gpu_mib.is_none();
    if open_budget {
        let r = hip::readings()?;
        let cap = initial_cap(r.dxgi_budget, r.dxgi_used, r.hip_free);
        ensure!(cap > 0, "no GPU budget for tuning");
        base.gpu_mib = Some(cap);
    }
    let mut trials = panel(base, l.auto_tile, max);
    ensure!(
        trials
            .iter()
            .all(|s| s.prefill_chunk <= max.min(l.ctx) && s.prefill_chunk >= 128),
        "unsupported tuning tile"
    );
    if !nano && !draft && l.auto_tile {
        let smallest = trials.last().context("missing dense tile")?.prefill_chunk;
        if let Some(rows) = plan::tile::dense_boundary(
            &pack,
            l,
            base.gpu_mib.context("missing GPU budget")?,
            smallest as usize,
        )? {
            trials.push(DirectSettings {
                prefill_chunk: rows as u64,
                ..base
            });
        }
        // Establish the decode cost with the most resident layers first.
        trials.reverse();
    }
    let mut body = workload::reference(&pack, &server.model_id, l.ctx)?;
    body["max_tokens"] = json!(workload::DECODE);
    // Both direct chat templates accept low. Some reject Qwen4's off.
    let mut warm = input(&server.model_id, "List the first ten even numbers.", 16);
    for req in [&mut body, &mut warm] {
        req["reasoning_effort"] = json!("low");
        req["seed"] = json!(42);
    }
    let measure = Measure {
        body,
        warm,
        margin,
        runs: opts.runs.unwrap_or(3),
        reference: scan::reference()?,
        checkpoint: opts.json && std::env::var_os("SPUD_TUNE_CHECKPOINT").is_some(),
    };
    let registration = pack.registration()?;
    let report = |rows: &[Value], best: usize| {
        json!({"schema":2,"direct":true,"profile_key":l.profile.key,"hardware":l.profile.hardware,
        "workload":TUNE_WORKLOAD,"speculation":rows[best]["speculation"],"winner":best,"results":rows,
        "dflash_digest":l.profile.dflash_digest,"reference_gb_s":measure.reference})
    };
    let mut pack = Some(pack);
    let mut rows = vec![];
    let mut compare_lookup = !draft && !l.ngram && !l.no_mtp;
    let mut i = 0;
    let mut retries = 0;
    while let Some(&s) = trials.get(i) {
        let mut options = Server::from_arg_matches(args)?;
        plan::locks::Locks::apply(&mut options.limits, args)?;
        options.limits.auto_tile = false;
        options.limits.gpu_mib = s.gpu_mib;
        options.limits.host_headroom_mib = s.host_headroom_mib;
        options.limits.prefill_chunk = s.prefill_chunk;
        options.limits.ngram = s.ngram;
        let mode = if draft {
            "dflash2"
        } else if s.ngram {
            "ngram"
        } else {
            "off"
        };
        let mut row = json!({"id":i,"ok":false,"settings":s,"speculation":mode});
        tune_progress(json!({"stage":"load", "step":i+1, "settings":s, "speculation":mode}));
        eprintln!(
            "Measuring direct placement {i}: {} rows, {mode}, {} MiB",
            s.prefill_chunk,
            s.gpu_mib.unwrap()
        );
        let model = match pack.take() {
            Some(m) => m,
            None => {
                let m = l.open_model(!server.trust_verified)?;
                ensure!(m.registration()? == registration, "model changed");
                m
            }
        };
        let result = match Direct::load(options, model) {
            Ok(mut w) => {
                let best = choose(&rows).and_then(|i| {
                    if rows[i]["speculation"] == mode {
                        rows[i]["score_s"].as_f64()
                    } else {
                        None
                    }
                });
                let result = measure.trial(&mut w, s, mode, &mut row, best);
                pack = Some(w.release()?);
                result
            }
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            eprintln!("Direct trial rejected: {e:#}");
            row["rejected"] = json!(format!("{e:#}"));
        }
        if open_budget
            && retries < 2
            && let Some(retry) = smaller(s, &row)
        {
            trials.insert(i + 1, retry);
            retries += 1;
        } else {
            retries = 0;
        }
        rows.push(row);
        i += 1;
        if i == trials.len()
            && compare_lookup
            && let Some(best) = choose(&rows)
        {
            // Only the optimizer parent consumes these records. A standalone
            // benchmark still emits exactly one final report.
            if measure.checkpoint {
                println!("@placement {}", report(&rows, best));
                std::io::Write::flush(&mut std::io::stdout())?;
            }
            trials.push(DirectSettings {
                ngram: true,
                ..trials[best]
            });
            compare_lookup = false;
        }
    }
    let best = choose(&rows).context("no healthy direct trial, see rejected candidates")?;
    Ok(report(&rows, best))
}

#[test]
fn displaced_or_failed_candidates_cannot_win() {
    let rows = [
        json!({"ok":false,"score_s":0.5,"gpu_allocated":1}),
        json!({"ok":true,"score_s":10.0,"gpu_allocated":3}),
        json!({"ok":true,"score_s":10.1,"gpu_allocated":2}),
    ];
    assert_eq!(choose(&rows), Some(2));
    assert_eq!(choose(&rows[..1]), None);
}

#[test]
fn direct_tiles_honor_pins_and_never_repeat_a_short_context() {
    let base = DirectSettings {
        ctx: 3072,
        prefill_chunk: 512,
        gpu_mib: Some(8192),
        host_headroom_mib: 2048,
        kv_v: plan::KvValue::Q8,
        ngram: true,
    };
    let tiles = |auto| {
        panel(base, auto, 8192)
            .into_iter()
            .map(|s| {
                assert!(s.ngram && s.gpu_mib == base.gpu_mib);
                s.prefill_chunk
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(tiles(false), [512]);
    assert_eq!(tiles(true), [3072, 2048]);
}

#[test]
fn automatic_memory_limits_respect_live_pressure() {
    let cap = initial_cap(16_000 * MIB, 100 * MIB, 16_000 * MIB);
    assert!(cap > 0 && cap < 15_900);
    assert_eq!(
        initial_cap(16_000 * MIB, 100 * MIB, 4096 * MIB),
        4096 - plan::MIN_GPU_MARGIN_MIB
    );
    let base = DirectSettings {
        ctx: 8192,
        prefill_chunk: 2048,
        gpu_mib: Some(cap),
        host_headroom_mib: 2048,
        kv_v: plan::KvValue::Q8,
        ngram: false,
    };
    let mut row = json!({"gpu_allocated":12000*MIB});
    assert!(smaller(base, &row).is_none());
    row["shortfall"] = json!(32 * MIB);
    assert_eq!(smaller(base, &row).unwrap().gpu_mib, Some(11840));
    row["shortfall"] = json!(12000 * MIB);
    assert!(smaller(base, &row).is_none());
}
