//! Stage B. Compare settings on the worker that the search left loaded.
use super::cases::*;
use super::workload::*;
use super::*;
use crate::resident::gpu::Span;

pub(super) struct Request {
    pub key: String,
    pub panel: Value,
    pub runs: u32,
    pub margin: u64,
}

/// Full-size views taken once after loading. Cases expose parts of them.
struct Bench {
    worker: Worker,
    scratch: Span,
    quant: Span,
    slabs: Vec<[Span; 3]>,
    prompt_pool: Option<Span>,
    body: Value,
    margin: u64,
}

impl Bench {
    fn new(worker: Worker, body: Value, margin: u64) -> Result<Self> {
        Ok(Self {
            scratch: worker.rt.scratch,
            quant: worker.rt.gpu.quant.context("missing packed workspace")?,
            slabs: worker
                .rt
                .weights
                .layers
                .iter()
                .map(|layer| layer.decode.unwrap().vram)
                .collect(),
            prompt_pool: worker.rt.prompt_pool,
            worker,
            body,
            margin,
        })
    }

    /// Switch every setting in place, from a drained and cold state.
    fn apply(&mut self, s: Settings) -> Result<()> {
        let rt = &mut self.worker.rt;
        let missing = "missing Qwen4 PLE pipeline";
        rt.ple.as_mut().context(missing)?.drain()?;
        rt.gpu.sync()?;
        rt.recall()?;
        rt.undo_promotions()?;
        rt.gpu.sync()?;
        for (i, layer) in rt.weights.layers.iter_mut().enumerate() {
            let first = (s.gpu_experts as usize).saturating_sub(i).div_ceil(40);
            // Also keeps a pageable suffix, which cannot be split again.
            if s.gpu_experts as usize != self.worker.gpu_experts {
                layer.tune_split(self.slabs[i], first)?;
            }
        }
        rt.tile = s.prefill_chunk.min(s.ctx) as usize;
        let (work, q) = tune::workspace(s.ctx, rt.tile, self.worker.draft.is_some());
        rt.scratch = self.scratch.part(0, work.min(self.scratch.size()));
        rt.gpu.quant = Some(self.quant.part(0, q));
        rt.prompt_pool = self.prompt_pool.filter(|_| s.prefill_loan);
        if rt.pool.current_num_threads() != s.threads as usize {
            rt.pool = rayon::ThreadPoolBuilder::new()
                .num_threads(s.threads as usize)
                .build()?;
        }
        let ple = rt.ple.as_mut().context(missing)?.reader();
        ple.depth = s.ple_queue_depth;
        ple.cold();
        self.worker.gpu_experts = s.gpu_experts as usize;
        guard(&hip::readings()?, self.worker.headroom)
    }

    fn measure(&mut self, s: Settings) -> Result<Value> {
        self.apply(s)?;
        self.worker.decode_cap = Some(DECODE);
        let result = turn(&mut self.worker, &self.body);
        self.worker.decode_cap = None;
        let (data, m) = result?;
        finite(&m)?;
        ensure!(coherent(&written(&data)), "incoherent output");
        ensure!(
            m["cached"] == 0
                && m["greedy"] == true
                && m["speculation"] == self.worker.mode
                && m["generated"].as_u64().is_some_and(|n| n >= 64)
                && m["threads"] == s.threads
                && m["ple_queue_depth"] == s.ple_queue_depth
                && m["gpu_experts"] == s.gpu_experts
                && m["prefill_tile"] == s.prefill_chunk.min(s.ctx)
                && m["ctx"] == s.ctx,
            "trial settings did not take effect"
        );
        let margin = m["min_dxgi_margin"].as_u64().unwrap_or(0);
        ensure!(
            margin >= self.margin,
            "DXGI margin fell to {} MiB, need {}",
            margin >> 20,
            self.margin >> 20
        );
        let mut sample = json!({"min_dxgi_margin_mib":margin >> 20});
        for key in [
            "prefill_tps",
            "decode_tps",
            "p95_ms",
            "ttft_s",
            "total_s",
            "prompt",
            "generated",
            "min_host_free",
            "ple_reads",
            "ple_wait_ms",
        ] {
            sample[key] = m[key].clone();
        }
        Ok(sample)
    }

    /// Measure revived cases as often as the ones that were never dropped.
    fn complete(&mut self, trials: &mut [Trial], runs: u32) {
        loop {
            let back = revive(trials);
            if back.is_empty() {
                return;
            }
            let done = back.iter().map(|&i| trials[i].samples.len()).min();
            for round in done.unwrap_or(0)..runs as usize {
                let due: Vec<_> = order(back.len(), round)
                    .into_iter()
                    .map(|k| back[k])
                    .filter(|&i| trials[i].samples.len() <= round)
                    .collect();
                self.round(trials, &due, "Revived", runs);
            }
        }
    }

    fn round(&mut self, trials: &mut [Trial], order: &[usize], label: &str, runs: u32) {
        let total = order.iter().filter(|&&i| trials[i].active()).count();
        let mut step = 0;
        for &i in order {
            let t = &mut trials[i];
            if !t.active() {
                continue;
            }
            step += 1;
            let stage = match label {
                "Combined" => "combined",
                "Revived" => "revived",
                _ => "measure",
            };
            tune_progress(
                json!({"stage":stage, "round":t.samples.len()+1, "runs":runs,
                "step":step, "total":total, "settings":t.settings}),
            );
            match self.measure(t.settings) {
                Ok(sample) => {
                    let s = t.settings;
                    eprintln!(
                        "{label} {} experts, {} rows, loan {}, {} threads, depth {}: prefill {:.0}, decode {:.1} tokens/s",
                        s.gpu_experts,
                        s.prefill_chunk,
                        if s.prefill_loan { "on" } else { "off" },
                        s.threads,
                        s.ple_queue_depth,
                        sample["prefill_tps"].as_f64().unwrap(),
                        sample["decode_tps"].as_f64().unwrap()
                    );
                    t.samples.push(sample);
                }
                Err(e) => {
                    eprintln!("{label} rejected case {i}. {e:#}");
                    t.rejected = Some(format!("{e:#}"));
                }
            }
        }
    }
}

/// The settings that decide which allocations a load makes.
fn layout(s: Settings) -> (u32, u64, bool) {
    (s.gpu_experts, s.prefill_chunk, s.prefill_loan)
}

/// What the comparison worker holds, to tell which cases it already proves.
pub(super) struct Loaded {
    pub experts: u32,
    pub tile: u64,
    pub loan: bool,
    /// The expert suffix also sits in RAM, which serve never does.
    pub mirrored: bool,
    /// False for a pinned count that spills in this layout.
    pub healthy: bool,
    pub reference: f64,
}

impl Loaded {
    /// Whether the checks of this worker also hold for `serve` with `s`.
    pub fn proves(&self, s: Settings) -> bool {
        self.healthy && !self.mirrored && layout(s) == (self.experts, self.tile, self.loan)
    }
}

/// A failed load consumed the model. Open the same files again.
pub(super) fn reopen(server: &Server, registration: [u8; 32]) -> Result<Model> {
    let pack = server.limits.open_model(false)?;
    ensure!(
        pack.registration()? == registration,
        "the model changed during tuning"
    );
    Ok(pack)
}

/// Pick the winner and leave it loaded. The comparison only exposed parts of
/// one worker, so a case with another memory layout must also pass a fresh
/// load. A failure moves on to the next best case.
fn settle(
    bench: Bench,
    server: &mut Server,
    trials: &mut [Trial],
    combined: Settings,
    loaded: Loaded,
    probes: &mut Vec<search::Health>,
) -> Result<Option<(Worker, usize)>> {
    let margin = bench.margin;
    let registration = bench.worker.pack.registration()?;
    let mut bench = Some(bench);
    let mut failed: Option<Worker> = None;
    while let Some(i) = winner(trials, combined) {
        let s = trials[i].settings;
        tune_progress(json!({"stage":"validate", "settings":s}));
        if let Some(mut b) = bench.take_if(|_| loaded.proves(s)) {
            b.apply(s)?;
            return Ok(Some((b.worker, i)));
        }
        let pack = match (bench.take(), failed.take()) {
            (Some(b), _) => b.worker.pack,
            (None, Some(worker)) => worker.pack,
            (None, None) => reopen(server, registration)?,
        };
        let label = format!("{} GPU experts, {} rows", s.gpu_experts, s.prefill_chunk);
        let reason = match search::prove(server, pack, s, loaded.reference, margin) {
            Ok((worker, health)) => {
                let rejected = health.rejected.clone();
                probes.push(health);
                let Some(reason) = rejected else {
                    eprintln!("{label} also fit after a fresh load");
                    return Ok(Some((worker, i)));
                };
                failed = Some(worker);
                reason
            }
            Err(e) => format!("{e:#}"),
        };
        eprintln!("{label} do not fit after a fresh load. {reason}");
        // The same layout would fail again with other threads or queue depths.
        for t in trials
            .iter_mut()
            .filter(|t| layout(t.settings) == layout(s))
        {
            t.rejected.get_or_insert_with(|| reason.clone());
        }
    }
    Ok(None)
}

/// Alternate direction between rounds, so slow drift in clocks or background
/// load cancels out instead of favouring early cases.
fn order(cases: usize, round: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..cases).collect();
    if round % 2 == 1 {
        order.reverse();
    }
    order
}

#[test]
fn alternating_rounds_balance_positions() {
    assert_eq!(order(3, 0), [0, 1, 2]);
    assert_eq!(order(3, 1), [2, 1, 0]);
    assert_eq!(order(3, 2), order(3, 0));
}

fn alternatives(panel: &Value) -> bool {
    let several = |v: &Value| v.as_array().is_some_and(|a| a.len() > 1);
    panel.as_object().is_some_and(|p| p.values().any(several))
}

fn unchanged(key: &str) -> Value {
    json!({"schema":2,"suite":"tune","unchanged":true,"profile_key":key})
}

pub(super) fn run(mut server: Server, pack: Model, mut r: Request) -> Result<Value> {
    ensure!(r.panel.is_object(), "missing candidates");
    server.configure()?;
    if !alternatives(&r.panel) {
        return Ok(unchanged(&r.key));
    }
    let started = Instant::now();
    let l = &mut server.limits;
    // One allocation serves every tile and thread count under test.
    let largest = |key: &str| {
        r.panel[key]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).max())
    };
    let mut base = Settings::base(l, &r.panel);
    if let Some(Some(rows)) = largest("prefill_chunk") {
        l.prefill_chunk = rows;
    }
    if let Some(Some(threads)) = largest("threads") {
        l.threads = Some(threads);
    }
    let ple = (!pack.inventory.ple_sha256.is_empty()).then(|| pack.inventory.ple_sha256.clone());
    let mut found = search::search(&mut server, pack, r.margin)?;
    // A probe that stopped early still lends scratch to decode.
    found.worker.rt.recall()?;
    let search_s = started.elapsed().as_secs_f64();
    base.gpu_experts = u32::try_from(found.health.gpu_experts)?;
    // What this worker runs with. A flag or a pageable suffix can override the
    // rule that the settings started from.
    base.serving = server.serving();
    if !found.worker.rt.lends_prompts() {
        base.prefill_loan = false;
        server.limits.kernels.prefill_loan = false;
        r.panel.as_object_mut().unwrap().remove("prefill_loan");
    }
    if server.limits.profile.expert_range.is_some() {
        r.panel["gpu_experts"] = json!(tune::expert_panel(base.gpu_experts.into(), found.mirror));
    }
    if !alternatives(&r.panel) {
        return Ok(unchanged(&r.key));
    }
    let body = reference(&found.worker.pack, &found.worker.model, base.ctx)?;
    let mut bench = Bench::new(found.worker, body, r.margin)?;
    let mut trials: Vec<_> = cases(base, &r.panel).into_iter().map(Trial::new).collect();
    // Fill kernel, page and branch caches once. Every case starts cold in PLE.
    tune_progress(json!({"stage":"warmup", "settings":base}));
    bench.measure(base).context("tuning warm-up")?;
    let count = trials.len();
    for round in 0..r.runs as usize {
        let label = format!("Round {}/{}", round + 1, r.runs);
        bench.round(&mut trials, &order(count, round), &label, r.runs);
        if round == 0 {
            prune(&mut trials);
        }
    }
    bench.complete(&mut trials, r.runs);
    let combined = combine(&trials).context("the baseline failed, see the messages above")?;
    if !trials.iter().any(|t| t.settings == combined) {
        // Pair the combination with the best single case again. Their earlier
        // rounds ran at a different time.
        let rival = winner(&trials, combined).context("no hardware candidate passed")?;
        let early = std::mem::take(&mut trials[rival].samples);
        trials.push(Trial::new(combined));
        let last = trials.len() - 1;
        for round in 0..r.runs as usize {
            let mut pair = [last, rival];
            if round % 2 == 1 {
                pair.reverse();
            }
            bench.round(&mut trials, &pair, "Combined", r.runs);
        }
        let late = std::mem::replace(&mut trials[rival].samples, early);
        correct_drift(&mut trials, rival, late);
        bench.complete(&mut trials, r.runs);
    }
    let mode = bench.worker.mode;
    // The banks of a loan are one allocation, whether or not a case uses it.
    let pool = bench.prompt_pool.is_some();
    let loaded = Loaded {
        experts: base.gpu_experts,
        tile: server.limits.prefill_chunk,
        loan: pool,
        mirrored: found.mirror < base.gpu_experts.into(),
        healthy: found.health.rejected.is_none(),
        reference: found.reference,
    };
    let mut settled = settle(
        bench,
        &mut server,
        &mut trials,
        combined,
        loaded,
        &mut found.probes,
    )?;
    let best = settled.as_ref().map(|s| s.1);
    if let Some((worker, i)) = &mut settled {
        // Loading may also give up the mapped embedding when pinned RAM runs
        // out, or the cache switches on a pageable suffix. Save what the
        // proven worker really uses.
        let s = &mut trials[*i].settings;
        s.prefill_loan &= worker.rt.lends_prompts();
        s.prefetch_experts = server.limits.kernels.prefetch_experts;
        s.map_embedding = server.limits.map_embedding;
        s.serving = server.serving();
    }
    let sanity = settled
        .map(|(mut worker, _)| -> Result<Value> {
            let model = worker.model.clone();
            let (data, m) = turn(&mut worker, &lookup(&model))?;
            let tool = called_lookup(&data);
            if !tool {
                eprintln!("The winner did not produce the expected tool call. Run the acceptance suite to check this quant.");
            }
            Ok(json!({"tool_call":tool,"generated":m["generated"]}))
        })
        .transpose()?;
    let results: Vec<_> = trials
        .iter()
        .enumerate()
        .map(|(id, t)| {
            let mut row = json!({"id":id,"ok":t.rejected.is_none(),"settings":t.settings,"samples":t.samples});
            if let Some(reason) = &t.rejected {
                row["reason"] = json!(reason);
            }
            if t.pruned {
                row["pruned"] = true.into();
            }
            if !t.rematch.is_empty() {
                row["rematch"] = json!(t.rematch);
            }
            if t.drift != 1. {
                row["drift"] = json!(t.drift);
            }
            if let Some(score) = t.score() {
                row["score_s"] = json!(score);
                for key in ["prefill_tps", "decode_tps", "p95_ms", "ttft_s"] {
                    row[key] = json!(t.median(key));
                }
                row["min_dxgi_margin_mib"] = json!(t.lowest("min_dxgi_margin_mib"));
                // The last probe belongs to the winner, the others share the comparison worker.
                let health = found.probes.last().filter(|_| Some(id) == best).unwrap_or(&found.health);
                row["min_gpu_gb_s"] = json!(health.min_gpu_gb_s);
            }
            row
        })
        .collect();
    Ok(
        json!({"schema":2,"suite":"tune","workload":TUNE_WORKLOAD,"profile_key":r.key,
        "speculation":mode,"ple_digest":ple,
        "dflash_digest":server.limits.profile.dflash_digest,"runs":r.runs,
        "reference":{"prompt":crate::native::optimize::sweep::REF_PROMPT,"reply":crate::native::optimize::sweep::REF_REPLY},
        "search":found.probes,"search_s":search_s,"total_s":started.elapsed().as_secs_f64(),
        "sanity":sanity,"results":results,"winner":best}),
    )
}
