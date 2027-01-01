use super::*;
pub(super) struct Options<'a> {
    pub request: &'a Completion,
    pub n: usize,
    pub limit: usize,
    pub cached: usize,
    pub greedy: bool,
    pub gpu_sampling: bool,
    pub speculative: bool,
    pub top20: bool,
    pub auxiliary: bool,
    pub start: Instant,
    pub prefill_start: Instant,
    pub last_progress: Instant,
}
pub(super) struct Outcome {
    pub ttft: f64,
    pub prefill_s: f64,
    pub gaps: Vec<f64>,
    pub stopped: bool,
    pub refreshed: usize,
    pub refresh_s: f64,
    pub first_misses: usize,
    pub decode_move: Option<serde_json::Value>,
    pub idle_move: Option<serde_json::Value>,
    #[cfg(feature = "t3-trace")]
    pub probe: Option<serde_json::Value>,
}
const FIRST_MOVE: usize = 256;
const MIN_REMAINING: usize = 256;

// MTP-2 can advance by up to three tokens. If a burst can skip the
// ordinary exchange deadline, allow one history window of observations
// instead. Longer replies keep the more representative sample.
fn promotion_window(prompt: usize, ctx: usize, limit: usize) -> usize {
    let history = residency::DECODE_HISTORY as usize;
    if prompt > ctx / 2
        && (history + MIN_REMAINING..FIRST_MOVE + MIN_REMAINING + 2).contains(&limit)
    {
        history
    } else {
        0
    }
}

impl Worker {
    pub(super) fn decode_turn(
        &mut self,
        options: Options<'_>,
        cursor: &mut Cursor,
        ids: &mut Vec<u32>,
        reply: &mut Reply,
        parser: &mut output::Parser,
        check: &mut impl FnMut(hip::Readings) -> Result<hip::Readings>,
    ) -> Result<Outcome> {
        let Options {
            request,
            n,
            limit,
            cached,
            speculative,
            auxiliary,
            start,
            prefill_start,
            mut last_progress,
            ..
        } = options;
        let tools = request.chat.tools.as_deref().unwrap_or_default();
        let mut decode_move = None;
        let mut idle_move = None;
        let mut mapped_at_move = 0;
        let may_move = self.decode_promote
            && speculative
            && self.draft.is_some()
            && !auxiliary
            && cached == 0
            && n >= 1024
            && self.rt.heat.is_some();
        let window = if self.rt.rolling_experts && self.rt.window_cache {
            promotion_window(n, self.rt.cache.ctx, limit)
        } else {
            0
        };
        #[cfg(feature = "matrix-trial")]
        let window = match self.rt.gpu.policy.matrix.verify.promotion {
            0 => window,
            explicit => explicit,
        };
        let early = self.mode == "mtp-2";
        #[cfg(feature = "matrix-trial")]
        let early = early
            || (self.mode == "mtp-2+adaptive"
                && self.rt.gpu.policy.matrix.stage_cache
                && self.rt.gpu.policy.matrix.verify.promotion != 0);
        let permanent = if may_move && early && window != 0 {
            self.rt
                .weights
                .layers
                .iter()
                .filter_map(|l| l.decode)
                .flat_map(|v| v.vram)
                .map(|s| s.size())
                .sum::<usize>()
        } else {
            0
        };
        // Single-target generation can serve from the mapped originals
        // while the copy stream populates new replicas. No cache writes,
        // speculation or dynamic resizing may race the temporary views.
        #[cfg(feature = "matrix-trial")]
        let can_stage = self.rt.rolling_experts
            && !self.dynamic_experts
            && !auxiliary
            && !speculative
            && cached == 0
            && !self.rt.window_cache;
        #[cfg(feature = "matrix-trial")]
        let mut worker = None;
        let mut refreshed = 0;
        let mut refresh_s = 0.;
        self.rt.mapped_histogram.fill(0);
        self.rt.mapped_bytes = 0;
        self.rt.cache_stats = residency::WindowStats::default();
        let mut ttft = 0.;
        let mut prefill_s = 0.;
        let mut gaps = Vec::new();
        let mut last_token = start;
        // The benchmark needs one delivery event per confirmed, non-terminal
        // token, including individual tokens in an accepted speculative burst.
        let token_events = benchmark_token_events();
        #[cfg(feature = "t3-trace")]
        let mut probe = None;
        let mut first_misses = 0;
        let mut stopped = false;
        // llama.cpp 65c9b158 server-context.cpp processes accepted tokens
        // individually. Keep stream parsing, limits and usage at that boundary.
        let stop = self.decode_cap.map_or(limit, |cap| cap.min(limit));
        'decode: while ids.len() - n < stop {
            let i = ids.len() - n;
            ensure!(!reply.closed(), "client disconnected");
            // Observe a completed round, never part of an accepted burst.
            // The offline evaluator pays for the whole prefix at its original depth.
            #[cfg(feature = "t3-trace")]
            if probe.is_none() && i > 128 {
                probe = Some(serde_json::json!({
                    "intervals": i - 1,
                    "mapped": misses(&self.rt.mapped_histogram),
                    "mtp": self.draft.as_ref().filter(|_| speculative).map(|d| &d.stats),
                }));
            }
            // Change placement only between completed verification windows.
            // A cached retry keeps this placement, as does the next cold turn.
            let first_move = decode_move.is_none();
            let due = if first_move {
                i >= FIRST_MOVE
                    || crate::plan::slots::promotion_due(window, i, self.rt.mapped_bytes, permanent)
            } else {
                i >= 1024
            };
            // One bounded follow-up, after the prompt contribution has
            // decayed over several history windows. Never move on a retry.
            if may_move
                && idle_move.is_none()
                && due
                && limit - i >= MIN_REMAINING
                && self.rt.loan.is_some()
                && self.rt.mapped_bytes > mapped_at_move
            {
                let start = Instant::now();
                let scores = self.rt.heat.as_ref().unwrap().scores();
                let previous = self.rt.loan.as_mut().unwrap().release_slots(false);
                self.rt.recall()?;
                self.moving = true;
                let mut swaps = 0;
                for (layer, row) in self.rt.weights.layers.iter_mut().zip(&scores) {
                    #[cfg(feature = "matrix-trial")]
                    if first_move && self.mode == "mtp-2" && self.rt.gpu.policy.matrix.verify.debit
                    {
                        swaps += layer
                            .place_for_decode(
                                &self.rt.gpu,
                                row,
                                self.rt.pinned.batch.bytes(),
                                Some((limit - i).min(256)),
                            )?
                            .0;
                        continue;
                    }
                    swaps += if first_move {
                        layer.retarget(&self.rt.gpu, row, self.rt.pinned.batch.bytes())?
                    } else {
                        layer.replace_idle(&self.rt.gpu, row, self.rt.pinned.batch.bytes())?
                    };
                }
                let fills = self
                    .rt
                    .lend_cached(&scores, n + limit, &previous, limit - i)?;
                self.moving = false;
                mapped_at_move = self.rt.mapped_bytes;
                let info = serde_json::json!({
                    "after_tokens": i, "seconds":start.elapsed().as_secs_f64(),
                    "swaps":swaps, "fills":fills, "mapped_bytes_before":mapped_at_move
                });
                if first_move {
                    decode_move = Some(info);
                } else {
                    idle_move = Some(info);
                }
            }
            // Long prompts can rank experts very differently from generation.
            // Charge the initial refresh to decode, without postponing any
            // mandatory horizon refresh or touching a speculative window.
            let refresh = i.is_multiple_of(64) && limit - i >= 16;
            #[cfg(feature = "matrix-trial")]
            let refresh = refresh
                || (i == self.rt.gpu.policy.matrix.probe
                    && self.rt.rolling_experts
                    && !auxiliary
                    && cached == 0
                    && n >= residency::LONG_PROMPT
                    && limit - i >= 32
                    && !self.dynamic_experts);
            #[cfg(feature = "matrix-trial")]
            let refresh = refresh
                && !(self.rt.gpu.policy.matrix.sticky
                    && self.rt.gpu.policy.matrix.read_ways != 0
                    && self.rt.window_cache
                    && !auxiliary
                    && !speculative
                    && cached == 0
                    && !self.dynamic_experts
                    && self.rt.loan.as_ref().is_some_and(|loan| {
                        // No tag survives a change of view or a new request.
                        // Only skip optional updates if this reservation already
                        // protects every remaining KV byte of this request.
                        loan.protected_end == loan.end
                            && loan.views.iter().any(|view| view.window_cache.is_some())
                    }));
            if !speculative && self.rt.loan.is_some() && i != 0 && refresh {
                let start = Instant::now();
                #[cfg(feature = "matrix-trial")]
                let stream = if can_stage && self.rt.gpu.policy.matrix.overlap {
                    if worker.is_none() {
                        worker = Some(crate::resident::gpu::Refresh::new()?);
                    }
                    worker.as_ref()
                } else {
                    None
                };
                #[cfg(not(feature = "matrix-trial"))]
                let stream = None;
                #[cfg(feature = "matrix-trial")]
                let budget = if can_stage {
                    self.rt.gpu.policy.matrix.batch_mib << 20
                } else {
                    0
                };
                #[cfg(feature = "matrix-trial")]
                let updated = if budget != 0 {
                    self.rt.refresh_paced(limit - i, budget)?
                } else {
                    self.rt.refresh_on(stream, limit - i)?
                };
                #[cfg(not(feature = "matrix-trial"))]
                let updated = self.rt.refresh_on(stream, limit - i)?;
                #[cfg(feature = "matrix-trial")]
                if budget == 0 {
                    refreshed += updated.uploads();
                }
                #[cfg(not(feature = "matrix-trial"))]
                {
                    refreshed += updated.uploads();
                }
                let seconds = start.elapsed().as_secs_f64();
                refresh_s += seconds;
                #[cfg(feature = "matrix-trial")]
                if self.rt.gpu.policy.matrix.probe != 0 {
                    eprintln!(
                        "Matrix refresh {}",
                        serde_json::json!({
                            "after":i,"seconds":seconds,"uploads":updated.uploads(),
                            "mapped_bytes":self.rt.mapped_bytes,"copies":updated
                        })
                    );
                }
            }
            #[cfg(feature = "matrix-trial")]
            if let (Some(copy), Some(loan)) = (&worker, &mut self.rt.loan) {
                loan.publish(copy)?;
            }
            #[cfg(feature = "matrix-trial")]
            if can_stage
                && self.rt.gpu.policy.matrix.batch_mib != 0
                && let Some(loan) = &mut self.rt.loan
            {
                let start = Instant::now();
                let issued = loan.advance_paced(&self.rt.gpu)?;
                if issued != 0 {
                    refreshed += issued;
                    refresh_s += start.elapsed().as_secs_f64();
                }
            }
            let before = cursor.pos;
            let block = self.next_block(&options, cursor, ids, reply)?;
            ensure!(
                !block.is_empty() && block.len() <= limit - i && cursor.pos == before + block.len()
            );
            if i == 0 {
                last_token = Instant::now();
                prefill_s = last_token.duration_since(prefill_start).as_secs_f64();
                ttft = last_token.duration_since(start).as_secs_f64();
                first_misses = misses(&self.rt.mapped_histogram);
                // MTP refresh thresholds count verified rows only. Keep
                // the final prompt prediction out of both numerator and denominator.
                self.rt.mapped_histogram.fill(0);
                self.rt.mapped_bytes = 0;
                self.note(format_args!("First token after {ttft:.3}s"));
            }
            for id in block {
                ensure!(!reply.closed(), "client disconnected");
                if ids.len() > n {
                    let now = Instant::now();
                    gaps.push(now.duration_since(last_token).as_secs_f64() * 1e3);
                    last_token = now;
                }
                ids.push(id);
                if chat::terminal(id) {
                    stopped = true;
                    break 'decode;
                }
                ensure!(
                    chat::is_text_token(id),
                    "unsupported generated control {id}"
                );
                if speculative && let Some(draft) = &mut self.draft {
                    draft.observe(id);
                }
                #[cfg(feature = "dflash-eval")]
                if speculative && let Some(flash) = &mut self.flash {
                    flash.observe(id);
                }
                let bytes = tokenizer::piece(&self.pack.inventory.tokenizer, id)?;
                reply.emit(parser.push(id, &bytes, tools))?;
                if token_events {
                    reply.progress(
                        n - cached,
                        prefill_s,
                        ids.len() - n,
                        start.elapsed().as_secs_f64() - ttft,
                    );
                }
                if parser.stopped {
                    stopped = true;
                    break 'decode;
                }
            }
            if !token_events && (i == 0 || last_progress.elapsed().as_millis() >= 200) {
                last_progress = Instant::now();
                reply.progress(
                    n - cached,
                    prefill_s,
                    ids.len() - n,
                    start.elapsed().as_secs_f64() - ttft,
                );
            }
            let interval = if self.rt.gpu.dynamic_pool().is_some() {
                32
            } else {
                128
            };
            if before / interval != cursor.pos / interval {
                check(self.rt.dynamic_check(limit - (ids.len() - n))?)?;
            }
        }
        reply.emit(parser.finish())?;

        Ok(Outcome {
            ttft,
            prefill_s,
            gaps,
            stopped,
            refreshed,
            refresh_s,
            first_misses,
            decode_move,
            idle_move,
            #[cfg(feature = "t3-trace")]
            probe,
        })
    }
}
