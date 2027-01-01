//! Generate a single reply, including prefix reuse, drafting and streaming.
use super::*;
use crate::resident::{Prediction, ShortPlacement, reuse};
use anyhow::Context;

mod decode;
mod metrics;
mod prefill;
mod request;
mod speculative;
use prefill::misses;
pub(super) use prefill::short_promotion;
pub(super) fn recovery_error(primary: anyhow::Error, cleanup: anyhow::Error) -> anyhow::Error {
    primary.context(format!("request recovery also failed ({cleanup:#})"))
}

impl Worker {
    #[allow(clippy::too_many_arguments)]
    fn generate_inner(
        &mut self,
        request: &Completion,
        reply: &mut Reply,
        Prompt { mut ids, thinking }: Prompt,
        limit: usize,
        stops: Vec<String>,
        (start, queue_s): (Instant, f64),
        saved: &mut Option<auxiliary::SavedConversation>,
    ) -> Result<serde_json::Value> {
        self.rt.gpu.diagnostics.mmq_rows.set([0; 3]);
        if let Some(probe) = &mut self.rt.gpu.diagnostics.verify_costs {
            probe.get_mut().reset();
        }
        // A failed request can leave a partial sample. Reset before any work.
        if let Some(costs) = &mut self.rt.gpu.diagnostics.submissions {
            *costs.get_mut() = Default::default();
        }
        self.rt.gpu.diagnostics.reset_prompt_probes();
        let traffic = |rt: &Runtime| rt.stream.as_ref().map(|s| s.traffic());
        let stream_start = traffic(&self.rt);
        if let Some(ring) = &self.rt.gpu.spill {
            ring.bytes.set(0);
        }
        let ple = self.rt.ple.as_mut().context("missing Qwen4 PLE pipeline")?;
        let reader = ple.reader();
        reader.jobs = Some(Vec::new());
        let ple_start = reader.reads;
        let wait_start = ple.join_wait;
        let mut parser = output::Parser::new(thinking, stops);
        let mut free = u64::MAX;
        let mut margin = u64::MAX;
        let mut peak = 0;
        let headroom = self.headroom;
        let mut check = |r: hip::Readings| {
            guard(&r, headroom)?;
            free = free.min(r.host_free);
            peak = peak.max(r.dxgi_used);
            margin = margin.min(r.dxgi_budget - r.dxgi_used);
            Ok::<_, anyhow::Error>(r)
        };
        reply.stage("memory");
        check(hip::readings()?)?;
        let greedy = request.sampling.plain_greedy();
        let gpu_sampling = self.gpu_sampling && request.sampling.device_sampling_eligible();
        let top20 = self.gpu_top20
            && self.draft.is_some()
            && request.sampling.top20_temperature().is_some();
        self.rt.top20_temperature = if top20 {
            request.sampling.top20_temperature()
        } else {
            None
        };
        let lookup = self.ngram.is_some() && self.rt.gpu.images.is_empty();
        let speculative = lookup || self.draft.is_some();
        #[cfg(feature = "dflash-eval")]
        let speculative =
            speculative || request.sampling.can_verify(self.gpu_sampling) && self.flash.is_some();
        reply.speculation = if speculative { self.mode } else { "off" };
        let n = ids.len();
        let tools = request.chat.tools.as_deref().unwrap_or_default();
        *saved = if tools.is_empty() && self.rt.gpu.images.is_empty() {
            self.save_for_auxiliary(n, limit)?
        } else {
            None
        };
        reply.stage("cache");
        let mut cursor = self.resume(&ids)?;
        let cached = cursor.pos;
        reply.cache_hit(cached);
        let prefill_start = Instant::now();
        let channel = &mut *reply;
        reply.vision = self
            .rt
            .encode_images(&self.pack, self.vision_device, move || {
                ensure!(!channel.closed(), "client disconnected");
                guard(&hip::readings()?, headroom)
            })?;
        // Keep validation, cache resume and vision failures on the HTTP error path.
        reply.start()?;
        if let Some(ngram) = &mut self.ngram {
            ngram.begin_turn(n);
        }
        if let Some(draft) = &mut self.draft {
            draft.begin_turn(n);
        }
        #[cfg(feature = "dflash-eval")]
        if let Some(flash) = &mut self.flash {
            flash.begin_turn(n);
        }
        self.note(format_args!("Prompt {n}, cached {cached}, limit {limit}"));
        // A cached continuation keeps its exact placement. An auxiliary turn
        // must leave the saved conversation's weights and heat alone.
        let reversible = self.allow_reversible_placement
            && saved.is_none()
            && cached == 0
            && self.rt.gpu.images.is_empty();
        let short = reversible && n < residency::LONG_PROMPT;
        let reuse_long =
            reversible && n >= residency::LONG_PROMPT && self.rt.rolling_experts && limit >= 32;
        let promote_short = short && speculative && short_promotion(n, limit);
        let mut previous = residency::CacheSlots::new();
        let mut placement_s = 0.;
        let mut seeded = false;
        let mut decode_seeded = false;
        if self.elastic && saved.is_none() {
            let start = Instant::now();
            // Copies in cache tails outlive the conversation that made them.
            // A new prompt can reuse any slot that its own reservation offers.
            if let Some(loan) = &mut self.rt.loan {
                previous = loan.release_slots(n > cached + 1);
            }
            self.rt.track_experts()?; // fences and recalls before any suffix writes
            if cached == 0 {
                // Retain physical slots, but collect independent logical counts.
                #[cfg(feature = "matrix-trial")]
                if std::mem::take(&mut self.startup_placement) {
                    self.reusable_placement = true;
                }
                if !((short || reuse_long) && self.reusable_placement) {
                    self.moving = true;
                    self.rt.undo_promotions()?;
                    self.reusable_placement = false;
                    self.moving = false;
                }
                let mut heat = residency::Heat::for_model(&self.pack.spec);
                if let Some(h) = &self.history {
                    seeded = heat.seed(h.counts());
                }
                if promote_short && self.rt.rolling_experts && !seeded {
                    decode_seeded = self.decode_prior.seed(&mut heat);
                }
                self.rt.heat = Some(heat);
            }
            self.rt.heat.as_mut().unwrap().restart_counts();
            placement_s += start.elapsed().as_secs_f64();
        }
        let prefill::Prefill {
            placement,
            groups,
            last_progress,
            inline,
        } = self.prefill_turn(
            &ids,
            &mut cursor,
            reply,
            &mut previous,
            saved.is_some(),
            promote_short,
            seeded,
            prefill_start,
            &mut check,
        )?;
        reply.stage("placement");
        let prefill_costs = self
            .rt
            .gpu
            .diagnostics
            .submissions
            .as_ref()
            .map(std::cell::RefCell::take);
        let prefill_stream = stream_start.zip(traffic(&self.rt));
        if let Some(costs) = &mut self.rt.gpu.diagnostics.host_costs {
            costs.borrow_mut().decoding = true;
        }
        let ple_reads = self
            .rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .reader()
            .reads
            .saturating_sub(ple_start);
        let ple_wait = self
            .rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .join_wait
            - wait_start;
        let jobs = self
            .rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .reader()
            .jobs
            .take()
            .unwrap_or_default();
        // A short background request restores the prior conversation instead
        // of taking another host checkpoint or borrowing any cache tails.
        let snapshot = if saved.is_none() {
            Some((self.rt.cache.checkpoint(cursor)?, self.draft_checkpoint()?))
        } else {
            None
        };
        let mut moved = placement.moved;
        let mut retained = placement.retained;
        placement_s += placement.elapsed.as_secs_f64();
        let mut copies = residency::Copies::default();
        let mut observed = None;
        if self.dynamic_experts {
            self.rt.dynamic = residency::Dynamic::default();
            if saved.is_none() && self.rt.gpu.images.is_empty() && n >= 1024 && limit >= 128 {
                self.rt.dynamic.begin(self.gpu_mib);
            }
        }
        if let Some(heat) = &self.rt.heat {
            let counts = self.rt.route_counts.take();
            #[cfg(feature = "matrix-trial")]
            self.prompt_hits(counts.as_deref());
            if self.history.is_some() && saved.is_none() {
                observed = counts;
            }
            // Exact retries retain their permanent permutation.
            if limit >= 32 {
                let start = Instant::now();
                let scores = heat.scores();
                #[cfg(feature = "matrix-trial")]
                let scores = match &self.history {
                    Some(h) if cached == 0 && saved.is_none() => h.blend(scores),
                    _ => scores,
                };
                if cached == 0 && n >= residency::LONG_PROMPT && !reuse_long {
                    self.moving = true;
                    // Permanent swaps change physical placement, but tail
                    // copies are matched by logical expert and exact address.
                    (moved, copies) =
                        self.rt
                            .promote_elastic_cached(&scores, cursor, limit + 1, &previous)?;
                    self.moving = false;
                } else {
                    if inline {
                        self.reusable_placement = true;
                    } else if promote_short || reuse_long {
                        self.moving = true;
                        for (layer, row) in self.rt.weights.layers.iter_mut().zip(&scores) {
                            #[cfg(feature = "matrix-trial")]
                            let economy =
                                self.rt.gpu.policy.matrix.economy && reuse_long && !speculative;
                            #[cfg(not(feature = "matrix-trial"))]
                            let economy = false;
                            let (changed, kept) = if economy {
                                layer.place_for_decode(
                                    &self.rt.gpu,
                                    row,
                                    self.rt.pinned.batch.bytes(),
                                    Some(limit),
                                )?
                            } else {
                                layer.place_reversible(
                                    &self.rt.gpu,
                                    row,
                                    self.rt.pinned.batch.bytes(),
                                )?
                            };
                            moved += changed;
                            retained += kept;
                        }
                        self.reusable_placement = true;
                        self.moving = false;
                    }
                    copies = self.rt.lend_cached(&scores, n + limit, &previous, limit)?;
                }
                check(self.rt.dynamic_check(limit)?)?;
                placement_s += start.elapsed().as_secs_f64();
            }
        }
        drop(previous);
        let prompt_heat = self.rt.heat.clone();
        if let Some(heat) = &mut self.rt.heat {
            heat.cap_for_decode(n, self.rt.rolling_experts);
            #[cfg(feature = "matrix-trial")]
            if saved.is_none() && cached == 0 {
                if let Some(h) = &self.history {
                    h.begin(heat);
                }
                heat.trace_counts();
            }
        }
        reply.stage("first_token");
        let decode::Outcome {
            ttft,
            prefill_s,
            mut gaps,
            stopped,
            mut refreshed,
            mut refresh_s,
            first_misses,
            decode_move,
            idle_move,
            #[cfg(feature = "t3-trace")]
            probe,
        } = self.decode_turn(
            decode::Options {
                request,
                n,
                limit,
                cached,
                greedy,
                gpu_sampling,
                speculative,
                top20,
                auxiliary: saved.is_some(),
                start,
                prefill_start,
                last_progress,
            },
            &mut cursor,
            &mut ids,
            reply,
            &mut parser,
            &mut check,
        )?;
        if self.rt.gpu.dynamic_pool().is_some() {
            check(self.rt.dynamic_check(0)?)?;
            self.rt.release_dynamic(0)?;
        }
        let memory = check(hip::readings()?)?;
        let generated = ids.len() - n;
        // Hash confirmed IDs before cache cleanup drops the terminal ID or handles a custom stop.
        #[cfg(feature = "wmma-trial")]
        let generated_digest = benchmark_token_events().then(|| direct::token_digest(&ids[n..]));
        // Roll back both caches together after a truncated speculative burst.
        let rollback = cursor.pos + 1 != ids.len();
        let preserved = saved.is_some();
        if let Some(backup) = saved.take() {
            // Complete restoration before reporting success or timing the turn.
            self.moving = true;
            self.restore_after_auxiliary(backup)?;
            self.moving = false;
        } else {
            let (snapshot, draft_snapshot) = snapshot.unwrap();
            if rollback {
                cursor = self.rt.cache.restore(&snapshot)?;
                self.restore_draft(draft_snapshot.as_deref())?;
                self.rt.heat.clone_from(&prompt_heat);
            }
            // The last sampled ID has not yet advanced recurrence or KV.
            ids.truncate(cursor.pos);
            if !rollback
                && promote_short
                && self.rt.rolling_experts
                && let (Some(prompt), Some(decoded)) = (&prompt_heat, &self.rt.heat)
            {
                self.decode_prior.observe(prompt, decoded);
            }
            self.prefix = Some(Prefix {
                tools: !tools.is_empty(),
                ids,
                live: cursor,
                snapshot,
                draft_snapshot,
                prompt_heat,
            });
        }
        let total_s = start.elapsed().as_secs_f64();
        let decode_tps =
            (generated > 1 && total_s > ttft).then(|| (generated - 1) as f64 / (total_s - ttft));
        // select_nth_unstable below reorders the samples. Preserve temporal order
        // in the diagnostic build, after stopping the worker timer.
        #[cfg(feature = "t3-trace")]
        let trace = serde_json::json!({"probe":probe, "gaps_ms":gaps});
        let p95_ms = (!gaps.is_empty()).then(|| {
            let rank = (95 * gaps.len()).div_ceil(100) - 1;
            *gaps.select_nth_unstable_by(rank, f64::total_cmp).1
        });
        self.note(format_args!("Generated {generated}, total {total_s:.3}s"));
        let mapped = misses(&self.rt.mapped_histogram);
        let stats = self
            .draft
            .as_ref()
            .filter(|_| speculative)
            .map(|draft| &draft.stats);
        if let Some(s) = stats {
            refreshed = s.refreshed;
            refresh_s = s.refresh_s;
        }
        let mut report = serde_json::json!({
            "prompt": n, "cached": cached, "limit": limit, "generated": generated,
            "prefill_tps":(prefill_s > 0. && n > cached).then(|| (n - cached) as f64 / prefill_s),
            "queue_s":queue_s, "decode_tps":decode_tps, "p95_ms":p95_ms,
            "tools":!tools.is_empty(),
            "thinking":thinking, "stream":request.stream,
            "preserved_tool_prefix":preserved,
            "device_routing": self.rt.routing.is_some(), "greedy": greedy,
            "kv_k": self.rt.cache.values.key(), "kv_v": self.rt.cache.values,
            "speculation": reply.speculation,
            "mtp": stats, "stop_rollback":rollback,
            "ttft_s": ttft, "total_s": total_s, "elastic": self.elastic,
            "swaps": moved, "copies": copies, "placement_s": placement_s,
            "balance":self.rt.balance,
            "refreshed": refreshed, "refresh_s": refresh_s,
            "mapped_triples": mapped, "mapped_bytes": self.rt.mapped_bytes,
            "first_mapped_triples": first_misses, "gpu_allocated": self.rt.gpu.bytes,
            "host_experts": self.rt.weights.host_bytes, "peak_dxgi": peak,
            "min_host_free": free, "min_dxgi_margin": margin,
            "peak_working_set": memory.peak_working_set, "peak_commit": memory.peak_commit
        });
        if let Some(ring) = &self.rt.gpu.spill {
            report["pageable_upload_bytes"] = ring.bytes.get().into();
        }
        #[cfg(feature = "wmma-trial")]
        if let Some(digest) = generated_digest {
            report["tokens_sha256"] = digest.into();
        }
        report["gpu_top20"] = top20.into();
        if promote_short {
            report["short_placement"] =
                serde_json::json!({"retained_pairs": retained, "inline": inline});
        }
        if reuse_long {
            report["retained_pairs"] = retained.into();
        }
        if self.dynamic_experts {
            report["dynamic_experts"] = serde_json::to_value(&self.rt.dynamic)?;
            report["dynamic_experts"]["end_dxgi_used"] = memory.dxgi_used.into();
            report["peak_gpu_allocated"] = (self.rt.gpu.bytes + self.rt.dynamic.bytes).into();
        }
        if self.decode_promote {
            report["decode_move"] = decode_move.unwrap_or(serde_json::Value::Null);
            report["idle_move"] = idle_move.unwrap_or(serde_json::Value::Null);
        }
        self.report_runtime(
            &mut report,
            reply,
            decode_tps.map(|_| total_s - ttft),
            lookup,
            speculative,
            gpu_sampling,
        )?;
        report["prefill_ple_jobs"] = serde_json::to_value(jobs)?;
        report["prefill_ple_pages"] = ple_reads.into();
        report["prefill_ple_wait_s"] = ple_wait.as_secs_f64().into();
        metrics::record_prefill(&mut report, prefill_stream);
        if let (Some(prefill), Some(costs)) = (prefill_costs, &self.rt.gpu.diagnostics.submissions)
        {
            let timing = if self.rt.gpu.diagnostics.sync_kernel_costs {
                "stream_synchronized"
            } else {
                "host_submit"
            };
            report["kernel_costs"] =
                serde_json::json!({"timing":timing,"prefill":prefill,"after_prefill":costs.take()});
        }
        report["expert_history_seeded"] = seeded.into();
        report["decode_prior_seeded"] = decode_seeded.into();
        #[cfg(feature = "t3-trace")]
        {
            report["t3"] = trace;
        }
        report["sse_send_s"] = reply.sse_send_s().into();
        report["prefill_reused_pairs"] = groups[0].into();
        report["prefill_reused_triples"] = groups[1].into();
        report["prefill_reused_quads"] = groups[2].into();
        report["host_headroom"] = headroom.into();
        report["basin_kv"] = self.rt.cache.basin.is_some().into();
        // Emit the complete inference record before the terminal frame. A
        // client can shut down the server as soon as it receives that frame.
        reply.publish_report(&mut report);
        self.note(format_args!("Metrics {report}"));
        if let Some(b) = &self.rt.cache.basin
            && std::env::var_os("SPUD_BASIN_STATS").is_some()
        {
            b.statistics();
        }
        reply.finish(
            n,
            cached,
            generated,
            stopped || parser.stopped,
            prefill_s,
            decode_tps,
        )?;
        if let (Some(history), Some(rows)) = (&mut self.history, observed)
            && let Err(error) = history.record(&rows)
        {
            eprintln!("Could not save expert history: {error}");
        }
        #[cfg(feature = "matrix-trial")]
        if !rollback && !preserved && cached == 0 {
            self.finish_counts();
        }
        Ok(report)
    }
}
