//! Run a batch of tokens through the decoder and project the requested outputs.
use super::*;
use crate::resident::weights::quant::Hc;

impl<'a> Ops<'a> {
    fn for_layer(
        gpu: &'a Gpu,
        layer: &'a Layer,
        [streams, code, input, output, work]: [Span; 5],
        pos: usize,
        n: usize,
    ) -> Self {
        Self {
            gpu,
            layer,
            streams,
            code,
            input,
            output,
            work,
            pos: pos as u32,
            n,
        }
    }
}

impl Runtime {
    pub(super) fn forward(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        (ids, following): (&[u32], &[u32]),
        mut prediction: Prediction<'_>,
        mut tap: Option<&mut dyn FnMut(usize, Span) -> Result<()>>,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let n = ids.len();
        ensure!(
            plan::KvRows::fits(
                cursor.pos,
                n,
                self.cache.ctx.saturating_sub(following.len()),
                self.tile
            ) && following.len() <= self.tile
                && ids.iter().chain(following).all(|&id| u64::from(id) < VOCAB),
            "invalid tile, token or context"
        );
        if self.prompt_work.is_some() {
            ensure!(
                cursor.pos + n <= self.cache.kv[0].size() / self.cache.values.row_bytes(),
                "prompt exceeds compact KV reservation"
            );
        }
        poll()?;
        let window = self.gpu.window.is_some();
        if window {
            ensure!(
                (2..=8).contains(&n)
                    && following.is_empty()
                    && self.routing.is_some()
                    && self.route_counts.is_none(),
                "invalid verification window"
            );
        }
        #[cfg(feature = "matrix-trial")]
        let stage_in_use = self.gpu.policy.matrix.stage_cache
            && self
                .cache
                .basin
                .as_ref()
                .is_some_and(|b| b.needs_stage(cursor.pos, n));
        #[cfg(not(feature = "matrix-trial"))]
        let stage_in_use = false;
        if self.loan.as_ref().is_some_and(|loan| {
            (n != 1 && !window)
                || cursor.pos + n > loan.protected_end
                || stage_in_use
                || matches!(prediction, Prediction::Prefill(_))
                || self.route_counts.is_some()
        }) {
            self.recall()?;
        }
        let mut next = *cursor;
        let gpu = &self.gpu;
        let start = gpu.timer();
        let ple_hash = pack.ple_hash()?;
        let windows: Vec<_> = ids
            .iter()
            .map(|&id| addresses(ple_hash, next.consume(id)))
            .collect();
        let mut ready = self
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .take_polled(&windows, &mut poll)?;
        // A long tile with no lookahead, usually a prompt's first, reads its
        // rows in the background from here, behind the embedding and layer 0.
        let early = ready.is_none() && self.stream.is_some() && n >= 128;
        if early {
            self.ple
                .as_mut()
                .context("missing Qwen4 PLE pipeline")?
                .prefetch(&self.pool, windows.clone());
        } else if ready.is_none() {
            self.ple
                .as_mut()
                .context("missing Qwen4 PLE pipeline")?
                .reader()
                .begin(windows[0])?;
        }
        gpu.record("ple.begin", start, 0);
        let buffers @ [streams, code, input, _, _] = self.buffers(n);
        // A single row uses the decode kernels, also in a prompt. They read
        // VRAM and mapped experts alike, so placement cannot change its
        // result. The CPU reads no per-layer results until the row completes,
        // unless pageable experts have to be staged for each layer.
        let routed = self
            .routing
            .as_ref()
            .filter(|_| n == 1 || window)
            .map(|(_, status)| *status);
        let global = &self.weights.global;
        let tokens = if n == 1 {
            Tokens::One(ids[0])
        } else if window && n <= 4 {
            Tokens::inline(ids)?
        } else {
            gpu.upload("tokens.h2d", input, ids)?;
            Tokens::Rows(input, n)
        };
        global.embed(gpu, tokens, streams)?;
        gpu.inject_images(cursor.pos, n, streams)?;
        // The next attention norm can consume the previous FFN's code
        // and output directly. Layer 1 needs committed streams for PLE,
        // as do taps and the final projection. Decode owns its own mix.
        let layers = self.weights.layers.len();
        let fuse = n >= 128 && gpu.quant.is_some() && tap.is_none();
        let mut pending = false;
        for (i, layer) in self.weights.layers.iter_mut().enumerate() {
            if i % 4 == 0
                && let Some(b) = &self.cache.basin
            {
                b.prefetch(i / 4, self.cache.kv[i / 4], cursor.pos, n)?;
            }
            if n > 1 {
                poll()?;
            }
            if let Some(p) = &gpu.diagnostics.profile {
                p.borrow_mut().layer(i.to_string());
            }
            let op = Ops::for_layer(gpu, layer, buffers, cursor.pos, n);
            // Fixed device groups can enqueue before routing. Bind their
            // existing permutation now. Inline promotion binds after swaps.
            let (promote, prior) = match &mut prediction {
                Prediction::Prefill(PrefillPlacement::Reuse(plan)) => {
                    plan.bind(i, layer.slots.as_deref())?;
                    (None, Some(&**plan))
                }
                Prediction::Prefill(PrefillPlacement::Promote(stats, moving)) => {
                    (Some((stats, moving)), None)
                }
                _ => (None, None),
            };
            let ahead = op.prefetch_layer(self.stream.as_mut(), prior)?;
            if i == 1 {
                let start = gpu.timer();
                let embedding = &mut self.pinned.batch.data()[..n * 2048];
                if early {
                    ready = Some(
                        self.ple
                            .as_mut()
                            .context("missing Qwen4 PLE pipeline")?
                            .take_polled(&windows, &mut poll)?
                            .context("PLE rows changed in flight")?,
                    );
                }
                if let Some(values) = ready.take() {
                    embedding.copy_from_slice(&values);
                    self.ple
                        .as_mut()
                        .context("missing Qwen4 PLE pipeline")?
                        .recycle(values);
                } else {
                    let reader = self
                        .ple
                        .as_mut()
                        .context("missing Qwen4 PLE pipeline")?
                        .reader();
                    embedding[..2048].copy_from_slice(reader.finish()?);
                    // The GPU waits here. Group the remaining tokens so
                    // many page reads are in flight at once.
                    reader.read_rows(&windows[1..], &mut embedding[2048..], || {
                        poll().map(|()| true)
                    })?;
                }
                gpu.record("ple.join_unpack", start, 0);
                if self.stream.is_some() && n >= 128 && following.len() >= 128 {
                    let mut ahead = next;
                    let rows = following
                        .iter()
                        .map(|&id| addresses(ple_hash, ahead.consume(id)))
                        .collect();
                    self.ple
                        .as_mut()
                        .context("missing Qwen4 PLE pipeline")?
                        .prefetch(&self.pool, rows);
                }
                gpu.upload("ple.h2d", input, embedding)?;
                op.ple(self.cache.conv.floats(90 * 8192, 9 * 8192))?;
            }
            let packed = if fuse {
                op.read_tiled(Hc::Attention, pending)?
            } else {
                op.read(Hc::Attention)?
            };
            #[cfg(feature = "dflash-eval")]
            if let Some(dst) = self.draft_taps {
                let rows = n.min(dflash::HISTORY);
                let width = dflash::QWEN_TAPS.hidden;
                dflash::QWEN_TAPS.capture(
                    gpu,
                    i,
                    input.floats((n - rows) * width, rows * width),
                    dst,
                    rows,
                )?;
            }
            if i % 4 == 3 {
                op.sparse(i / 4, &self.cache, packed, false)?;
            } else {
                op.delta(i - i / 4, &self.cache, packed)?;
            }
            let packed = if fuse {
                op.read_tiled(Hc::Ffn, true)?
            } else {
                op.inject_read(Hc::Ffn)?
            };
            if let Some(status) = routed {
                let w = match &self.loan {
                    Some(loan) => loan.views[i],
                    None => layer.decode.context("unprepared device router")?,
                };
                let status = status.floats(
                    3 * i * n,
                    if window || self.heat.is_some() || self.route_counts.is_some() {
                        3 * n
                    } else {
                        1
                    },
                );
                op.device_moe(
                    Some((w, packed.context("missing packed decode input")?)),
                    status,
                )?;
                self.gpu_calls += n * 8;
                #[cfg(test)]
                if let Some(details) = &self.cache.details {
                    let mut scores = vec![0f32; 256];
                    op.work.floats(2048, 256).read(&mut scores)?;
                    details.borrow_mut().scores.push(scores);
                }
            } else {
                let counts = self
                    .route_counts
                    .as_mut()
                    .map(|rows| rows[i].as_mut_slice());
                let routing = if let Some((stats, moving)) = promote {
                    // Project this tile before swapping. Heat::observe will
                    // commit the same logical counts once all layers finish.
                    let counts = counts.context("missing short prompt counters")?;
                    let selected = op.select_short(&mut self.pinned, counts)?;
                    let scores = self
                        .heat
                        .as_ref()
                        .context("missing prompt heat")?
                        .project_layer(i, counts, n);
                    let start = std::time::Instant::now();
                    **moving = true;
                    let (moved, kept) =
                        layer.place_reversible(gpu, &scores, self.pinned.batch.bytes())?;
                    **moving = false;
                    stats.elapsed += start.elapsed();
                    stats.moved += moved;
                    stats.retained += kept;
                    if let Some(plan) = &mut stats.copies {
                        plan.bind(i, layer.slots.as_deref())?;
                    }
                    Some(moe::Routing::Selected(
                        selected,
                        stats.copies.as_deref_mut(),
                    ))
                } else {
                    Some(moe::Routing::Batch {
                        counts,
                        ahead,
                        prior,
                    })
                };
                // Reborrow the layer after any change to its physical slots.
                let op = Ops::for_layer(gpu, layer, buffers, cursor.pos, n);
                pending = fuse && i > 0 && i + 1 < layers;
                let (host, distinct) = op.moe(
                    (packed, pending),
                    &mut self.pinned,
                    &self.pool,
                    self.quantized,
                    self.stream.as_mut(),
                    routing,
                )?;
                #[cfg(test)]
                if let Some(details) = &self.cache.details {
                    details
                        .borrow_mut()
                        .scores
                        .push(self.pinned.scores(n).to_vec());
                }
                self.cpu_calls += host;
                self.gpu_calls += n * 8 - host;
                self.overflow_triples += distinct;
            }
            if let Some(f) = &mut tap {
                f(i, streams)?;
            }
        }
        let mut logits = vec![];
        match prediction {
            // Without a prediction, wait here for the routes of a single row.
            Prediction::Prefill(_) if routed.is_some() => gpu.sync_compute()?,
            Prediction::Prefill(_) => {}
            Prediction::Logits => {
                let work = self.project(n)?;
                logits.resize(VOCAB as usize * if window { n } else { 1 }, 0.);
                gpu.download("logits.d2h", work, &mut logits)?;
                ensure!(finite(&logits), "nonfinite logits");
            }
            Prediction::SampledRows => {
                ensure!(window);
                let work = self.project(n)?;
                let buffer = self
                    .sampled_rows
                    .as_mut()
                    .context("missing sampled logits buffer")?;
                if let Some(temp) = self.top20_temperature {
                    // The last projection retired its input packing on the same
                    // stream. This view never overlaps logits or new KV rows.
                    let parts = gpu.quant.context("missing top-20 packing scratch")?;
                    queue_top20(gpu, work, parts, code, n, VOCAB as usize, temp)?;
                    let rows = &mut buffer.data()[..40 * n];
                    gpu.download("sample.top20.d2h", code, rows)?;
                    ensure!(rows.as_chunks::<2>().0.iter().all(|pair|pair[0].is_finite() && u64::from(pair[1].to_bits())<VOCAB),"invalid sampled candidate");
                } else {
                    let rows = &mut buffer.data()[..VOCAB as usize * n];
                    gpu.download("logits.d2h", work, rows)?;
                    ensure!(finite(rows), "nonfinite logits");
                }
            }
            Prediction::DeviceDraw(sampler, verdicts) => {
                sampler.draw(gpu, self.project(n)?, code, ids, verdicts)?;
            }
            Prediction::Greedy(id) => {
                // Preserve all four trunk streams for the next-token head.
                *id = device_best(gpu, self.project(n)?, code.part(0, 4))?;
            }
            Prediction::Window(ids) => {
                ensure!(window && ids.len() == n);
                queue_best(gpu, self.project(n)?, code, n)?;
                gpu.download("window.d2h", code, ids)?;
                ensure!(
                    ids.iter().all(|&id| u64::from(id) < VOCAB),
                    "nonfinite window"
                );
            }
        }
        if routed.is_some() {
            // The prediction download or the fence drained all writes, including
            // coherent status. Do not expose the cursor on a rejected row.
            let (host, _) = self.routing.as_mut().unwrap();
            let rows = &host.bytes().as_chunks::<12>().0[..40 * n];
            for (i, group) in rows.chunks_exact(n).enumerate() {
                let strides = self.weights.layers[i]
                    .decode
                    .context("missing device layout")?
                    .layout
                    .strides();
                let triple: usize = strides.iter().sum();
                let profiling = window && self.gpu.diagnostics.verify_costs.is_some();
                if let Some(probe) = &self.gpu.diagnostics.verify_costs
                    && window
                {
                    probe
                        .borrow_mut()
                        .routes(group, strides, self.loan.is_some())?;
                }
                let track_cache = window && self.window_cache;
                #[cfg(feature = "matrix-trial")]
                let track_cache =
                    track_cache || (self.window_cache && self.gpu.policy.matrix.read_ways != 0);
                for row in group {
                    // Charge every verified row, even when its proposal loses.
                    let misses = if profiling || track_cache {
                        if self.window_cache {
                            let hits = u64::from(row[2]);
                            let fills = u64::from(row[3]);
                            ensure!(hits + fills <= 8, "invalid expert cache counters");
                            self.cache_stats.hits += hits;
                            self.cache_stats.fills += fills;
                            self.cache_stats.hit_bytes += hits * triple as u64;
                            self.cache_stats.written_bytes += fills * triple as u64;
                        }
                        u32::from(row[0])
                    } else {
                        u32::from_ne_bytes(row[..4].try_into().unwrap())
                    };
                    ensure!(misses <= 8, "nonfinite router");
                    self.mapped_histogram[misses as usize] += 1;
                    self.mapped_bytes += triple * misses as usize;
                    if !window {
                        self.overflow_triples += misses as usize;
                    }
                }
            }
            // A tracked prompt row joins the prompt totals observed below.
            if let Some(counts) = &mut self.route_counts {
                for (layer, row) in counts.iter_mut().zip(rows) {
                    for &id in &row[4..] {
                        layer[id as usize] += 1;
                    }
                }
            } else if !window && let Some(heat) = &mut self.heat {
                heat.decode(rows, 1, 1);
            }
        }
        if let (Some(heat), Some(counts)) = (&mut self.heat, &self.route_counts) {
            heat.observe(counts, n);
        }
        *cursor = next;
        Ok(logits)
    }

    pub(super) fn project(&self, n: usize) -> Result<Span> {
        let [streams, code, input, output, work] = self.buffers(n);
        let gpu = &self.gpu;
        let global = &self.weights.global;
        let rows = if gpu.window.is_some() { n } else { 1 };
        let op = Ops {
            gpu,
            layer: global,
            streams: streams.floats((n - rows) * 8192, rows * 8192),
            code,
            input,
            output,
            work,
            pos: 0,
            n: rows,
        };
        if let Some(p) = &gpu.diagnostics.profile {
            p.borrow_mut().layer("output".into());
        }
        op.read(Hc::Output)?;
        global.mm(gpu, "output.weight", input, work, rows)?;
        if self.text_generation {
            // Keep raw logits available for scoring and reference comparisons.
            gpu.launch(
                c"qwen_text_logits",
                rows,
                256,
                &mut [work.into(), u32::try_from(VOCAB)?.into()],
            )?;
        }
        Ok(work)
    }
}

// Fold each block without branches so the check vectorizes.
fn finite(x: &[f32]) -> bool {
    x.chunks(4096)
        .all(|block| block.iter().fold(true, |ok, v| ok & v.is_finite()))
}
