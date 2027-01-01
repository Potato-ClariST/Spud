use super::*;
impl Ops<'_> {
    pub(in crate::resident) fn moe(
        &self,
        (packed, defer_inject): (Option<Span>, bool),
        pinned: &mut Exchange,
        pool: &rayon::ThreadPool,
        quantized: bool,
        stream: Option<&mut stream::Stream>,
        routing: Option<Routing<'_>>,
    ) -> Result<(usize, usize)> {
        let mut queued = Vec::new();
        let mut copies = None;
        let mut device_sources = None;
        let (counts, selected) = match routing {
            Some(Routing::Batch {
                counts,
                ahead,
                prior,
            }) => {
                queued = ahead;
                device_sources = prior;
                (counts, None)
            }
            Some(Routing::Selected(Selected { pairs, weights }, plan)) => {
                copies = plan;
                (None, Some((pairs, weights)))
            }
            None => (None, None),
        };
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let router = self.input.floats(n * 2048, n * 256);
        let shared = self.work.floats(n * 1024, n * 2048);
        let gate = self.work.floats(n * 3072, n);
        let exchange = self.work.floats(n * 3088, n * (8 * 2048 + 16));
        let routed_work = self
            .work
            .floats(n * (3088 + 8 * 2048 + 16), n * 8 * (2 * 512 + 4));
        let layout = l.expert_layout()?;
        let quant = l.quant_weights().filter(|_| g.quant.is_some());
        // Stage every multi-row tile so its nonresident experts use the same
        // Q8_1 GPU arithmetic as resident ones, whatever the placement. Only
        // the reference triple has AVX2 dots for the optional CPU short tiles.
        let mixed = layout != weights::quant::ExpertLayout::REFERENCE;
        let mut stream = stream.filter(|_| {
            crate::plan::stage_tile(n as u64, g.policy.cpu_short_tiles, mixed) && quant.is_some()
        });
        let mapped = pinned.address().filter(|_| n == 1);
        let fused = mapped.and_then(|_| l.f32_router());
        let mut clock = g.group_clock(n)?;
        // One FP16 operand serves the router and the shared expert.
        let inputs16 = fused.is_none()
            && selected.is_none()
            && g.policy.gpu_prompt_groups
            && stream.is_some()
            && n >= 128
            && l.moe_inputs16(g, self.input, router, n)?;
        if fused.is_none() && selected.is_none() && !inputs16 {
            l.mm(g, "ffn_gate_inp.weight", self.input, router, n)?;
        }
        let matrices = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .map(|name| &l.host[name]);
        let first = matrices[0].first;
        let mix_weights = exchange.floats(n * 8 * 2048, n * 16);
        let x = self.input.floats(0, n * 2048);
        if g.policy.gpu_prompt_groups
            && n >= 128
            && let (Some(stage), Some(w)) = (&mut stream, quant)
        {
            // The shared expert has finished with the start of the work area
            // before each token is packed there for the routed gate and up.
            let independent = || -> Result<Option<Span>> {
                self.prompt_gate(gate)?;
                if inputs16 {
                    let [a, b] = [0, n * 512].map(|at| self.work.floats(at, n * 512));
                    l.shared_inputs16(g, [a, b], n)?;
                    launch!(g, c"swiglu", n * 2, 256, a, b);
                    l.mm(g, "ffn_down_shexp.weight", a, shared, n)?;
                } else {
                    self.shared_expert(shared)?;
                }
                weights::quant::pack_tokens(g, layout, x, self.work.part(0, n * 4096))
            };
            let (plan, early) = crate::resident::prompt::Plan::build(
                g,
                router,
                mix_weights,
                (first, l.slots.as_deref(), l.decode.map(|d| d.slots)),
                counts,
                pinned.batch.data(),
                if !queued.is_empty() && (layout.paired_iq4(g, n) || layout.adaptive(g, n)) {
                    crate::resident::prompt::Grouping::PrefetchedPair
                } else if !queued.is_empty() {
                    crate::resident::prompt::Grouping::Fixed
                } else if layout.adaptive(g, n) || layout.paired_iq4(g, n) {
                    crate::resident::prompt::Grouping::Adaptive
                } else {
                    crate::resident::prompt::Grouping::Compact
                },
                independent,
            )?;
            clock.mark("group.router")?;
            plan.trace(g, mix_weights, self.pos, first)?;
            // Submit the first ring before shared/resident compute. Only
            // reuse a slot after its previous consumer has queued its fence.
            if queued.is_empty() && g.policy.early_stage {
                for batch in plan.uploads.iter().take(crate::plan::STAGE_SLOTS) {
                    queued.push(stage.prepare_device(
                        g,
                        matrices,
                        batch.ids(),
                        Some(batch.table),
                        device_sources,
                    )?);
                }
            }
            let mut queued = queued.into_iter();
            let packed = match early {
                Some(packed) => packed,
                None => {
                    self.prompt_gate(gate)?;
                    self.shared_expert(shared)?;
                    weights::quant::pack_tokens(g, layout, x, self.work.part(0, n * 4096))?
                }
            };
            clock.mark("group.shared")?;
            // FP16 expert rows take half of the exchange.
            let half = weights::quant::half_tokens(packed, n);
            let rows = |begin: usize, len: usize| {
                let bytes = if half { 4096 } else { 8192 };
                exchange.part(begin * bytes, len * bytes)
            };
            weights::quant::experts_packed(
                g,
                layout,
                w,
                (x, packed),
                routed_work,
                rows(0, plan.resident.len()),
                weights::quant::Routes::Prepared(plan.resident),
            )?;
            clock.mark("group.resident")?;
            for batch in &plan.uploads {
                let transfer = match queued.next() {
                    Some(prefetched) => prefetched.bind(batch.table, batch.ids().len())?,
                    None => stage.prepare_device(
                        g,
                        matrices,
                        batch.ids(),
                        Some(batch.table),
                        device_sources,
                    )?,
                };
                stage.consume(
                    g,
                    transfer,
                    (x, packed),
                    routed_work,
                    rows(batch.begin, batch.table.len()),
                )?;
            }
            clock.mark("group.staged")?;
            if half {
                self.mix_half(shared, exchange, gate, mix_weights, defer_inject)?;
            } else {
                self.mix_prompt(shared, (exchange, None), gate, mix_weights, defer_inject)?;
            }
            clock.mark(if defer_inject {
                "group.mix"
            } else {
                "group.mix_inject"
            })?;
            return Ok((0, plan.distinct));
        }
        let compact = stream.is_some() && g.policy.compact_routing;
        let (inputs, rest) = if mapped.is_some() {
            pinned.receive(g, self.input, fused)?.split_at_mut(2304)
        } else {
            let (inputs, rest) = pinned.batch.data().split_at_mut(n * 2304);
            if compact {
                // Shared expert scratch is dead until the route readback completes.
                let pairs = self.work.floats(0, n * 16);
                launch!(g, c"prompt_top8", n, 32, router, pairs);
                g.download("router.top8.d2h", pairs, &mut inputs[n * 2048..n * 2064])?;
            } else if stream.is_some() {
                if selected.is_none() {
                    g.download("router.d2h", router, &mut inputs[n * 2048..])?;
                }
            } else {
                g.download("router_activation.d2h", self.input, inputs)?;
            }
            (inputs, rest)
        };
        let (x, scores) = inputs.split_at(n * 2048);
        let start = g.timer();
        let mut routes = Vec::with_capacity(n * 8);
        let (selected, mut weights) = match selected {
            Some((pairs, weights)) => (Some(pairs), weights),
            None => (None, vec![0.; n * 16]),
        };
        let device = if let Some(pairs) = selected {
            map_routes(pairs, first, &mut routes, &mut weights, l.slots.as_deref())?
        } else if compact {
            compact_routes(
                &scores[..n * 16],
                first,
                &mut routes,
                &mut weights,
                counts,
                l.slots.as_deref(),
            )?
        } else {
            group_routes(
                scores,
                first,
                &mut routes,
                &mut weights,
                counts,
                l.slots.as_deref(),
            )?
        };
        let (resident, host) = routes.split_at(device);
        ensure!(
            host.is_empty()
                || stream.is_some()
                || g.policy.cpu_experts
                || (g.policy.cpu_short_tiles && (2..128).contains(&n) && !mixed),
            "Qwen4 GPU expert path unavailable. CPU expert computation requires --cpu-experts"
        );
        let distinct = host.chunk_by(|a, b| a & 255 == b & 255).count();
        g.record("router.select", start, 0);
        clock.mark("group.router")?;
        if stream.is_some()
            && let Some(profile) = &g.diagnostics.profile
        {
            profile
                .borrow_mut()
                .routes(self.pos, first, &routes, &weights)?;
        }

        let mut clock = g.group_clock(n)?;
        if stream.is_some() {
            g.upload("mix.h2d", mix_weights, &weights)?;
        }
        let out = exchange.floats(0, device * 2048);
        let combined = quant
            .filter(|_| n == 1 && layout == weights::quant::ExpertLayout::REFERENCE)
            .and_then(|w| l.shared_q8().map(|s| (s, w)));
        self.prompt_gate(gate)?;
        if combined.is_none() {
            self.shared_expert(shared)?;
        }
        clock.mark("group.shared")?;
        let first_batch = if g.policy.early_stage
            && !host.is_empty()
            && let Some(stage) = &mut stream
        {
            Some(stage.prepare(g, matrices, host, n, copies.as_deref())?)
        } else {
            None
        };
        let early = g.policy.fused_decode && combined.is_some() && !host.is_empty();
        if let Some((s, w)) = combined {
            // A quantized router may have reused the pack workspace.
            let packed = packed.filter(|_| l.f32_router().is_some());
            let enqueue = || {
                weights::quant::decode_experts(g, s, w, resident, (self.input, packed), shared, out)
            };
            if early {
                // Keep HIP submission on this thread. Only CPU input and
                // output slices enter the worker pool. Join even if HIP
                // submission fails before the mapped suffix is consumed.
                let start = g.timer();
                let mut cpu_result = Ok(());
                pool.in_place_scope(|scope| {
                    scope.spawn(|_| {
                        cpu_result = cpu::run(
                            pool,
                            matrices,
                            host,
                            x,
                            &mut rest[..host.len() * 2048],
                            quantized,
                        );
                    });
                    enqueue()?;
                    g.query_stream()
                })?;
                cpu_result?;
                g.record("experts.overlap", start, 0);
            } else {
                enqueue()?;
            }
        } else if let Some(w) = quant {
            use weights::quant::Routes;
            let mode = if n == 1 {
                Routes::Decode(resident)
            } else {
                Routes::Prompt(resident)
            };
            weights::quant::experts_for(
                g,
                layout,
                w,
                self.input.floats(0, n * 2048),
                routed_work,
                out,
                mode,
            )?;
        } else if n == 1 {
            let mut ids = [0; 8];
            for (dst, &id) in ids.iter_mut().zip(resident) {
                *dst = id as usize;
            }
            l.routed(g, &ids[..device], self.input, routed_work, out)?;
        } else {
            l.prompt_routes(g, resident, self.input, routed_work, out)?;
        }
        clock.mark("group.resident")?;
        let on_cpu = if let Some(stage) = stream {
            stage.run(
                g,
                matrices,
                host,
                (
                    self.input.floats(0, n * 2048),
                    None,
                    routed_work,
                    exchange.floats(device * 2048, host.len() * 2048),
                ),
                copies,
                first_batch,
            )?;
            clock.mark("group.staged")?;
            0
        } else {
            let size = host.len() * 2048;
            if !host.is_empty() && !early {
                let start = g.timer();
                g.query_stream()?;
                g.record("experts.query", start, 0);
                let start = g.timer();
                cpu::run(pool, matrices, host, x, &mut rest[..size], quantized)?;
                g.record("experts.cpu", start, 0);
            }
            // Device slots precede CPU slots. Upload all host outputs and
            // scatter indices in one transaction, then reduce in router order.
            let len = size + weights.len();
            rest[size..len].copy_from_slice(&weights);
            if let Some(mailbox) = mapped {
                Mix {
                    rows: exchange,
                    far: Some((device, mailbox.floats(2304, size))),
                    order: Order::Placed,
                    weights: (mailbox.floats(2304 + size, weights.len()), 16),
                    shared: Some((shared, 2048, gate)),
                    n: 2048,
                    top: 8,
                }
                .run(g, 1, self.injected())?;
                return Ok((host.len(), distinct));
            }
            g.upload(
                "experts.h2d",
                exchange.floats(device * 2048, len),
                &rest[..len],
            )?;
            host.len()
        };
        self.mix_prompt(shared, (exchange, None), gate, mix_weights, defer_inject)?;
        clock.mark(if defer_inject {
            "group.mix"
        } else {
            "group.mix_inject"
        })?;
        Ok((on_cpu, distinct))
    }
}
