use super::*;

const TABLE: usize = N + 3 * N * 8;
const TAGS: usize = 2 * TABLE + pool::DESCRIPTOR * N;

#[derive(Default)]
struct RefreshPlan<'a> {
    stream: Option<&'a Refresh>,
    budget: usize,
    #[cfg(feature = "matrix-trial")]
    tags: Option<tags::Tags>,
}

impl Runtime {
    pub(in crate::resident) fn recalled_scratch_bytes(&self) -> usize {
        self.loan
            .as_ref()
            .map_or(self.scratch.size(), |loan| loan.scratch.size())
    }

    pub(in crate::resident) fn recall(&mut self) -> Result<()> {
        if let Some(loan) = &self.loan {
            if let Some(refresh) = &loan.refresh {
                refresh.wait_on_compute()?;
            }
            self.gpu.sync_compute()?;
            self.scratch = loan.scratch;
            self.gpu.quant = Some(loan.quant);
            self.loan = None;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::resident) fn lend(&mut self, counts: &[Vec<u32>], end: usize) -> Result<Copies> {
        self.lend_cached(counts, end, &CacheSlots::new(), end)
    }

    pub(in crate::resident) fn refresh_on(
        &mut self,
        stream: Option<&Refresh>,
        remaining: usize,
    ) -> Result<Copies> {
        self.refresh_loan(stream, remaining, None)
    }

    pub(in crate::resident) fn refresh_loan(
        &mut self,
        stream: Option<&Refresh>,
        remaining: usize,
        demand: Option<&mut Heat>,
    ) -> Result<Copies> {
        self.refresh_with(stream, remaining, demand, 0)
    }

    #[cfg(feature = "matrix-trial")]
    pub(in crate::resident) fn refresh_paced(
        &mut self,
        remaining: usize,
        budget: usize,
    ) -> Result<Copies> {
        ensure!(self.rolling_experts && !self.window_cache && budget > 0);
        self.refresh_with(None, remaining, None, budget)
    }

    fn refresh_with(
        &mut self,
        stream: Option<&Refresh>,
        remaining: usize,
        demand: Option<&mut Heat>,
        budget: usize,
    ) -> Result<Copies> {
        let loan = self.loan.as_mut().context("missing loan")?;
        let end = loan.end;
        let plan = RefreshPlan {
            stream,
            budget,
            #[cfg(feature = "matrix-trial")]
            tags: if self.gpu.policy.matrix.verify.keep && self.draft_space.is_some() {
                self.gpu.sync_compute()?;
                Some(tags::Tags::capture(loan, TAGS)?)
            } else {
                None
            },
        };
        let previous = loan.release_slots(false);
        self.recall()?;
        let heat = self.heat.as_mut().context("missing route history")?;
        heat.cap();
        let scores = if let Some(cache) = demand {
            let history = DECODE_HISTORY;
            #[cfg(feature = "matrix-trial")]
            let history = match self.gpu.policy.matrix.verify.history {
                0 => history,
                rows => rows,
            };
            cache.cap_rows(history);
            cache.scores()
        } else {
            heat.scores()
        };
        self.lend_on(&scores, end, &previous, remaining, plan)
    }

    pub(in crate::resident) fn lend_cached(
        &mut self,
        counts: &[Vec<u32>],
        end: usize,
        previous: &CacheSlots,
        remaining: usize,
    ) -> Result<Copies> {
        self.gpu.sync()?;
        self.lend_on(counts, end, previous, remaining, RefreshPlan::default())
    }

    fn lend_on(
        &mut self,
        counts: &[Vec<u32>],
        end: usize,
        previous: &CacheSlots,
        remaining: usize,
        plan: RefreshPlan<'_>,
    ) -> Result<Copies> {
        let (stream, budget) = (plan.stream, plan.budget);
        ensure!(
            self.gpu.spill.is_none()
                && self.loan.is_none()
                && self.routing.is_some()
                && self.route_counts.is_none()
                && end <= self.cache.ctx
                && remaining <= end
                && counts.len() == LAYERS
                && counts.iter().all(|row| row.len() == EXPERTS),
            "invalid expert loan"
        );
        let scratch = self.scratch;
        let quant = self.gpu.quant.context("missing packed scratch")?;
        ensure!(scratch.size() >= WORK + META && quant.size() >= PACK);
        // Caller fenced the previous readers before releasing these spans.
        // Include the active horizon and even a partially filled index group.
        let protected_end = protected_end(end, remaining, self.rolling_experts);
        let mut extra = vec![None; N];
        // fill_loan bounds each copy by its actual gate/up/down page counts.
        let layout = inline::Layout::new(self)?;
        let (widths, bytes, mixed) = (&layout.widths, layout.bytes, layout.mixed);
        let slots = |s, keep| layout.slots(s, keep);
        let (mut available, kv) = layout.target(self, protected_end);
        let mut copies = Copies::default();
        let tail = available.len();
        if let Some(pool) = self.replica_pool {
            available.extend(slots(pool, 0));
        }
        if let Some(tails) = self.gpu.policy.delta_tails {
            for span in tails {
                available.extend(slots(span, 0));
            }
        }
        let persistent = available.len();
        available.extend(slots(scratch, WORK + META).chain(slots(quant, PACK)));
        // The device sync above drains both copy streams. Forward recalls
        // the loan before any non-routed tile can reuse the staging ring.
        let staging = self
            .stream
            .as_ref()
            .filter(|_| self.rolling_experts)
            .map(|s| s.device);
        if let Some(ring) = staging {
            available.extend(slots(ring, 0));
        }
        let regular = available.len();
        let mut wanted = vec![false; N];
        // Existing exact-size replicas can receive the same one-read credit
        // with mixed quants. Oversized slots can be reclaimed by larger
        // experts and are only considered for reuse after class assignment.
        let credit_reuse = self.rolling_experts && !previous.is_empty();
        if (self.balance.is_some() && !previous.is_empty()) || credit_reuse {
            for slot in &available {
                if let Some(&key) = previous.get(&u64::from(*slot)) {
                    wanted[key] =
                        self.balance.is_some() || reuse_credit(widths[key / EXPERTS], slot.size());
                }
            }
        }
        let hot = rank(counts, self, &wanted, credit_reuse, remaining)?;
        // Use the normal KV, index and scratch slots first. Only overflow
        // demand can justify allocating more memory. Refreshes reuse this pool.
        self.grow_dynamic(bytes, hot.len().saturating_sub(regular))?;
        if let Some(pool) = self.gpu.dynamic_pool() {
            available.extend(slots(pool, 0));
        }
        copies.capacity = available.len();
        // Cap this experiment by the existing pool, independently of
        // model size or host memory. Normally leave seven eighths for heat.
        const WAYS: usize = 8;
        const MAX_WAYS: usize = 12;
        let mut entries = vec![Vec::<u64>::new(); LAYERS];
        let mut regular_slots = Vec::with_capacity(available.len());
        if self.window_cache && self.rolling_experts && remaining > 1 {
            let required: Vec<_> = self
                .weights
                .layers
                .iter()
                .zip(widths)
                .map(|(layer, &width)| {
                    let w = layer.decode.unwrap();
                    if w.first < EXPERTS && w.cache_kernels(&self.gpu).is_some() {
                        width
                    } else {
                        0
                    }
                })
                .collect();
            let sizes: Vec<_> = available.iter().map(|s| s.size()).collect();
            let (quota, ways) = (sizes.len() / 8, WAYS);
            #[cfg(feature = "matrix-trial")]
            let (quota, ways) = match self.gpu.policy.matrix.read_ways {
                0 => (quota, ways),
                ways => {
                    const { assert!(TAGS + LAYERS * 32 * 16 <= META) };
                    ensure!(ways <= 32 && self.draft_space.is_none());
                    (sizes.len(), ways)
                }
            };
            let max_ways = MAX_WAYS;
            #[cfg(feature = "matrix-trial")]
            let (quota, ways, max_ways) = match self.gpu.policy.matrix.verify.ways {
                0 => (quota, ways, max_ways),
                limit => {
                    // Keep at least half of the regular slots for heat-ranked
                    // copies. Spare draft space can top up to one full wave.
                    ensure!(ways == WAYS && (16..=32).contains(&limit));
                    (sizes.len() * limit / 64, limit, 32)
                }
            };
            #[cfg(feature = "matrix-trial")]
            let (quota, ways, max_ways) = {
                const { assert!(TAGS + LAYERS * 64 * 16 <= META) };
                let trial = &self.gpu.policy.matrix;
                let budget = trial.window_budget;
                if budget != 0
                    && trial.verify.lru
                    && !trial.verify.fit
                    && self.draft_space.is_some()
                {
                    // 32 preserves the ordinary ranked set. Larger budgets
                    // exchange a fraction of those copies for online fills.
                    (sizes.len() * budget / 64, budget, 64)
                } else if budget != 0
                    && trial.recent
                    && trial.read_ways == 32
                    && self.draft_space.is_none()
                {
                    (quota, budget, max_ways)
                } else {
                    (quota, ways, max_ways)
                }
            };
            let standard = || {
                (
                    crate::plan::slots::window_slots(&sizes, &required, quota, ways),
                    max_ways,
                )
            };
            #[cfg(feature = "matrix-trial")]
            let (owners, max_ways) =
                if self.gpu.policy.matrix.verify.fit && self.draft_space.is_some() {
                    (
                        verification::plan_slots(self, &sizes, &required, &hot, counts),
                        32,
                    )
                } else {
                    standard()
                };
            #[cfg(not(feature = "matrix-trial"))]
            let (owners, max_ways) = standard();
            for (idx, (slot, owner)) in available.into_iter().zip(owners).enumerate() {
                if let Some(layer) = owner {
                    ensure!(u64::from(slot).is_multiple_of(16));
                    entries[layer].extend([u64::from(slot), u64::MAX]);
                    copies.cache_slots += 1;
                    copies.cache_bytes += slot.size();
                } else {
                    regular_slots.push((idx, slot));
                }
            }
            // Keep the normal heat-ranked set and its addresses unchanged.
            // Draft::run checks the same rolling boundary before writing,
            // even when it precedes target forward. These slots fill on
            // demand and need no additional prompt-time uploads.
            if let Some(draft) = self.draft_space {
                let extra = slots(draft.kv, protected_end * draft.row_bytes)
                    .chain(slots(draft.index, protected_end.div_ceil(4) * 512))
                    .chain(slots(draft.workspace, 0));
                #[cfg(feature = "matrix-trial")]
                let extra = extra.chain(
                    self.cache
                        .basin
                        .as_ref()
                        .filter(|_| self.gpu.policy.matrix.stage_cache)
                        .and_then(|b| b.idle_stage(end - remaining))
                        .into_iter()
                        .flat_map(|stage| slots(stage, 0)),
                );
                for slot in extra {
                    let owner = (0..LAYERS)
                        .filter(|&i| required[i] == slot.size() && entries[i].len() < max_ways * 2)
                        .min_by_key(|&i| entries[i].len());
                    if let Some(i) = owner {
                        ensure!(u64::from(slot).is_multiple_of(16));
                        entries[i].extend([u64::from(slot), u64::MAX]);
                        copies.draft_cache_slots += 1;
                        copies.cache_slots += 1;
                        copies.cache_bytes += slot.size();
                        copies.capacity += 1;
                    }
                }
            }
        } else {
            regular_slots.extend(available.into_iter().enumerate());
        }
        if self.balance.is_none() && !mixed {
            regular_slots.truncate(hot.len());
        }
        let mut chosen = if mixed {
            fit_classes(
                widths,
                regular_slots.iter().map(|(_, slot)| slot.size()),
                &hot,
            )
        } else {
            hot.into_iter()
                .take(regular_slots.len())
                .map(|(i, id)| (i * EXPERTS + id, bytes))
                .collect()
        };
        if mixed && !previous.is_empty() {
            let mut prior = vec![0; N];
            for &(_, slot) in &regular_slots {
                if let Some(&key) = previous.get(&u64::from(slot)) {
                    prior[key] = slot.size();
                }
            }
            retain_classes(widths, &mut chosen, &prior);
        }
        copies.skipped = copies.capacity - chosen.len() - copies.cache_slots;
        let mut record = |idx| {
            if idx < kv {
                copies.kv += 1;
            } else if idx < tail {
                copies.index += 1;
            } else if idx < persistent {
                copies.dedicated += 1;
            } else if idx < regular {
                copies.scratch += 1;
            } else {
                copies.dynamic += 1;
            }
        };
        let mut classes = vec![0; N];
        for &(key, width) in &chosen {
            classes[key] = width;
        }
        let mut cached = CacheSlots::new();
        for &(idx, slot) in &regular_slots {
            let addr = u64::from(slot);
            if let Some(&key) = previous
                .get(&addr)
                .filter(|&&key| classes[key] == slot.size())
            {
                extra[key] = Some(slot);
                cached.insert(addr, key);
                copies.reused += 1;
                record(idx);
            }
        }
        let mut empty = std::collections::BTreeMap::new();
        for (idx, slot) in regular_slots.into_iter().rev() {
            if !cached.contains_key(&u64::from(slot)) {
                empty
                    .entry(slot.size())
                    .or_insert_with(Vec::new)
                    .push((idx, slot));
            }
        }
        for (key, width) in chosen {
            if extra[key].is_some() {
                continue;
            }
            let (idx, slot) = empty
                .get_mut(&width)
                .and_then(Vec::pop)
                .context("insufficient loan slots")?;
            record(idx);
            cached.insert(slot.into(), key);
            extra[key] = Some(slot);
        }
        let n = copies.uploads();
        ensure!(cached.len() == n + copies.reused);
        if cached.is_empty() && copies.cache_slots == 0 {
            return Ok(copies);
        }
        // Two immutable maps and a worst-case five-word descriptor per
        // expert fit inside the original metadata reservation.
        const { assert!(TAGS + LAYERS * MAX_WAYS * 16 <= META && MAX_WAYS <= 32) };
        let meta = scratch.part(WORK, META);
        let rows = meta.part(2 * TABLE, n * pool::DESCRIPTOR);
        let (mut views, _map, fills) =
            self.loan_views(meta.part(0, TABLE), &extra, previous, rows)?;
        // This region never aliases a normal replica or the async move list.
        // Only publish tags on the final table. Interim views never write
        // the cache. Do not import tags on recall, promotion or a new turn.
        if copies.cache_slots > 0 {
            #[cfg(feature = "matrix-trial")]
            if let Some(snapshot) = plan.tags {
                if self.gpu.policy.matrix.verify.stable {
                    snapshot.assign(widths, &mut entries);
                }
                for (layer, (view, ways)) in views.iter().zip(&mut entries).enumerate() {
                    self.cache_stats.restored += snapshot.restore(
                        layer,
                        view.first,
                        &_map[layer * EXPERTS..][..EXPERTS],
                        ways,
                    );
                }
            }
            #[cfg(feature = "matrix-trial")]
            {
                copies.upper_slots = entries
                    .iter()
                    .map(|v| (v.len() / 2).saturating_sub(32))
                    .sum();
            }
            let words: Vec<_> = entries.iter().flatten().copied().collect();
            let tags = meta.part(TAGS, words.len() * 8);
            tags.upload(&words)?;
            let mut offset = 0;
            for (view, layer) in views.iter_mut().zip(entries) {
                if !layer.is_empty() {
                    view.window_cache = Some(tags.part(offset, layer.len() * 8));
                    offset += layer.len() * 8;
                }
            }
            ensure!(offset == tags.size());
        }
        #[cfg(not(feature = "matrix-trial"))]
        ensure!(budget == 0);
        let mut pending = None;
        #[cfg(feature = "matrix-trial")]
        let mut paced = None;
        if let Some(grid) = fills {
            if stream.is_some() || budget != 0 {
                // The old readers retired in recall(). Route both evictions
                // and new fills through their host addresses until publication.
                for (key, dst) in extra.iter_mut().enumerate() {
                    if dst.is_some_and(|s| previous.get(&s.into()) != Some(&key)) {
                        *dst = None;
                    }
                }
                let (interim, _, moves) =
                    self.loan_views(meta.part(TABLE, TABLE), &extra, previous, rows.part(0, 0))?;
                ensure!(moves.is_none());
                pending = Some(std::mem::replace(&mut views, interim));
                if let Some(copy) = stream {
                    copy.enqueue(&self.gpu, grid)?;
                } else {
                    #[cfg(feature = "matrix-trial")]
                    {
                        // loan_views emits descriptors in layer, logical ID order.
                        // Only new copies are in the list. Reused slots stay live.
                        paced = Some(paced::Batch::new(
                            rows,
                            bytes,
                            budget,
                            remaining,
                            views
                                .iter()
                                .zip(pending.as_ref().unwrap())
                                .map(|(old, new)| new.first - old.first),
                        )?);
                    }
                }
            } else {
                grid.launch(&self.gpu)?;
                // Subsequent compute on this stream is ordered after the fill.
            }
        }
        self.loan = Some(Loan {
            end,
            protected_end,
            staging,
            views,
            refresh: stream.filter(|_| pending.is_some()).cloned(),
            pending,
            #[cfg(feature = "matrix-trial")]
            paced,
            scratch,
            quant,
            cached,
        });
        self.scratch = scratch.part(0, WORK);
        self.gpu.quant = Some(quant.part(0, PACK));
        Ok(copies)
    }
}
