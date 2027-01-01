use super::*;

mod extension;
use extension::{Extension, extend_pair, extend_threshold};

impl Mtp {
    fn short_scratch(&self) -> Span {
        if self.indexed.is_some() {
            self.versions[0].part(0, plan::balance::WORK - indexed::BYTES)
        } else {
            self.versions[0]
        }
    }

    // Only one committed target step is required for the last prediction.
    // With more space, verify the anchor and the bounded chain together.
    pub fn round(
        &mut self,
        rt: &mut Runtime,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        history: &[u32],
        budget: usize,
        poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        self.round_with_sampler(rt, pack, cursor, history, budget, None, poll)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::resident) fn round_with_sampler(
        &mut self,
        rt: &mut Runtime,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        history: &[u32],
        budget: usize,
        sampler: Option<TargetSampler<'_>>,
        poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        let pos = cursor.pos;
        let pending = self.draft.cache.pending;
        self.saved_pending.copy_from(pending)?;
        let shortlist = self.draft.shortlist;
        let result = self.try_round(rt, pack, cursor, history, budget, sampler, poll);
        // KV and completed groups append beyond pos. Hidden is only updated
        // after target commit. Never rewind just one cache after a commit.
        match result {
            Err(error) if cursor.pos == pos => {
                self.draft.shortlist = shortlist;
                Err(match pending.copy_from(self.saved_pending) {
                    Ok(()) => error,
                    Err(cleanup) => {
                        error.context(format!("draft rollback also failed ({cleanup:#})"))
                    }
                })
            }
            other => other,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_round(
        &mut self,
        rt: &mut Runtime,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        history: &[u32],
        budget: usize,
        sampler: Option<TargetSampler<'_>>,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        let anchor = *history.last().context("missing MTP anchor")?;
        ensure!(!terminal(anchor) && budget > 0 && budget <= rt.cache.ctx - cursor.pos);
        ensure!(
            (self.lookup.is_none() && self.copy.is_none()) || history.len() == cursor.pos + 1,
            "incomplete lookup history"
        );
        let pos = cursor.pos;
        if !matches!(self.refresh, RefreshMode::Off) {
            if self.stats.verified_rows == 0
                && self.depth == 2
                && pos >= residency::LONG_PROMPT
                && budget >= RefreshSchedule::INTERVAL
                && rt.rolling_experts
                && rt.window_cache
            {
                self.schedule.loan_heat.clone_from(&rt.heat);
            }
            let (uploads, elapsed) = self.schedule.update(
                rt,
                pos,
                budget,
                self.versions.len() + usize::from(self.copy.is_some()),
                self.stats.verified_rows,
                self.copier.as_ref(),
            )?;
            self.stats.refreshed += uploads;
            self.stats.refresh_s += elapsed;
        }
        let start = Instant::now();
        let mut inputs = [anchor; 6];
        let mut n = 1;
        let mut made = 0;
        let mut from_lookup = false;
        let mut extension = Extension::Stop;
        let scratch = self.short_scratch();
        let mut third_start = None;
        let repeat = repeated::propose(history, budget, self.copy);
        let mut used_index = false;
        if budget == 1 || repeat.is_some() {
            // Only advance the draft cache for the committed anchor. The
            // ordinary catch-up below consumes the verified prefix.
            self.draft
                .run(rt, pos, &[anchor], self.hidden, scratch, DraftOutput::Cache)?;
            if let Some(triple) = repeat {
                inputs[1..4].copy_from_slice(&triple);
                made = 3;
                n = 4;
                extension = Extension::Copy(triple[2]);
            }
        } else {
            // tandem.cpp 8a4d3518, common/speculative.cpp. The second
            // proposal consumes the preceding GPU token and hidden row.
            // Both scratch images are free until target verification starts.
            let ids = self.versions[1].part(0, 20);
            let mut steps = self.depth.min(budget - 1);
            // Choose once per window. Charge only actual draft projections.
            self.draft.shortlist = self.stats.choose(self.draft.shortlist, 1);
            let extra = if self.draft.shortlist == Some(Shortlist::Ordinary)
                && history.len() == pos + 1
                && let Some((index, table)) = &mut self.indexed
            {
                #[cfg(feature = "matrix-trial")]
                if self.copy == Some(CopyMode::Adaptive) {
                    index.set_core(rt.gpu.policy.matrix.draft_core);
                }
                let prepared = index.prepare(&rt.gpu, history, *table)?;
                self.stats.composition = index.composition.as_ref().map(|c| c.coverage);
                Some(prepared)
            } else {
                None
            };
            self.stats.indexed_steps += usize::from(extra.is_some());
            used_index = extra.is_some();
            let pair = self.copy.is_some() && budget >= 4;
            let margin = pair && self.copy == Some(CopyMode::Adaptive) && extra.is_some();
            self.draft.run(
                rt,
                pos,
                &[anchor],
                self.hidden,
                scratch,
                DraftOutput::Proposal {
                    ids,
                    index: 0,
                    extra,
                    margin,
                },
            )?;
            // Search committed history while the first MTP proposal is in
            // flight. Copy a continuation only if its first ID agrees with
            // MTP. Misses keep the existing chained GPU path.
            if steps >= 2
                && let Some(index) = &mut self.lookup
            {
                let candidates =
                    index.propose(history, self.versions.len().min(budget) - 1, &mut poll)?;
                if candidates.len() >= 2 {
                    self.stats.ngram_matches += 1;
                    rt.gpu
                        .download("draft.first.d2h", ids.part(0, 4), &mut inputs[1..2])?;
                    self.stats.proposal_reads += 1;
                    if inputs[1] == candidates[0] {
                        steps = candidates.len();
                        inputs[2..=steps].copy_from_slice(&candidates[1..]);
                        from_lookup = true;
                        self.stats.ngram_proposed += steps - 1;
                    }
                }
            }
            let mut read = 0;
            if steps >= 2 && !from_lookup {
                let pending = self.draft.cache.pending;
                // The verifier's second image only holds the proposal IDs
                // until verify starts. Keep step zero here, beyond those IDs.
                let after_anchor = self.versions[1].part(32, pending.size());
                after_anchor.copy_from(pending)?;
                // Read the previous device ID and hidden row at every
                // step. Restore the partial pooled key even on cancellation.
                let mut index = 1;
                while index < steps {
                    poll()?;
                    self.stats.record_steps(self.draft.shortlist, 1);
                    self.stats.indexed_steps += usize::from(extra.is_some());
                    self.draft.run(
                        rt,
                        pos + index,
                        &[anchor],
                        scratch.floats(0, 8192),
                        scratch,
                        DraftOutput::Proposal {
                            ids,
                            index,
                            extra,
                            margin: margin && index == 1,
                        },
                    )?;
                    if pair && index == 1 {
                        // Check before restoring the pooled key so an extra
                        // prediction can consume the second draft's state.
                        let mut words = [0u32; 4];
                        let count = if margin { 4 } else { 2 };
                        rt.gpu.download("draft.d2h", ids, &mut words[..count])?;
                        self.stats.proposal_reads += 1;
                        inputs[1..3].copy_from_slice(&words[..2]);
                        read = 2;
                        let margins = margin.then_some([words[2], words[3]]);
                        #[cfg(feature = "matrix-trial")]
                        let lower_gap = margin && rt.gpu.policy.matrix.third20;
                        #[cfg(not(feature = "matrix-trial"))]
                        let lower_gap = false;
                        extension = if lower_gap {
                            extend_threshold(history, &inputs[1..3], margins, 2.0)
                        } else {
                            extend_pair(history, &inputs[1..3], margins)
                        };
                        if extension == Extension::Predict {
                            third_start = Some(Instant::now());
                            steps = 3;
                        }
                    }
                    index += 1;
                }
                pending.copy_from(after_anchor)?;
            }
            if !from_lookup && read < steps {
                rt.gpu.download(
                    "draft.d2h",
                    ids.part(read * 4, (steps - read) * 4),
                    &mut inputs[read + 1..=steps],
                )?;
                self.stats.proposal_reads += 1;
            }
            if let Some(at) = third_start {
                self.stats.third_s += at.elapsed().as_secs_f64();
            }
            // Ignore every queued row beyond the first terminal prediction.
            made = chain_len(&inputs[1..=steps]);
            let status = rt.routing.as_mut().unwrap().0.bytes();
            let executed = if from_lookup { 1 } else { made };
            ensure!(
                status[..executed * 4].iter().all(|&v| v == 0),
                "nonfinite draft router"
            );
            ensure!(
                inputs[1..=made].iter().all(|&id| u64::from(id) < VOCAB),
                "nonfinite draft logits"
            );
            if let Extension::Copy(id) = extension {
                inputs[3] = id;
                made += 1;
            }
            n += made - usize::from(terminal(inputs[made]));
        }
        self.stats.draft_s += start.elapsed().as_secs_f64();
        poll()?;
        let mapped_before = rt.mapped_bytes;
        let start = Instant::now();
        if let (Some(copy), Some(loan)) = (&self.copier, &mut rt.loan) {
            self.stats.interim_rounds += usize::from(loan.publish(copy)?);
        }
        let block = if n == 1 {
            vec![rt.target_step(pack, cursor, anchor, sampler)?]
        } else {
            rt.verify_with_sampler(
                pack,
                cursor,
                &inputs[..n],
                &mut self.versions,
                sampler,
                poll,
            )?
        };
        let keep = block.len();
        // The target verdict fenced these routes. A rejected row still
        // read its experts. Account for it before draft catch-up reuses
        // the packet, and discard this ranking at the next begin_turn.
        if let (Some(demand), Some((host, _))) = (&mut self.schedule.loan_heat, &mut rt.routing) {
            let routes = &host.bytes().as_chunks::<12>().0[..40 * n];
            #[cfg(feature = "matrix-trial")]
            if rt.gpu.policy.matrix.verify.unique && n <= 4 {
                demand.grouped(routes, n);
            } else {
                demand.decode(routes, n, n);
            }
            #[cfg(not(feature = "matrix-trial"))]
            demand.decode(routes, n, n);
        }
        let rows = rt.buffers(n)[0];
        let last = (keep - 1) * 8192;
        self.hidden.copy_from(rows.floats(last, 8192))?;
        self.stats.verified_rows += n;
        let verify_s = start.elapsed().as_secs_f64();
        self.stats.verify_s += verify_s;
        if n <= 4 {
            self.stats.width_counts[n] += 1;
            self.stats.width_verify_s[n] += verify_s;
        }
        if extension == Extension::Predict {
            self.stats.third_verify_s += verify_s;
            self.stats.third_mapped += rt.mapped_bytes - mapped_before;
        }
        if matches!(extension, Extension::Copy(_)) {
            self.stats.copy_verify_s += verify_s;
            self.stats.copy_mapped_bytes += rt.mapped_bytes - mapped_before;
        }
        let start = Instant::now();
        if keep > 1 {
            // A commit may have rotated the old scratch into live state.
            self.draft.run(
                rt,
                pos + 1,
                &inputs[1..keep],
                rows.floats(0, last),
                self.short_scratch(),
                DraftOutput::Cache,
            )?;
        }
        self.stats.catchup_s += start.elapsed().as_secs_f64();
        self.stats.proposed += made;
        self.stats.first_proposed += usize::from(made > 0);
        let accepted = inputs[1..1 + made]
            .iter()
            .zip(&block)
            .take_while(|(x, y)| x == y)
            .count();
        // Inspect only the first mismatch, before the next committed
        // anchor can add that very token to the shortlist.
        if let Some(misses) = &mut self.stats.unavailable
            && accepted < made
            && accepted < 2
            && let Some(&id) = block.get(accepted)
            && let Some(list) = self.draft.shortlist
        {
            let covered = if used_index && let Some((index, _)) = &self.indexed {
                index.covers(id)
            } else {
                list.contains(id)
            };
            misses[accepted] += usize::from(!covered);
        }
        self.stats.second_proposed += usize::from(made >= 2);
        self.stats.second_tested += usize::from(made >= 2 && accepted > 0);
        if from_lookup {
            self.stats.ngram_tested += accepted.min(made - 1);
            self.stats.ngram_accepted += accepted.saturating_sub(1);
        }
        if matches!(extension, Extension::Copy(_)) {
            self.stats.ngram_matches += 1;
            self.stats.ngram_proposed += 1;
            self.stats.ngram_tested += usize::from(accepted >= 2);
            self.stats.ngram_accepted += usize::from(accepted == 3);
            if repeat.is_some() {
                self.stats.repeated_windows += 1;
                self.stats.repeated_accepted += usize::from(accepted == 3);
            }
        }
        if extension == Extension::Predict {
            self.stats.extra_proposed += 1;
            self.stats.extra_tested += usize::from(accepted >= 2);
            self.stats.extra_accepted += usize::from(accepted == 3);
        }
        self.stats.accepted[accepted] += 1;
        Ok(block)
    }
}

pub(super) fn chain_len(ids: &[u32]) -> usize {
    ids.iter()
        .position(|&id| terminal(id))
        .map_or(ids.len(), |i| i + 1)
}
