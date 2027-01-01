//! Verify target windows and commit only the accepted prefix.
use super::*;

fn record_bytes(live: usize) -> usize {
    30 * 6176 * 4 + live - (30 << 21)
}

impl Mtp {
    pub(in crate::resident) fn replay_delta(&mut self, rt: &mut Runtime) -> Result<()> {
        // Keep the entire first image as workspace during draft prefill.
        // Proposal IDs and saved pending state use the start of image two.
        let live = rt.cache.mutable().size();
        let record = record_bytes(live);
        ensure!(
            self.versions.len() == 3,
            "--replay-delta requires a three-image MTP verifier (got {} images; --mtp-5 and --ngram-5 are unsupported)",
            self.versions.len()
        );
        ensure!(
            rt.loan.is_none(),
            "--replay-delta must be configured before borrowing cache tails"
        );
        ensure!(
            self.versions.iter().all(|v| v.size() == live)
                && 2 * record <= plan::balance::WORK
                && plan::balance::WORK <= live,
            "--replay-delta requires three full-sized mutable verifier images"
        );
        // Short proposals and catch-up use at most the normal decode
        // workspace. Four-row replay fits both factor records below it.
        // The first image never rotates during Delta replay. Short drafts
        // and catch-up use only its prefix. Prompt prefill can still use
        // the full image before the first proposal initializes this table.
        if self.depth == 2
            && self.lookup.is_none()
            && self.stats.vocab_policy == Vocabulary::Adaptive
            && rt.weights.global.indexed_draft_head()
            && 2 * record + indexed::BYTES <= plan::balance::WORK
        {
            let table = self.versions[0].part(plan::balance::WORK - indexed::BYTES, indexed::BYTES);
            self.indexed = Some((indexed::Index::default(), table));
        }
        let cache = self.cache();
        rt.draft_space = Some(residency::DraftSpace {
            kv: cache.kv[0],
            row_bytes: cache.values.row_bytes(),
            index: cache.blocks(),
            workspace: self.versions[0].part(plan::balance::WORK, live - plan::balance::WORK),
        });
        rt.gpu.policy.delta_tails = Some(std::array::from_fn(|i| {
            let v = &mut self.versions[i + 1];
            let tail = v.part(record, live - record);
            *v = v.part(0, record);
            tail
        }));
        Ok(())
    }
}

impl Runtime {
    // KV and completed groups append past the committed cursor. All
    // destructive writes go to separate per-row images until the verdict.
    #[cfg(test)]
    pub(in crate::resident) fn verify_window(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        inputs: &[u32],
        versions: &mut [Span],
        poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        self.verify_with_sampler(pack, cursor, inputs, versions, None, poll)
    }

    pub(in crate::resident) fn verify_with_sampler(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        inputs: &[u32],
        versions: &mut [Span],
        mut sampler: Option<TargetSampler<'_>>,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        let n = inputs.len();
        let live = self.cache.mutable();
        let compact = self.gpu.policy.delta_tails.is_some();
        ensure!(
            (2..=8).contains(&n)
                && inputs.iter().all(|&id| !terminal(id))
                && self.gpu.window.is_none()
                && if compact {
                    let record = record_bytes(live.size());
                    versions.len() == 3
                        && n <= 4
                        && live.size().is_multiple_of(16)
                        && u64::from(live).is_multiple_of(16)
                        && versions
                            .iter()
                            .all(|&v| v.size() >= record && u64::from(v).is_multiple_of(16))
                        && (n <= 3 || versions[0].size() >= 2 * record)
                } else {
                    n <= versions.len() && versions.iter().all(|v| v.size() == live.size())
                }
        );
        let mut verdicts = [0u32; 8];
        let mut speculative = *cursor;
        // Finish fallible allocation before publishing a verification window.
        // Greedy verification never takes or replaces the sampled buffer.
        let prediction = if let Some(TargetSampler::Device(draw)) = &sampler {
            Prediction::DeviceDraw(*draw, &mut verdicts[..n])
        } else if sampler.is_some() {
            if self.sampled_rows.is_none() {
                self.sampled_rows = Some(gpu::HostRows::new(8 * VOCAB as usize)?);
            }
            Prediction::SampledRows
        } else {
            Prediction::Window(&mut verdicts[..n])
        };
        // The kernel sees eight pointers. Unused entries alias the first image
        // and are never dereferenced beyond the validated input count.
        let mut rows = [versions[0]; 8];
        let count = n.min(versions.len());
        rows[..count].copy_from_slice(&versions[..count]);
        if compact && n == 4 {
            // Draft scratch is idle until commit. Its first full image can
            // hold two disjoint factor records without borrowing either tail.
            let bytes = record_bytes(live.size());
            rows[0] = versions[0].part(0, bytes);
            rows[3] = versions[0].part(bytes, bytes);
        }
        if let Some(probe) = &mut self.gpu.diagnostics.verify_costs {
            probe.get_mut().begin(n);
        }
        self.gpu.window = Some((live, rows));
        let result = self.forward(
            pack,
            &mut speculative,
            (inputs, &[]),
            prediction,
            None,
            &mut poll,
        );
        self.gpu.window = None;
        if let Err(e) = result {
            self.drain_inflight()?;
            return Err(e);
        }
        if let Some(probe) = &mut self.gpu.diagnostics.verify_costs {
            probe.get_mut().finish()?;
        }
        poll()?;
        // A row is valid only if every earlier target draw matched the
        // proposed prefix. The first mismatch itself is the next anchor.
        let mut index = 0;
        let block = verify(inputs[0], &inputs[1..], n, |_| {
            let token = if let Some(TargetSampler::Host(draw)) = &mut sampler {
                let rows = self
                    .sampled_rows
                    .as_mut()
                    .context("missing sampled logits buffer")?;
                let width = if self.top20_temperature.is_some() {
                    40
                } else {
                    VOCAB as usize
                };
                let start = index * width;
                draw(
                    &mut rows.data()[start..start + width],
                    &inputs[1..1 + index],
                )
            } else {
                verdicts[index]
            };
            index += 1;
            Ok(token)
        })?;
        let keep = block.len();
        // The verdict download fenced all writes. Rotate the accepted
        // image into the live cache, returning the old image to the pool.
        if compact {
            // Last cancellation point is before this launch. Publish both
            // recurrence and convolution/index suffix in one stream operation.
            let words = live.size() / 4;
            launch!(
                &self.gpu,
                c"commit_delta",
                words.div_ceil(4 * 256),
                256,
                live,
                rows[0],
                rows[1],
                rows[2],
                rows[3],
                keep as u32,
                words as u32
            );
        } else {
            let next = std::mem::replace(&mut versions[keep - 1], live);
            self.cache.bind_mutable(next);
        }
        if let Some(heat) = &mut self.heat {
            let (host, _) = self.routing.as_mut().unwrap();
            heat.decode(&host.bytes().as_chunks::<12>().0[..40 * n], n, keep);
        }
        for &id in &inputs[..keep] {
            cursor.consume(id);
        }
        Ok(block)
    }
}

// The anchor is already delivered. Commit only consumed input rows.
// A mismatch or bonus becomes the next anchor and is still unconsumed.
pub(super) fn verify(
    anchor: u32,
    proposals: &[u32],
    budget: usize,
    mut target: impl FnMut(u32) -> Result<u32>,
) -> Result<Vec<u32>> {
    ensure!(proposals.len() <= 7 && budget != 0 && !terminal(anchor));
    let mut delivered = Vec::new();
    for (i, id) in std::iter::once(anchor)
        .chain(proposals.iter().copied())
        .take(budget)
        .enumerate()
    {
        let next = target(id)?;
        delivered.push(next);
        if terminal(next) || proposals.get(i) != Some(&next) {
            break;
        }
    }
    Ok(delivered)
}
