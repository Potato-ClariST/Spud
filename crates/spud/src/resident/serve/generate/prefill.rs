use super::*;
use crate::resident::PrefillPlacement;
pub(super) struct Prefill {
    pub placement: ShortPlacement,
    pub groups: [usize; 3],
    pub last_progress: Instant,
    pub inline: bool,
}
impl Worker {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_turn(
        &mut self,
        ids: &[u32],
        cursor: &mut Cursor,
        reply: &Reply,
        previous: &mut residency::CacheSlots,
        auxiliary: bool,
        promote_short: bool,
        seeded: bool,
        prefill_start: Instant,
        check: &mut impl FnMut(hip::Readings) -> Result<hip::Readings>,
    ) -> Result<Prefill> {
        let mut loan = if cursor.pos == 0 && !auxiliary {
            self.rt.prefill_loan(ids.len())?
        } else {
            None
        };
        if loan.is_some() {
            // Former elastic slots can overlap the temporary compact views.
            previous.clear();
        }
        let result = self.run_tiles(
            ids,
            &mut loan,
            cursor,
            reply,
            previous,
            auxiliary,
            promote_short,
            seeded,
            prefill_start,
            check,
        );
        if let Some((_, saved)) = loan {
            let cleanup = self
                .rt
                .end_prompt_loan(saved, result.is_ok().then_some(cursor.pos));
            if let Err(err) = cleanup {
                return Err(match result {
                    Err(primary) => recovery_error(primary, err),
                    Ok(_) => err,
                });
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tiles(
        &mut self,
        ids: &[u32],
        loan: &mut Option<(usize, crate::resident::prompt_loan::Saved)>,
        cursor: &mut Cursor,
        reply: &Reply,
        previous: &mut residency::CacheSlots,
        auxiliary: bool,
        promote_short: bool,
        seeded: bool,
        prefill_start: Instant,
        check: &mut impl FnMut(hip::Readings) -> Result<hip::Readings>,
    ) -> Result<Prefill> {
        let n = ids.len();
        let cached = cursor.pos;
        // Leave the last prompt token to the ordinary prediction step so
        // the retry checkpoint always represents exactly n-1 consumed IDs.
        let mut last_progress = prefill_start;
        let storage = if cached == 0 && !auxiliary {
            self.rt.prefill_storage(n)
        } else {
            None
        };
        // A single CPU-grouped tile can place its experts before using them.
        // This avoids uploading the same weights again for decode.
        let inline = promote_short && !seeded && n <= 128 && !self.rt.gpu.policy.compact_routing;
        // The first tile can leave exact replicas in the unused cache suffix.
        // Keep all copies private until the whole tile and draft have succeeded.
        let mut placement = ShortPlacement::default();
        if inline && !auxiliary && cached == 0 {
            placement.copies = residency::InlineCopies::new(&self.rt, n, previous)?;
        }
        // Device grouping uses the existing permutation throughout the tile.
        // Restrict it to read-only reuse, outside any temporary prompt pool.
        let mut prior = if !auxiliary
            && cached == 0
            && n > 128
            && !previous.is_empty()
            && storage.is_none()
            && self.rt.gpu.policy.gpu_prompt_groups
        {
            residency::InlineCopies::new(&self.rt, n, previous)?
        } else {
            None
        };
        let mut groups = [0usize; 3];
        let width = storage.as_ref().map_or(1, reuse::Group::width);
        while cursor.pos < n - 1 {
            let before = cursor.pos;
            // Stop lookahead at the boundary too. Subsequent PLE reads
            // must use the restored tile size and full-stride KV banks.
            if let Some((_, saved)) = loan.take_if(|(end, _)| *end == before) {
                self.rt.end_prompt_loan(saved, Some(before))?;
            }
            let end = loan.as_ref().map_or(n - 1, |(end, _)| *end);
            let remaining = &ids[before..end];
            let current = if before == 0
                && self.rt.gpu.policy.reuse_prefill == Some(reuse::Schedule::FirstPair)
            {
                width.min(2)
            } else {
                width
            };
            // The first tile waits for its page reads, later ones overlap the
            // GPU. Start with the short tile, the number of tiles is the same.
            let short = remaining.len() % self.rt.tile;
            let first = if before == 0
                && width == 1
                && self.rt.gpu.policy.prompt16
                && remaining.len() > self.rt.tile
                && short >= 128
            {
                short
            } else {
                reuse::lookahead(remaining.len(), self.rt.tile, current)
            };
            let (tile, suffix) = remaining.split_at(first);
            let ahead = &suffix[..reuse::lookahead(suffix.len(), self.rt.tile, width)];
            let mut polls = 0;
            let poll = || {
                ensure!(!reply.closed(), "client disconnected");
                polls += 1;
                if tile.len() >= 128 && polls % 10 == 0 {
                    check(hip::readings()?)?;
                }
                Ok(())
            };
            if let Some(probe) = &mut self.rt.gpu.diagnostics.prefill_costs {
                probe.get_mut().begin(tile.len());
            }
            if let Some(group) = &storage
                && tile.len() > self.rt.tile
            {
                // The group overwrites borrowed expert copies in the KV suffix.
                previous.clear();
                let streams = self
                    .rt
                    .prefill_group(&self.pack, cursor, group, tile, ahead, poll)?;
                groups[streams.len() - 2] += 1;
                if let Some(draft) = &mut self.draft {
                    for (j, (tokens, rows)) in tile.chunks(self.rt.tile).zip(streams).enumerate() {
                        let pos = before + j * self.rt.tile;
                        draft.prefill_rows(&mut self.rt, pos, tokens, rows, || {
                            ensure!(!reply.closed(), "client disconnected");
                            Ok(())
                        })?;
                    }
                }
            } else {
                let early = if inline {
                    PrefillPlacement::Promote(&mut placement, &mut self.moving)
                } else if tile.len() >= 128
                    && let Some(plan) = prior.as_deref_mut()
                {
                    PrefillPlacement::Reuse(plan)
                } else {
                    PrefillPlacement::Standard
                };
                self.rt.forward(
                    &self.pack,
                    cursor,
                    (tile, ahead),
                    Prediction::Prefill(early),
                    None,
                    poll,
                )?;
                if let Some(draft) = &mut self.draft {
                    draft.prefill(&mut self.rt, before, tile, || {
                        ensure!(!reply.closed(), "client disconnected");
                        Ok(())
                    })?;
                }
                #[cfg(feature = "dflash-eval")]
                if let Some(flash) = &mut self.flash
                    && before + tile.len() > n.saturating_sub(crate::resident::dflash::HISTORY + 1)
                {
                    flash.prefill(&self.rt, before, tile.len(), || {
                        ensure!(!reply.closed(), "client disconnected");
                        Ok(())
                    })?;
                }
            }
            if let Some(probe) = &mut self.rt.gpu.diagnostics.prefill_costs {
                probe.get_mut().finish()?;
            }
            if last_progress.elapsed().as_millis() >= 200 {
                last_progress = Instant::now();
                reply.progress(
                    cursor.pos - cached,
                    prefill_start.elapsed().as_secs_f64(),
                    0,
                    0.,
                );
            }
            if before / 128 != cursor.pos / 128 {
                check(hip::readings()?)?;
            }
        }
        ensure!(!reply.closed(), "client disconnected");

        if let Some(copies) = placement.copies.take()
            && !copies.ready.is_empty()
        {
            ensure!(previous.is_empty());
            *previous = copies.ready;
        }
        Ok(Prefill {
            placement,
            groups,
            last_progress,
            inline,
        })
    }
}

pub(in crate::resident::serve) fn misses(hist: &[usize; 9]) -> usize {
    hist.iter().enumerate().map(|(i, n)| i * n).sum()
}
// The 192-token control did not repay bidirectional swaps. Reserve them
// for substantial replies with enough prompt routes to rank experts.
pub(in crate::resident::serve) fn short_promotion(prompt: usize, limit: usize) -> bool {
    (32..1024).contains(&prompt) && limit >= 256
}
