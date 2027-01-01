//! Request-local prompt lookup. Only offsets into the caller's committed
//! tokens are stored. An exact suffix check makes hash collisions harmless.
use super::{Cursor, Model, Runtime, Span, chat, mtp, plan};
use anyhow::{Result, ensure};
use std::time::Instant;

const SLOTS: usize = 65536;
const WIDTHS: [usize; 2] = [8, 4];
const _: () = assert!(SLOTS * WIDTHS.len() * size_of::<u32>() == plan::NGRAM_BYTES as usize);

pub(super) struct Index {
    offsets: Vec<u32>,
    indexed: usize,
}

impl Index {
    pub(super) fn new() -> Self {
        Self {
            offsets: vec![0; SLOTS * WIDTHS.len()],
            indexed: 0,
        }
    }
    pub(super) fn reset(&mut self) {
        self.offsets.fill(0);
        self.indexed = 0;
    }
    fn slot(prefix: &[u32], table: usize) -> usize {
        let hash = prefix
            .iter()
            .fold(2166136261u32, |h, id| (h ^ id).wrapping_mul(16777619));
        table * SLOTS + ((hash ^ (hash >> 16)) as usize % SLOTS)
    }
    pub(super) fn propose<'a>(
        &mut self,
        ids: &'a [u32],
        limit: usize,
        poll: impl FnMut() -> Result<()>,
    ) -> Result<&'a [u32]> {
        self.propose_below(ids, limit, chat::END, poll)
    }
    pub(super) fn propose_below<'a>(
        &mut self,
        ids: &'a [u32],
        limit: usize,
        bound: u32,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<&'a [u32]> {
        ensure!(self.indexed <= ids.len() && ids.len() <= u32::MAX as usize);
        if limit == 0 {
            return Ok(&[]);
        }
        // Index through the position before the current suffix. In a
        // rejected round the proposed tokens never enter this slice.
        for end in self.indexed..ids.len() {
            if end.is_multiple_of(4096) {
                poll()?;
            }
            for (table, width) in WIDTHS.into_iter().enumerate() {
                if end >= width {
                    let key = &ids[end - width..end];
                    self.offsets[Self::slot(key, table)] = end as u32;
                }
            }
        }
        self.indexed = ids.len();
        for (table, width) in WIDTHS.into_iter().enumerate() {
            if ids.len() < width {
                continue;
            }
            let key = &ids[ids.len() - width..];
            let end = self.offsets[Self::slot(key, table)] as usize;
            if end < width || ids[end - width..end] != *key {
                continue;
            }
            let n = ids[end..]
                .iter()
                .take(limit.min(5))
                .take_while(|&&id| id < bound)
                .count();
            if n != 0 {
                return Ok(&ids[end..end + n]);
            }
        }
        Ok(&[])
    }
}

#[derive(Default, serde::Serialize)]
pub(super) struct Stats {
    proposed: usize,
    second_proposed: usize,
    second_tested: usize,
    accepted: Vec<usize>,
    plain_steps: usize,
    verified_rows: usize,
    lookup_s: f64,
    verify_s: f64,
    pub refreshed: usize,
    pub refresh_s: f64,
}

pub(super) struct Ngram {
    index: Index,
    versions: Vec<Span>,
    schedule: mtp::RefreshSchedule,
    pub stats: Stats,
}

impl Ngram {
    pub fn load(rt: &mut Runtime, p: &plan::Placement) -> Result<Self> {
        ensure!(p.reserve.mtp_weights == 0);
        let versions = mtp::allocate_versions(rt, p)?;
        let accepted = vec![0; versions.len()];
        Ok(Self {
            index: Index::new(),
            versions,
            schedule: Default::default(),
            stats: Stats {
                accepted,
                ..Default::default()
            },
        })
    }

    pub fn begin_turn(&mut self, pos: usize) {
        self.stats = Stats {
            accepted: vec![0; self.versions.len()],
            ..Default::default()
        };
        self.schedule = mtp::RefreshSchedule::new(pos);
        self.index.reset();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn round(
        &mut self,
        rt: &mut Runtime,
        pack: &Model,
        cursor: &mut Cursor,
        ids: &[u32],
        budget: usize,
        sampler: Option<mtp::TargetSampler<'_>>,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        ensure!(cursor.pos + 1 == ids.len() && budget > 0 && budget <= rt.cache.ctx - cursor.pos);
        let anchor = ids[cursor.pos];
        ensure!(!chat::terminal(anchor));
        poll()?;
        let (uploads, s) = self.schedule.update(
            rt,
            cursor.pos,
            budget,
            self.versions.len(),
            self.stats.verified_rows,
            None,
        )?;
        self.stats.refreshed += uploads;
        self.stats.refresh_s += s;
        let start = Instant::now();
        let candidates = self
            .index
            .propose(ids, budget.min(self.versions.len()) - 1, &mut poll)?;
        let n = candidates.len() + 1;
        let mut inputs = [anchor; 6];
        inputs[1..n].copy_from_slice(candidates);
        self.stats.lookup_s += start.elapsed().as_secs_f64();
        poll()?;
        let start = Instant::now();
        let block = if n == 1 {
            self.stats.plain_steps += 1;
            let token = rt.target_step(pack, cursor, anchor, sampler)?;
            vec![token]
        } else {
            let block = rt.verify_with_sampler(
                pack,
                cursor,
                &inputs[..n],
                &mut self.versions,
                sampler,
                poll,
            )?;
            self.stats.proposed += n - 1;
            self.stats.second_proposed += usize::from(n >= 3);
            self.stats.second_tested += usize::from(n >= 3 && block.len() > 1);
            self.stats.accepted[block.len() - 1] += 1;
            block
        };
        self.stats.verify_s += start.elapsed().as_secs_f64();
        self.stats.verified_rows += n;
        Ok(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires native gfx1201 and a verified SPUD_TEST_MODEL"]
    fn ngram_commits_and_retry() -> Result<()> {
        use crate::resident::{Gpu, tests::resident_options};
        let opts = resident_options(&[
            "--ctx",
            "4096",
            "--gpu-mib",
            "12288",
            "--rdna4",
            "--fused-decode",
            "--device-routing",
            "--ngram",
        ])?;
        let mut pack = Model::open(&opts.limits.model, false)?;
        // Hide the optional group in the in-memory directory only. This
        // catches accidental dependencies on embedded draft tensors.
        pack.inventory.features.mtp = false;
        pack.inventory
            .tensors
            .retain(|t| t.role != spud_format::graph::Role::Mtp);
        let gpu = Gpu::open()?;
        let (p, threads) = plan::for_request(&pack, &opts.limits, opts.depth, None)?;
        ensure!(p.reserve.mtp_weights == 0 && p.reserve.mtp_cache == 0);
        let mut rt = Runtime::load(gpu, &pack, &p, 4096, threads)?;
        let mut lookup = Ngram::load(&mut rt, &p)?;
        // The 4-token match predicts 14,15. The window crosses a
        // completed four-token index block even if the first guess loses.
        let ids = [10, 11, 12, 13, 14, 15, 90, 10, 11, 12, 13];
        let mut cursor = Cursor::START;
        rt.chunk(&pack, &mut cursor, &ids[..10], false, None, || Ok(()))?;
        let base = rt.cache.checkpoint(cursor)?;
        lookup.begin_turn(ids.len());
        let mut polls = 0;
        let cancelled = lookup
            .round(&mut rt, &pack, &mut cursor, &ids, 3, None, || {
                polls += 1;
                ensure!(polls != 10, "cancelled verification");
                Ok(())
            })
            .unwrap_err();
        assert_eq!(cancelled.to_string(), "cancelled verification");
        assert_eq!(cursor, base.cursor);
        assert!(rt.gpu.window.is_none());
        ensure!(
            rt.cache.checkpoint(cursor)?.mutable == base.mutable,
            "cancelled state changed"
        );
        for (budget, draws) in [
            (3, &[16][..]),
            (3, &[14, 16]),
            (3, &[14, 15, 16]),
            (2, &[14, 16]),
            (1, &[16]),
            (3, &[14, chat::IM_END]),
        ] {
            let consumed = [13, 14, 15];
            cursor = rt.cache.restore(&base)?;
            let mut reference = vec![];
            for id in &consumed[..draws.len()] {
                reference.push(rt.step(&pack, &mut cursor, *id, true, None)?);
            }
            let expected = rt.cache.checkpoint(cursor)?;
            let retry = rt.step(&pack, &mut cursor, 17, true, None)?;
            cursor = rt.cache.restore(&base)?;
            lookup.begin_turn(ids.len());
            let mut pick = |logits: &mut [f32], prior: &[u32]| {
                assert_eq!(prior, &draws[..prior.len()]);
                assert!(
                    logits == reference[prior.len()],
                    "target logits changed after {} matches",
                    prior.len()
                );
                draws[prior.len()]
            };
            let actual = lookup.round(
                &mut rt,
                &pack,
                &mut cursor,
                &ids,
                budget,
                Some(mtp::TargetSampler::Host(&mut pick)),
                || Ok(()),
            )?;
            assert_eq!(actual, draws);
            assert_eq!(cursor, expected.cursor);
            ensure!(
                rt.cache.checkpoint(cursor)?.mutable == expected.mutable,
                "committed state differs for {draws:?}"
            );
            ensure!(
                rt.step(&pack, &mut cursor, 17, true, None)? == retry,
                "retry logits differ for {draws:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn exact_longest_match_limits_and_reset() -> Result<()> {
        let mut index = Index::new();
        let tokens = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 5, 6, 7, 8, 99, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        assert_eq!(index.propose(&tokens, 2, || Ok(()))?, [9, 10]);
        assert_eq!(index.propose(&tokens, 1, || Ok(()))?, [9]);
        assert!(index.propose(&tokens, 0, || Ok(()))?.is_empty());
        index.reset();
        assert!(index.propose(&[5, 6, 7, 8], 2, || Ok(()))?.is_empty());
        Ok(())
    }
    #[test]
    fn no_uncommitted_tokens_or_controls() -> Result<()> {
        let mut index = Index::new();
        let mut ids = vec![7, 8, 9, 10, 11, chat::IM_END, 7, 8, 9, 10];
        assert_eq!(index.propose(&ids, 2, || Ok(()))?, [11]);
        ids.push(42);
        assert!(index.propose(&ids, 2, || Ok(()))?.is_empty());
        index.reset();
        let repeated = [1, 1, 1, 1, 1];
        assert_eq!(index.propose(&repeated, 2, || Ok(()))?, [1]);
        Ok(())
    }
    #[test]
    fn a_hash_hit_alone_never_supplies_a_proposal() -> Result<()> {
        let mut index = Index::new();
        let ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        index.propose(&ids, 2, || Ok(()))?;
        for (table, width) in WIDTHS.into_iter().enumerate() {
            index.offsets[Index::slot(&ids[ids.len() - width..], table)] = width as u32;
        }
        assert!(index.propose(&ids, 2, || Ok(()))?.is_empty());
        Ok(())
    }

    #[test]
    fn five_stops_at_budget_and_control_ids() -> Result<()> {
        let mut index = Index::new();
        let ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4];
        assert_eq!(index.propose(&ids, 5, || Ok(()))?, [5, 6, 7, 8, 9]);
        assert_eq!(index.propose(&ids, 3, || Ok(()))?, [5, 6, 7]);
        index.reset();
        let ids = [1, 2, 3, 4, 5, 6, 7, chat::IM_END, 9, 10, 1, 2, 3, 4];
        assert_eq!(index.propose(&ids, 5, || Ok(()))?, [5, 6, 7]);
        Ok(())
    }

    #[test]
    fn cancelled_index_rebuild_is_discardable() {
        let mut index = Index::new();
        let mut calls = 0;
        assert!(
            index
                .propose(&vec![7; 10000], 2, || {
                    calls += 1;
                    ensure!(calls < 2, "cancelled");
                    Ok(())
                })
                .is_err()
        );
        index.reset();
        assert!(index.propose(&[7; 4], 2, || Ok(())).unwrap().is_empty());
    }
}
