//! Extend the adaptive ordinary draft head with IDs from this turn.
//! The target always projects the original full vocabulary.
use super::*;
use crate::resident::operators::draft_vocab::Composer;
use std::collections::BTreeSet;

// The table lives after both Delta records and before the workspace loan.
// Padding repeats the greatest ID so compact ties still choose the lower ID.
const CAPACITY: usize = 4096;
pub(super) const BYTES: usize = CAPACITY * 4;

#[derive(Default)]
pub(super) struct Index {
    pub(super) composition: Option<Box<Composer>>,
    core: Option<usize>,
    consumed: usize,
    tokens: BTreeSet<u32>,
}

impl Index {
    pub(super) fn contains(&self, id: u32) -> bool {
        self.composition
            .as_ref()
            .map_or_else(|| self.tokens.contains(&id), |c| c.contains(id))
    }

    pub(super) fn covers(&self, id: u32) -> bool {
        self.contains(id) || (self.composition.is_none() && (id as usize) < self.prefix())
    }

    fn prefix(&self) -> usize {
        self.core.unwrap_or(Shortlist::Ordinary.ranges()[0].1)
    }

    #[cfg(any(test, feature = "matrix-trial"))]
    pub(super) fn set_core(&mut self, core: Option<usize>) {
        if core != self.core {
            self.reset();
            self.core = core;
        }
    }

    pub(super) fn reset(&mut self) {
        self.consumed = 0;
        self.tokens.clear();
        if let Some(c) = &mut self.composition {
            c.reset();
        }
    }

    fn extend(&mut self, history: &[u32]) -> bool {
        if self.consumed > history.len() {
            self.reset();
        }
        let [_, tail @ ..] = Shortlist::Ordinary.ranges();
        let prefix = self.prefix();
        let before = self.tokens.len();
        if before == 0 {
            for (base, len) in tail {
                self.tokens.extend((base..base + len).map(|id| id as u32));
            }
        }
        // Prefer the most recent IDs when the initial history is very long.
        for &id in history[self.consumed..].iter().rev() {
            if self.tokens.len() == CAPACITY {
                break;
            }
            if id >= prefix as u32 && u64::from(id) < VOCAB {
                self.tokens.insert(id);
            }
        }
        self.consumed = history.len();
        self.tokens.len() != before
    }

    fn padded(&self) -> Vec<u32> {
        let mut ids: Vec<_> = self.tokens.iter().copied().collect();
        ids.resize(ids.len().next_multiple_of(4), *ids.last().unwrap());
        ids
    }

    pub(super) fn prepare(
        &mut self,
        g: &Gpu,
        history: &[u32],
        table: Span,
    ) -> Result<(usize, Span)> {
        if let Some(c) = &mut self.composition {
            if let Some(ids) = c.update(history)
                && let Err(error) = g.upload("draft.index.h2d", table, ids)
            {
                c.reset();
                return Err(error);
            }
            return Ok((c.coverage.core, table.part(0, c.rows() * 4)));
        }
        if self.extend(history)
            && let Err(error) = g.upload("draft.index.h2d", table, &self.padded())
        {
            // The previous GPU table cannot be reused after a failed upload.
            *self = Self::default();
            return Err(error);
        }
        Ok((
            self.prefix(),
            table.part(0, self.tokens.len().next_multiple_of(4) * 4),
        ))
    }
}

impl Mtp {
    // Only the isolated portable benchmark can override an Adaptive MTP-2
    // server. Preserve the normal selector for multilingual fallback.
    pub(in crate::resident) fn configure_vocabulary(&mut self, pack: &Model) -> Result<()> {
        if !cfg!(feature = "matrix-trial") {
            return Ok(());
        }
        let Ok(mode) = std::env::var("SPUD_BENCH_MTP_VOCAB") else {
            return Ok(());
        };
        if self.depth != 2
            || self.lookup.is_some()
            || self.copy.is_some()
            || self.stats.vocab_policy != Vocabulary::Adaptive
        {
            eprintln!("MTP vocab {mode} skipped: requires Adaptive MTP-2 without copy or lookup");
            return Ok(());
        }
        self.stats.unavailable = Some([0; 2]);
        let core = match mode.as_str() {
            "adaptive" => return Ok(()),
            "hybrid" | "full" => {
                let policy = if mode == "hybrid" {
                    Vocabulary::Hybrid
                } else {
                    Vocabulary::Full
                };
                self.stats.vocab_policy = policy;
                self.draft.shortlist = policy.initial();
                return Ok(());
            }
            "compose16" => 16384,
            "compose32" | "rank32" => 32768,
            "compose48" | "rank48" | "alias48" => Shortlist::Ordinary.ranges()[0].1,
            "compose64" => 65536,
            "compose92" => Shortlist::Hk.ranges()[1].0,
            _ => anyhow::bail!("Unknown draft vocabulary trial {mode}"),
        };
        let Some((index, _)) = &mut self.indexed else {
            eprintln!("MTP vocab {mode} unavailable: no indexed draft head, retaining Adaptive");
            return Ok(());
        };
        let start = Instant::now();
        let [_, tail @ ..] = Shortlist::Ordinary.ranges();
        let required = tail
            .into_iter()
            .flat_map(|(base, len)| (base..base + len).map(|id| id as u32));
        let assets = &pack.inventory.tokenizer;
        let sample = if mode.starts_with("rank") || mode == "alias48" {
            let path = std::env::var_os("SPUD_BENCH_MTP_CODE").context("missing code sample")?;
            ensure!(
                std::fs::metadata(&path)?.len() <= 1024 * 1024,
                "code sample too large"
            );
            crate::tokenizer::encode(assets, &std::fs::read_to_string(path)?)?
        } else {
            Vec::new()
        };
        let piece = |id| crate::tokenizer::piece(assets, id);
        let mut c = Composer::new(core, VOCAB as usize, CAPACITY, required, &sample, piece)?;
        if mode == "alias48" {
            c = c.with_aliases(piece)?;
        }
        eprintln!(
            "MTP vocab {mode} compiled in {:.3} ms",
            start.elapsed().as_secs_f64() * 1000.
        );
        index.composition = Some(Box::new(c));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduced_core_preserves_committed_ids_and_special_ranges() {
        let mut index = Index::default();
        index.set_core(Some(8192));
        assert!(index.extend(&[42, 8191, 8192, 49151, 65000]));
        assert_eq!(&index.padded()[..4], &[8192, 49151, 65000, 151640]);
        assert!(index.covers(8191) && index.covers(8192) && !index.covers(8193));
        assert!(index.extend(&[9999]));
        assert_eq!(&index.padded()[..2], &[9999, 151640]);
        index.set_core(None);
        assert!(index.extend(&[9999]));
        assert_eq!(index.padded()[0], 151640);
    }

    #[test]
    fn indexed_vocabulary_is_sorted_bounded_and_request_local() {
        let mut index = Index::default();
        assert!(index.extend(&[42, 49151, 49152, 127000, 49152, 248319, 248320]));
        assert!(index.contains(127000));
        assert!(!index.contains(127001));
        let ids = index.padded();
        assert_eq!(&ids[..3], &[49152, 127000, 151640]);
        assert_eq!(ids.len(), 324);
        assert!(ids.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(&ids[321..], &[248319; 3]);
        assert!(!index.extend(&[42, 49151, 49152, 127000, 49152, 248319, 248320, 49152]));
        assert!(index.extend(&[77000]));
        assert_eq!(&index.padded()[..2], &[77000, 151640]);

        let mut index = Index::default();
        let prompt = (50000..60000).collect::<Vec<_>>();
        assert!(index.extend(&prompt));
        let ids = index.padded();
        assert_eq!(ids.len(), CAPACITY);
        assert_eq!(ids[0], 60000 - (CAPACITY - 320) as u32);
        assert!(ids.contains(&59999) && ids.contains(&151640) && ids.contains(&248319));
    }
}
