//! Select rows for the draft head only. Target verification always scores
//! the full vocabulary and both chained proposals use the same head.
use super::{Mtp, Shortlist, Stats, chat};
use Shortlist::{Hk, Hybrid, Ordinary};

#[derive(clap::Args)]
#[group(multiple = false)]
pub struct VocabArgs {
    /// Restrict draft scoring to the original 49,472-token subset.
    #[arg(long, requires = "mtp")]
    mtp_shortlist: bool,
    /// Follow output coverage with the original, HK or full vocabulary.
    #[arg(long, requires = "mtp")]
    mtp_adaptive_vocab: bool,
    /// Explicit draft policy. The default is full scoring.
    #[arg(long, value_enum, requires = "mtp")]
    mtp_vocab: Option<Vocabulary>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Vocabulary {
    #[default]
    Full,
    Shortlist,
    Hk,
    Hybrid,
    Adaptive,
    AdaptiveTwo,
}

impl VocabArgs {
    pub fn policy(&self) -> Vocabulary {
        if self.mtp_adaptive_vocab {
            Vocabulary::Adaptive
        } else if self.mtp_shortlist {
            Vocabulary::Shortlist
        } else {
            self.mtp_vocab.unwrap_or_default()
        }
    }
}

impl Vocabulary {
    pub(super) fn initial(self) -> Option<Shortlist> {
        match self {
            Self::Full => None,
            Self::Hk => Some(Hk),
            Self::Hybrid => Some(Hybrid),
            _ => Some(Ordinary),
        }
    }
}

impl Mtp {
    pub(in crate::resident) fn observe(&mut self, id: u32) {
        let indexed = !Ordinary.contains(id)
            && self
                .indexed
                .as_ref()
                .is_some_and(|(index, _)| index.contains(id));
        self.stats.observe_coverage(id, indexed);
    }
}

impl Stats {
    pub(super) fn new(policy: Vocabulary) -> Self {
        Self {
            vocab_policy: policy,
            // Preserve the original boolean for the two fixed controls.
            shortlist: match policy {
                Vocabulary::Full => Some(false),
                Vocabulary::Shortlist => Some(true),
                _ => None,
            },
            ..Self::default()
        }
    }

    // Only target-confirmed output from this request, including the first
    // sample. Never include the prompt, a rejected draft or a discarded suffix.
    #[cfg(test)]
    fn observe(&mut self, id: u32) {
        self.observe_coverage(id, false);
    }

    fn observe_coverage(&mut self, id: u32, indexed: bool) {
        if chat::terminal(id) {
            return;
        }
        let ordinary = !Ordinary.contains(id);
        let hk = !Hk.contains(id);
        self.observed_tokens += 1;
        self.outside_shortlist += usize::from(ordinary);
        self.outside_hk += usize::from(hk);
        self.outside_hybrid += usize::from(!Hybrid.contains(id));
        if matches!(id, chat::THINK_END | chat::CALL_END) {
            self.recent_misses = [0; 2];
        } else {
            // A known identifier outside both lists can already be
            // scored by the indexed head. Keep the static coverage
            // counters and evidence favouring the HK list unchanged.
            let miss = ordinary && !(indexed && hk);
            for (mask, miss) in self.recent_misses.iter_mut().zip([miss, hk]) {
                *mask = (*mask << 1) | u16::from(miss);
            }
        }
    }

    fn select(&self, previous: Option<Shortlist>) -> Option<Shortlist> {
        let [ordinary, hk] = self.recent_misses.map(u16::count_ones);
        match self.vocab_policy {
            Vocabulary::AdaptiveTwo => match ordinary {
                0 => Some(Ordinary),
                1 => previous,
                _ => None,
            },
            Vocabulary::Adaptive => {
                // Use full scoring when both compact lists miss frequently.
                // A two-ID lead or a clean ordinary window avoids chattering.
                let best = ordinary.min(hk);
                if best >= 3 || (previous.is_none() && best >= 2) {
                    None
                } else if ordinary >= hk + 2 {
                    Some(Hk)
                } else if hk >= ordinary + 2 || ordinary == 0 {
                    Some(Ordinary)
                } else {
                    previous.or(Some(if hk < ordinary { Hk } else { Ordinary }))
                }
            }
            fixed => fixed.initial(),
        }
    }

    pub(super) fn choose(
        &mut self,
        previous: Option<Shortlist>,
        steps: usize,
    ) -> Option<Shortlist> {
        let selected = self.select(previous);
        if self.draft_steps > 0 && previous != selected {
            self.vocab_switches += 1;
        }
        self.record_steps(selected, steps);
        selected
    }

    pub(super) fn record_steps(&mut self, selected: Option<Shortlist>, steps: usize) {
        self.draft_steps += steps;
        match selected {
            Some(Ordinary) => self.shortlist_steps += steps,
            Some(Hk) => self.hk_steps += steps,
            Some(Hybrid) => self.hybrid_steps += steps,
            None => self.full_steps += steps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_hits_avoid_full_scoring_without_masking_hk_evidence() {
        let mut s = Stats::new(Vocabulary::Adaptive);
        for _ in 0..4 {
            s.observe_coverage(140755, true);
        }
        assert_eq!(s.choose(Some(Ordinary), 2), Some(Ordinary));
        assert_eq!((s.outside_shortlist, s.outside_hk), (4, 4));
        for _ in 0..16 {
            s.observe(310);
        }
        s.observe_coverage(101590, true);
        s.observe_coverage(110631, true);
        assert_eq!(s.choose(Some(Ordinary), 2), Some(Hk));
        for _ in 0..3 {
            s.observe(140755);
        }
        assert_eq!(s.choose(Some(Hk), 2), None);
    }

    #[test]
    fn mixed_output_switches_between_windows() {
        let mut s = Stats::new(Vocabulary::Adaptive);
        s.observe(101590); // 香港
        assert_eq!(s.choose(Some(Ordinary), 2), Some(Ordinary));
        s.observe(3709); // ，
        s.observe(110631); // 會議
        assert_eq!(s.choose(Some(Ordinary), 2), Some(Hk));
        for _ in 0..3 {
            s.observe(140755); // 電郵 is outside both compact lists.
        }
        assert_eq!(s.choose(Some(Hk), 1), None);
        for _ in 0..16 {
            s.observe(310);
        }
        assert_eq!(s.choose(None, 2), Some(Ordinary));
        assert_eq!((s.full_steps, s.shortlist_steps, s.hk_steps), (1, 4, 2));
        assert_eq!(
            (s.outside_shortlist, s.outside_hk, s.outside_hybrid),
            (5, 3, 0)
        );
        assert_eq!(s.vocab_switches, 3);
    }

    #[test]
    fn boundaries_and_isolated_rare_ids() {
        for boundary in [chat::THINK_END, chat::CALL_END] {
            let mut s = Stats::new(Vocabulary::Adaptive);
            s.observe(101590);
            for _ in 0..15 {
                s.observe(310);
            }
            s.observe(101590);
            assert_eq!(s.choose(Some(Ordinary), 1), Some(Ordinary));
            s.observe(110631);
            assert_eq!(s.choose(Some(Ordinary), 1), Some(Hk));
            s.observe(boundary);
            assert_eq!(s.choose(Some(Hk), 1), Some(Ordinary));
            let n = s.observed_tokens;
            s.observe(chat::IM_END);
            assert_eq!(s.observed_tokens, n);
            assert_eq!(Stats::new(s.vocab_policy).observed_tokens, 0);
        }
    }

    #[test]
    fn two_way_control_never_uses_hk() {
        let mut s = Stats::new(Vocabulary::AdaptiveTwo);
        s.observe(101590);
        s.observe(110631);
        assert_eq!(s.choose(Some(Ordinary), 2), None);
        for _ in 0..15 {
            s.observe(310);
        }
        assert_eq!(s.choose(None, 1), None);
        s.observe(310);
        assert_eq!(s.choose(None, 2), Some(Ordinary));
    }

    #[test]
    fn fixed_modes_never_switch() {
        for mode in [
            Vocabulary::Shortlist,
            Vocabulary::Full,
            Vocabulary::Hk,
            Vocabulary::Hybrid,
        ] {
            let mut s = Stats::new(mode);
            for id in [101590, 110631, chat::THINK_END, 310] {
                s.observe(id);
                assert_eq!(s.choose(mode.initial(), 2), mode.initial());
            }
            assert_eq!(s.vocab_switches, 0);
            assert_eq!(
                s.shortlist_steps + s.hk_steps + s.hybrid_steps + s.full_steps,
                8
            );
        }
    }
}
