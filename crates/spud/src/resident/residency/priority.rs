//! Rank logical IDs independently of the device table, slot size and wire ID.
use std::cmp::Reverse;

#[derive(Clone, Copy)]
pub(super) enum Policy {
    Prompt,
    Rolling(u64),
    Horizon(usize),
}

impl Policy {
    /// Rolling refresh credits an existing copy with one avoided transfer.
    /// A finite horizon charges one transfer for a new copy instead.
    pub(super) fn score(self, hits: u32, total: u64, selected: usize, resident: bool) -> u64 {
        if hits == 0 || selected == 0 {
            return 0;
        }
        let demand = |rows: u64| {
            u64::from(hits)
                .saturating_mul(selected as u64)
                .saturating_mul(rows)
        };
        match self {
            Self::Prompt => u64::from(hits),
            Self::Rolling(rows) => demand(rows).saturating_add(if resident { total } else { 0 }),
            Self::Horizon(rows) => {
                demand(rows as u64).saturating_sub(if resident { 0 } else { total })
            }
        }
    }
}

pub(super) fn key<T, S>(id: T, score: S) -> (Reverse<S>, T) {
    (Reverse(score), id)
}

pub(super) fn order<T: Copy + Ord, S: Ord>(ids: &mut [T], score: impl Fn(T) -> S) {
    ids.sort_unstable_by_key(|&id| key(id, score(id)));
}

// Adapt Strata's ExpertTracker in q4_elastic.cu (68d642db, MIT)
// to one placement change between prompt and decode. Keep tied slots,
// never evict a resident expert for an equally frequent host expert.
pub(in crate::resident) fn promotions(counts: &[u32], first: usize) -> Vec<(usize, usize)> {
    let mut cold = (0..first).collect::<Vec<_>>();
    let mut hot = (first..counts.len()).collect::<Vec<_>>();
    cold.sort_unstable_by_key(|&id| (counts[id], id));
    order(&mut hot, |id| counts[id]);
    cold.into_iter()
        .zip(hot)
        .take_while(|&(a, b)| counts[a] < counts[b])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_layout_and_route_width_are_independent() {
        let mut ids = [510u16, 271, 502, 1];
        order(&mut ids, |id| u32::from(id > 256));
        assert_eq!(ids, [271, 502, 510, 1]);
        let mut pairs = [(1, 3), (0, 3), (1, 1)];
        order(&mut pairs, |_| 1);
        assert_eq!(pairs, [(0, 3), (1, 1), (1, 3)]);
        assert!(promotions(&[], 0).is_empty());
        assert_eq!(Policy::Rolling(128).score(1, 100, 0, true), 0);
        assert_eq!(Policy::Horizon(5).score(2, 90, 10, false), 10);
        assert_eq!(Policy::Horizon(5).score(2, 90, 8, false), 0);
        assert_eq!(Policy::Rolling(16).score(0, 90, 10, true), 0);
    }
}
