//! Model-independent replacement policy. IDs index logical experts within
//! one layer. Slots can have any byte stride and no GPU pointers live here.
use super::priority;
use std::cell::Cell;
const EMPTY: u16 = u16::MAX;

pub(in crate::resident) struct Slots {
    heat: Vec<Cell<u32>>,
    last: Vec<u32>,
    frequency: Vec<u16>,
    epoch: u32,
    rank: Vec<u16>,
    slot: Vec<u16>,
    occupant: Vec<u16>,
    first: usize,
}
impl Slots {
    pub fn new(n: usize, first: usize, vram: usize) -> Self {
        assert!(first <= vram && vram <= n && n <= EMPTY as usize);
        let mut slot = vec![EMPTY; n];
        for (i, s) in slot[first..vram].iter_mut().enumerate() {
            *s = i as u16;
        }
        let mut occupant = Vec::with_capacity(n);
        occupant.extend(first as u16..vram as u16);
        Self {
            first,
            heat: vec![Cell::new(0); n],
            last: vec![0; n],
            frequency: vec![0; n],
            epoch: 0,
            rank: (0..n as u16).collect(),
            slot,
            occupant,
        }
    }
    pub fn first(&self) -> usize {
        self.first
    }
    pub fn resident(&self, id: usize) -> bool {
        id < self.first || self.slot[id] != EMPTY
    }
    pub fn lend(&mut self) {
        assert!(self.first + self.occupant.len() < self.slot.len());
        self.occupant.push(EMPTY);
    }
    pub fn recall(&mut self, keep: usize, mut restore: impl FnMut(usize)) {
        for i in self.occupant.drain(keep..).filter(|&id| id != EMPTY) {
            self.slot[i as usize] = EMPTY;
            restore(i as usize);
        }
    }
    pub fn replace(&mut self, id: usize, victim: usize) -> Option<usize> {
        debug_assert!(!self.resident(id));
        let old = self.occupant[victim];
        if old != EMPTY {
            self.slot[old as usize] = EMPTY;
        }
        self.slot[id] = victim as u16;
        self.occupant[victim] = id as u16;
        (old != EMPTY).then_some(old as usize)
    }
    #[cfg(feature = "matrix-trial")]
    pub fn counts(&self) -> Vec<u32> {
        self.heat.iter().map(Cell::get).collect()
    }
    pub fn hit(&self, id: usize, count: usize) {
        let h = &self.heat[id];
        h.set(
            h.get()
                .saturating_add(u32::try_from(count).unwrap_or(u32::MAX)),
        );
    }
    pub fn clear(&mut self) {
        self.last.fill(0);
        self.frequency.fill(0);
        self.epoch = 0;
        for h in &self.heat {
            h.set(0);
        }
    }

    pub fn victims(&mut self, online_top_k: Option<usize>) -> Vec<u16> {
        if self.occupant.is_empty() {
            return Vec::new();
        }
        let score = |id: u16| self.heat[id as usize].get();
        priority::order(&mut self.rank[self.first..], score);
        let key = |id| priority::key(id, score(id));
        let end = self.first + self.occupant.len();
        let cut = key(self.rank[end - 1]);

        // Each missing expert above the cut has a place below it.
        let mut victims = Vec::with_capacity(self.occupant.len());
        victims.extend(
            self.occupant
                .iter()
                .enumerate()
                .filter_map(|(i, &old)| (old == EMPTY || key(old) > cut).then_some(i as u16)),
        );
        if let Some(top_k) = online_top_k {
            // Prefer cold permanent locations for the strongest predictions.
            // Retain these replicas across prompt scratch recall. Empty loans
            // will be filled by the online policy as demand becomes known.
            victims.sort_unstable_by_key(|&v| {
                let id = self.occupant[v as usize];
                if id == EMPTY {
                    u32::MAX
                } else {
                    self.heat[id as usize].get()
                }
            });
            // Limit first-token work to two route widths per layer.
            victims.truncate(top_k.saturating_mul(2));
            victims.reverse();
        } else {
            // Without online replacement, fill all empty loans first.
            victims.sort_unstable_by_key(|&i| self.occupant[i as usize] == EMPTY);
        }
        victims
    }
    /// A separate read-through pool owns all online updates. Fill idle host
    /// policy slots before evicting any resident. Keep the same copy budget
    /// and prefer the coldest occupants once the empty prefix is exhausted.
    #[cfg(feature = "matrix-trial")]
    pub fn seed_empty(&mut self, top: usize) -> Vec<u16> {
        let mut victims = self.victims(Some(usize::MAX));
        let empty = victims
            .iter()
            .take_while(|&&i| self.occupant[i as usize] == EMPTY)
            .count();
        victims.rotate_left(empty);
        victims.split_off(victims.len().saturating_sub(top.saturating_mul(2)))
    }
    pub fn hot_miss(&self, j: usize) -> Option<usize> {
        let id = self.rank[j] as usize;
        (!self.resident(id) && self.heat[id].get() > 0).then_some(id)
    }
    /// Admit one miss from a committed row. Busy layers rotate their
    /// transfers. Age frequencies so a change in topic can displace a
    /// previously hot expert. Prompt heat only breaks decode ties.
    pub fn frequent(&mut self, ids: &[u32], step: u32) -> Option<(usize, usize, Option<usize>)> {
        let epoch = step / 256;
        if epoch != self.epoch {
            for f in &mut self.frequency {
                *f >>= 1;
            }
            self.epoch = epoch;
        }
        let mut misses = 0;
        let mut best = None;
        for &raw in ids {
            let id = raw as usize;
            self.frequency[id] = self.frequency[id].saturating_add(1);
            self.last[id] = step;
            if self.resident(id) {
                continue;
            }
            misses += 1;
            let key = (self.frequency[id], self.heat[id].get(), id);
            if best.is_none_or(|b| key > b) {
                best = Some(key);
            }
        }
        let (count, heat, id) = best?;
        if count < 2 && heat == 0 {
            return None;
        }
        let (victim, &old) = self.occupant.iter().enumerate().min_by_key(|&(_, &x)| {
            if x == EMPTY {
                (false, 0, 0, 0)
            } else {
                let j = x as usize;
                (true, self.frequency[j], self.last[j], self.heat[j].get())
            }
        })?;
        if old != EMPTY {
            let j = old as usize;
            if self.last[j] >= step
                || (self.last[j] > 0
                    && (count <= self.frequency[j].saturating_add(1)
                        || misses > 2 && !step.is_multiple_of(4)))
            {
                return None;
            }
        }
        Some((id, victim, (old != EMPTY).then_some(old as usize)))
    }
    pub fn promotion(&mut self, ids: &[u32], step: u32) -> Option<(usize, usize, Option<usize>)> {
        let mut candidate = None;
        let mut seen = None;
        let mut misses = 0;
        for &id in ids {
            let i = id as usize;
            let last = self.last[i];
            if i >= self.first && self.slot[i] == EMPTY {
                misses += 1;
                if last > 0 && step.saturating_sub(last) <= 8 {
                    candidate = Some(i);
                }
                let count = self.heat[i].get();
                if count > 0 && seen.is_none_or(|(peak, _)| count > peak) {
                    seen = Some((count, i));
                }
            }
            self.last[i] = step;
        }
        let id = candidate.or(seen.map(|(_, i)| i))?;
        let (v, &old) = self.occupant.iter().enumerate().min_by_key(|&(_, &x)| {
            if x == EMPTY {
                (0, 0)
            } else {
                (self.last[x as usize], self.heat[x as usize].get())
            }
        })?;
        // A prompt hit is enough for a slot untouched during this decode.
        // Replacing a live entry needs a repeated miss. Rotate busy layers
        // to bound simultaneous copies after the initial fill.
        if old != EMPTY {
            let used = self.last[old as usize];
            if used >= step
                || used > 0 && (candidate.is_none() || misses > 2 && !step.is_multiple_of(8))
            {
                return None;
            }
        }

        Some((id, v, (old != EMPTY).then_some(old as usize)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(feature = "matrix-trial")]
    fn seed_borrows_before_evicting_and_respects_copy_budget() {
        let mut s = Slots::new(12, 0, 4);
        s.lend();
        s.lend();
        for i in 0..12 {
            s.hit(i, i + 1);
        }
        let mut first = s.seed_empty(1);
        assert_eq!(first.len(), 2);
        assert!(first.drain(..).all(|v| v >= 4));
        let mut next = s.seed_empty(2);
        assert_eq!(next.len(), 4);
        assert!(next.pop().unwrap() >= 4 && next.pop().unwrap() >= 4);
        assert_eq!(next.pop(), Some(0));
        assert_eq!(next.pop(), Some(1));
        assert!(s.seed_empty(0).is_empty());
    }
    #[test]
    fn frequent_preserves_hot_slots_and_ages_per_request() {
        for n in [256, 512] {
            let mut s = Slots::new(n, 0, 2);
            for step in 1..10 {
                assert!(s.frequent(&[0], step).is_none());
            }
            assert!(s.frequent(&[3], 10).is_none());
            let (id, v, old) = s.frequent(&[3], 11).unwrap();
            assert_eq!((id, old), (3, Some(1)));
            s.replace(id, v);
            s.frequent(&[0], 256);
            assert_eq!(s.frequency[0], 5);
            assert!(s.frequent(&[2], 257).is_none());
            assert!(s.frequent(&[2], 258).is_none());
            assert_eq!(s.frequent(&[2], 259), Some((2, v, Some(3))));
            s.clear();
            assert!(s.frequent(&[2], 1).is_none());
            s.lend();
            assert_eq!(s.frequent(&[2], 2), Some((2, 2, None)));
        }
    }
    #[test]
    fn bounded_seed_and_cold_admission_are_shape_independent() {
        for n in [32, 256, 512] {
            let mut map = Slots::new(n, 1, 3);
            map.lend();
            map.lend();
            map.hit(1, 2);
            map.hit(2, 1);
            map.hit(n - 2, 7);
            map.hit(n - 1, 9);
            let mut warm = map.victims(Some(1));
            warm.sort_unstable();
            assert_eq!(warm, [2, 3]);
            assert_eq!(map.hot_miss(1), Some(n - 1));
            map.replace(n - 1, 2);
            assert_eq!(map.victims(Some(3)), [3]);
            let routes = [3, 4, 5];
            assert_eq!(map.promotion(&routes, 1), None);
            // Don't wait for a rotation to use the empty slot.
            let (id, victim, old) = map.promotion(&routes, 2).unwrap();
            assert_eq!((victim, old), (3, None));
            map.replace(id, victim);
            assert!(map.victims(Some(2)).iter().all(|&v| v == 3));
            map.recall(2, |_| {});
            assert!(map.resident(1) && map.resident(2));
            assert!(!map.resident(n - 1) && !map.resident(id));
            assert_eq!(map.promotion(&[1, 2], 3), None);
            assert_eq!(map.promotion(&routes, 4), None);
            assert!(map.promotion(&routes, 8).is_some());
        }
    }

    #[test]
    fn cold_slots_accept_the_most_frequent_prompt_miss() {
        let mut map = Slots::new(16, 0, 2);
        map.hit(6, 1);
        map.hit(7, 3);
        map.hit(8, 2);
        let (id, v, _) = map.promotion(&[6, 7, 1], 1).unwrap();
        assert_eq!(id, 7);
        map.replace(id, v);
        assert!(map.promotion(&[7, 1, 8], 2).is_none());
        assert!(map.promotion(&[7, 1, 8], 3).is_none());
        assert!(map.promotion(&[7, 8], 4).is_some());
    }

    #[test]
    fn bounded_preload_survives_loan_recall() {
        let mut map = Slots::new(32, 0, 4);
        map.lend();
        for i in 16..22 {
            map.hit(i, i);
        }
        let mut victims = map.victims(Some(1));
        assert_eq!(victims.len(), 2);
        for j in 0..2 {
            let id = map.hot_miss(j).unwrap();
            map.replace(id, victims.pop().unwrap() as usize);
        }
        map.recall(4, |_| panic!("cold loan should be empty"));
        assert!(map.resident(21) && map.resident(20) && !map.resident(19));
    }

    #[test]
    fn hot_ids_survive_rotation_and_recall() {
        for n in [256, 512] {
            let mut map = Slots::new(n, 1, 3);
            map.lend();
            map.hit(n - 1, 12);
            map.hit(1, 8);
            map.hit(n - 2, 7);
            let mut victims = map.victims(None);
            let mut installs = 0;
            for j in 1..4 {
                if let Some(id) = map.hot_miss(j) {
                    map.replace(id, victims.pop().unwrap() as usize);
                    installs += 1;
                }
            }
            assert_eq!(installs, 2);
            assert!(
                map.resident(0) && map.resident(1) && map.resident(n - 1) && map.resident(n - 2)
            );
            assert!(!map.resident(2));
            let mut recalled = vec![];
            map.recall(2, |id| recalled.push(id));
            assert_eq!(recalled, [n - 1]);
            assert!(!map.resident(n - 1));
            assert!(map.promotion(&[2, 1], 1).is_none());
            let (new, slot, old) = map.promotion(&[2, 1], 2).unwrap();
            assert_eq!((new, old), (2, Some(n - 2)));
            assert_eq!(map.replace(new, slot), old);
            assert!(map.resident(2) && !map.resident(n - 2));
            map.clear();
            assert!(map.promotion(&[3], 1).is_none());
        }
    }
}
