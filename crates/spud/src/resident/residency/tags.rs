//! Carry only finished read-through copies into a refresh of the same turn.
//! The slot number is transient. Decode through the old inverse mapping and
//! encode with the new map. Never carry a numeric tag across a permutation.
use super::*;
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Tags {
    records: HashMap<(usize, u64), (u8, u32)>,
}

impl Tags {
    pub(super) fn capture(loan: &Loan, offset: usize) -> Result<Self> {
        let mut saved = Self::default();
        if loan.pending.is_some() || loan.paced.is_some() || loan.views.len() != LAYERS {
            return Ok(saved);
        }
        let meta = loan.scratch.part(WORK, META);
        let mut bytes = 0;
        for (layer, view) in loan.views.iter().enumerate() {
            ensure!(u64::from(view.slots) == u64::from(meta) + (layer * EXPERTS) as u64);
            if let Some(table) = view.window_cache {
                ensure!(
                    u64::from(table) == u64::from(meta) + (offset + bytes) as u64
                        && table.size().is_multiple_of(16)
                        && table.size() <= 64 * 16
                );
                bytes += table.size();
            }
        }
        if bytes == 0 {
            return Ok(saved);
        }
        // Two batched downloads, independent of layer count. Previous compute
        // has finished before the host is allowed to inspect either buffer.
        let mut map = vec![0u8; N];
        let mut tags = vec![0u64; bytes / 8];
        meta.part(0, N).read(&mut map)?;
        meta.part(offset, bytes).read(&mut tags)?;
        let mut start = 0;
        for (layer, view) in loan.views.iter().enumerate() {
            let Some(table) = view.window_cache else {
                continue;
            };
            let mut inverse = [0u8; EXPERTS];
            for (id, &slot) in map[layer * EXPERTS..][..EXPERTS].iter().enumerate() {
                inverse[slot as usize] = id as u8;
            }
            let end = start + table.size() / 8;
            for pair in tags[start..end].as_chunks::<2>().0 {
                let key = pair[1] as u32;
                if key == u32::MAX {
                    continue;
                }
                ensure!(
                    (view.first..EXPERTS).contains(&(key as usize)),
                    "invalid cache key"
                );
                let id = inverse[key as usize];
                saved
                    .records
                    .insert((layer, pair[0]), (id, (pair[1] >> 32) as u32));
            }
            start = end;
        }
        Ok(saved)
    }

    // Permute only the addresses in the new read-through set, within the
    // same byte class. Keep each layer's quota and most recent hits. Never
    // exchange a ranked replica, an unreserved address, or a live KV page.
    pub(super) fn assign(&self, widths: &[usize], entries: &mut [Vec<u64>]) {
        let mut free = std::collections::BTreeMap::<usize, Vec<u64>>::new();
        for (&size, ways) in widths.iter().zip(entries.iter()) {
            free.entry(size)
                .or_default()
                .extend(ways.iter().step_by(2).copied());
        }
        let mut owners = HashMap::new();
        for (&(layer, addr), &(_, age)) in &self.records {
            owners.insert(addr, (layer, age));
        }
        let mut used = vec![0; entries.len()];
        for (&size, slots) in &mut free {
            slots.sort_unstable_by_key(|a| owners.get(a).map_or(u32::MAX, |&(_, age)| age));
            slots.retain(|&addr| {
                if let Some(&(layer, _)) = owners.get(&addr)
                    && widths[layer] == size
                    && used[layer] < entries[layer].len()
                {
                    entries[layer][used[layer]] = addr;
                    used[layer] += 2;
                    return false;
                }
                true
            });
        }
        for (i, ways) in entries.iter_mut().enumerate() {
            let pool = free.get_mut(&widths[i]).unwrap();
            for addr in ways[used[i]..].iter_mut().step_by(2) {
                *addr = pool.pop().unwrap();
            }
        }
    }

    // A new reservation must offer the identical base in the same layer.
    // Treat any promoted or displaced stripe as empty, without copying it.
    pub(super) fn restore(
        &self,
        layer: usize,
        first: usize,
        map: &[u8],
        entries: &mut [u64],
    ) -> u64 {
        let mut kept = 0;
        for pair in entries.as_chunks_mut::<2>().0 {
            if let Some(&(id, age)) = self.records.get(&(layer, pair[0])) {
                let key = map[id as usize];
                if key as usize >= first {
                    pair[1] = u64::from(key) | (u64::from(age) << 32);
                    kept += 1;
                }
            }
        }
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_exchange_same_class_and_keep_youngest() {
        let saved = Tags {
            records: HashMap::from([
                ((0, 64), (1, 7)),
                ((0, 128), (2, 1)),
                ((1, 256), (0, 1)),
                ((2, 512), (1, 1)),
            ]),
        };
        let mut ways = vec![vec![64, u64::MAX], vec![128, u64::MAX], vec![256, u64::MAX]];
        saved.assign(&[32, 32, 16], &mut ways);
        assert_eq!(
            ways.iter().map(|v| v[0]).collect::<Vec<_>>(),
            [128, 64, 256]
        );
    }

    #[test]
    fn tag_reuse_requires_original_layer_address_and_mapped_status() {
        let saved = Tags {
            records: HashMap::from([((1, 64), (1, 7)), ((1, 128), (2, 12)), ((0, 256), (3, 1))]),
        };
        let mut entries = [64, u64::MAX, 128, u64::MAX, 256, u64::MAX, 512, u64::MAX];
        assert_eq!(saved.restore(1, 2, &[2, 3, 0, 1], &mut entries), 1);
        assert_eq!(
            entries,
            [
                64,
                (7 << 32) | 3,
                128,
                u64::MAX,
                256,
                u64::MAX,
                512,
                u64::MAX
            ]
        );
    }
}
