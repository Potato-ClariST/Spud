//! Logical heat is reusable. Physical addresses, tensor strides and tier
//! boundaries belong to this load only. Keep both tiers in source order
//! to coalesce neighbouring experts and avoid a post-load swap pass.
use anyhow::{Result, ensure};
use spud_format::ExpertId;
use std::ops::Range;

pub(crate) struct Order {
    pub slots: Vec<ExpertId>,
    source: Vec<usize>,
    first: usize,
}

impl Order {
    pub fn new(hits: &[u32], first: usize) -> Result<Self> {
        ensure!(first <= hits.len() && hits.len() <= ExpertId::MAX as usize + 1);
        let mut source: Vec<_> = (0..hits.len()).collect();
        source.sort_unstable_by_key(|&id| (std::cmp::Reverse(hits[id]), id));
        source[..first].sort_unstable();
        source[first..].sort_unstable();
        let mut slots = vec![0; hits.len()];
        for (slot, &id) in source.iter().enumerate() {
            slots[id] = slot as ExpertId;
        }
        Ok(Self {
            slots,
            source,
            first,
        })
    }

    pub fn replacements(&self) -> usize {
        self.source[..self.first]
            .iter()
            .filter(|&&id| id >= self.first)
            .count()
    }

    // Return byte ranges relative to the tensor. Compute the real stride
    // independently for each projection, even on a mixed-encoding layer.
    pub fn spans(&self, bytes: usize, device: bool) -> Result<Vec<Range<usize>>> {
        ensure!(!self.source.is_empty() && bytes > 0 && bytes.is_multiple_of(self.source.len()));
        let stride = bytes / self.source.len();
        let (front, tail) = self.source.split_at(self.first);
        let mut runs: Vec<Range<usize>> = Vec::new();
        for &id in if device { front } else { tail } {
            let start = id * stride;
            if let Some(last) = runs.last_mut()
                && last.end == start
            {
                last.end += stride;
            } else {
                runs.push(start..start + stride);
            }
        }
        Ok(runs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_reads_preserve_logical_triples_under_replanning() -> Result<()> {
        for n in [1, 7, 256, 512] {
            let hits: Vec<_> = (0..n).map(|i| (i * 257 % 23) as u32).collect();
            for first in [0, 1, n / 3, n - 1, n] {
                let order = Order::new(&hits, first)?;
                for stride in [3, 17, 38] {
                    let data: Vec<_> = (0..n * stride).collect();
                    let mut loaded = vec![];
                    for device in [true, false] {
                        let spans = order.spans(data.len(), device)?;
                        assert!(spans.windows(2).all(|p| p[0].end < p[1].start));
                        for span in spans {
                            loaded.extend_from_slice(&data[span]);
                        }
                        assert_eq!(loaded.len(), if device { first } else { n } * stride);
                    }
                    for (id, &slot) in order.slots.iter().enumerate() {
                        let offset = slot as usize * stride;
                        assert_eq!(
                            &loaded[offset..offset + stride],
                            &data[id * stride..(id + 1) * stride]
                        );
                    }
                }
                let mut top = hits.clone();
                top.sort_unstable_by(|a, b| b.cmp(a));
                assert_eq!(
                    order.source[..first].iter().map(|&i| hits[i]).sum::<u32>(),
                    top[..first].iter().sum::<u32>()
                );
            }
        }
        assert!(Order::new(&[1], 2).is_err());
        assert!(Order::new(&[2, 3], 1)?.spans(3, true).is_err());
        assert_eq!(Order::new(&[7; 12], 5)?.replacements(), 0);
        Ok(())
    }
}
