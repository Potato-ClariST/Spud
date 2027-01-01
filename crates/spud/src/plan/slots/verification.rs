//! Partition idle native-sized spans between ranked and read-through copies.
//! A class is the exact packed byte count of all operands. No layout conversion.
//! The consumer picks a decoder separately and only offers supported shapes.
use std::collections::{BTreeMap, BinaryHeap};

#[derive(Clone, Copy)]
pub(crate) struct Layer {
    pub bytes: usize,
    pub mapped: usize,
    // Uncovered selections after the highest ranked candidates, in fixed point.
    pub pressure: u32,
}

/// The number of slots per mapped expert is a measure of how much room we
/// can spare for churn. Preserve the bulk of the budget for proven demand.
/// Each additional way has diminishing value. Prefer layers with more residual
/// demand, and leave room for a subsequent tier of free, draft-only slots.
pub(crate) fn distribute(sizes: &[usize], layers: &[Layer], ranks: usize) -> Vec<Option<usize>> {
    let mut result = vec![None; sizes.len()];
    let mut pools = BTreeMap::<usize, Vec<usize>>::new();
    for (slot, &size) in sizes.iter().enumerate() {
        if size > 0 {
            pools.entry(size).or_default().push(slot);
        }
    }
    for (size, mut free) in pools {
        let mut total = 0usize;
        let mut queue = BinaryHeap::new();
        let priority = |index: usize, ways: usize| {
            let weight = layers[index].pressure as u64 + 1;
            // Allocate once to each eligible layer before using its score.
            let score = if ways == 0 {
                u64::MAX
            } else {
                weight * 65536 / (ways + ranks.max(1)) as u64
            };
            (score, std::cmp::Reverse(ways), std::cmp::Reverse(index))
        };
        for (index, layer) in layers.iter().enumerate() {
            if layer.bytes == size && layer.mapped != 0 {
                total += layer.mapped;
                queue.push(priority(index, 0));
            }
        }
        if total == 0 {
            continue;
        }
        let slots = free.len();
        let budget = (slots.saturating_mul(slots) / total).clamp(slots / 8, slots * 3 / 8);
        for _ in 0..budget {
            let Some((_, std::cmp::Reverse(used), std::cmp::Reverse(index))) = queue.pop() else {
                break;
            };
            result[free.pop().unwrap()] = Some(index);
            if used + 1 < layers[index].mapped.min(24) {
                queue.push(priority(index, used + 1));
            }
        }
    }
    result
}

/// Permit a single earlier permanent exchange under high link pressure.
/// The read counter is logical demand, not a PCIe hardware measurement.
/// Charge both directions of a complete permanent replacement. The caller
/// still requires a committed boundary and sufficient remaining output.
pub(crate) fn promotion_due(window: usize, rows: usize, mapped: usize, resident: usize) -> bool {
    window != 0 && rows >= window && resident > 0 && mapped / 2 >= resident
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn promotion_is_bounded_by_sample_and_quant_bytes() {
        assert!(!promotion_due(0, 256, 400, 100));
        assert!(!promotion_due(64, 63, 400, 100));
        assert!(!promotion_due(64, 64, 400, 0));
        assert!(!promotion_due(64, 64, 400, 201));
        assert!(promotion_due(64, 64, 400, 200));
    }
    fn layer(bytes: usize, mapped: usize, pressure: u32) -> Layer {
        Layer {
            bytes,
            mapped,
            pressure,
        }
    }

    #[test]
    fn scarce_and_mixed_cache_classes_follow_real_strides() {
        let layers = [
            layer(16, 100, 10),
            layer(16, 100, 50),
            layer(32, 60, 50),
            layer(0, 20, 2),
            layer(32, 0, 9),
        ];
        let sizes = [vec![16; 60], vec![32; 12], vec![8; 19]].concat();
        let owners = distribute(&sizes, &layers, 8);
        let count = |id| owners.iter().filter(|&&i| i == Some(id)).count();
        assert_eq!(count(0) + count(1), 18);
        assert!(count(1) > count(0) && count(0) >= 1);
        assert_eq!(count(2), 2);
        assert_eq!(count(3) + count(4), 0);
        for (i, x) in owners.iter().enumerate() {
            if let Some(owner) = x {
                assert_eq!(sizes[i], layers[*owner].bytes);
            }
        }
    }
    #[test]
    fn cache_never_exhausts_a_tier_or_exceeds_one_wave() {
        for n in 0..=512 {
            let owners = distribute(
                &vec![48; n],
                &[layer(48, 256, 0), layer(48, 3, u32::MAX)],
                8,
            );
            assert!(owners.iter().flatten().count() <= n * 3 / 8);
            for (id, maximum) in [24, 3].into_iter().enumerate() {
                assert!(owners.iter().filter(|&&x| x == Some(id)).count() <= maximum);
            }
        }
    }
}
